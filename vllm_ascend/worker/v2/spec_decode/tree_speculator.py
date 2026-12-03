# SPDX-License-Identifier: Apache-2.0
"""Single-chain TopK proposals, with a captured NPU tree pipeline on Catlass."""

from copy import copy
from functools import partial

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from vllm_ascend.worker.v2.spec_decode.tree_proposals import build_position_tree
from vllm_ascend.worker.v2.spec_decode.tree_tp_control import TreeTPControl
from vllm_ascend.worker.v2.spec_decode.domino.speculator import AscendDominoSpeculator
from vllm_ascend.worker.v2.spec_decode.tree_layout import NativeTreeLayout, RequestTrees


class AscendDominoTreeSpeculator(AscendDominoSpeculator):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        options = vllm_config.additional_config["native_tree_config"]
        self.candidate_width = options.get("candidate_width", 20)
        self.batched_candidate_selection = options.get("batched_candidate_selection", False)
        self._device_tree = options.get("attention_backend") == "catlass_a2"
        self.correction_warmup_len = 0
        self.tree_depth = self.draft_model_config.hf_config.block_size
        self.num_query_per_req = self.tree_depth
        # A persistent output bridges native graph replay and Python pruning.
        # Never replace it with a capture-time tensor reference: multiple graph
        # sizes must all publish their current output into this same buffer.
        # Materialize at the first eager warmup, using the actual output width:
        # Domino may project draft-width hidden states to target width.
        self._tree_head_hidden = None
        self.tree_logger = init_logger("vllm.native_tree")
        if self.batched_candidate_selection:
            self.tree_logger.info(
                "Native Tree batched candidate selection enabled: recurrent Top1, "
                "batched Top%d and candidate-only LogSoftmax", self.candidate_width
            )
        self.shared_tree_budget = options.get("shared_tree_budget")
        self.shared_tree_budget_per_request = options.get("shared_tree_budget_per_request")
        self.shared_draft_counts = None
        if self.shared_tree_budget is not None:
            from vllm_ascend.worker.v2.spec_decode.tree_budget import build_shared_position_trees

            self.tree_logger.info(
                "Native Tree shared budget=%d (with anchors), contribution=%s, per-request capacity=%d",
                self.shared_tree_budget, self.shared_tree_budget_per_request, self.num_speculative_steps + 1,
            )
            self._build_shared_position_trees = build_shared_position_trees
            if options.get("fused_shared_tree_builder", False):
                self._build_shared_position_trees = partial(
                    build_shared_position_trees, use_fused_ops=True
                )
                self.tree_logger.info("Native Tree fused shared tree builder enabled")
            self._shared_eligible = torch.zeros(self.max_num_reqs, device=device, dtype=torch.bool)
            self._shared_counts = torch.zeros(self.max_num_reqs, device=device, dtype=torch.int32)
        if self._device_tree:
            from vllm_ascend.worker.v2.spec_decode.tree_device import DeviceTreeLayout, construct_tree, build_position_tree_batch
            self._construct_tree = construct_tree
            self._construct_tree_batch = build_position_tree_batch
            self._device_layout_type = DeviceTreeLayout
            self._tree_metadata = torch.empty((self.max_num_reqs, self.num_speculative_steps, 4), device=device, dtype=torch.int64)
            self._tree_status = torch.ones(self.max_num_reqs, device=device, dtype=torch.int32)
        self._tree_draft_replay_logged = False
        self._anchor_idx = torch.arange(self.max_num_reqs, device=device) * self.tree_depth
        self.request_trees = RequestTrees()
        self.tp_control = (TreeTPControl(get_tp_group())
                           if vllm_config.parallel_config.tensor_parallel_size > 1 else None)
        self._publish_trees = False
        self._skip_tree_sampling = False
        self._proposal_logged = False
        library = options.get("candidate_topk_library")
        self.candidate_topk = None
        self._candidate_topk_logged = False
        if library is not None:
            from vllm_ascend import envs
            from vllm_ascend.worker.v2.spec_decode.tree_topk import AscendTreeTopK

            # The bridge issues a direct ACL launch on the current stream.
            if envs.TASK_QUEUE_ENABLE != "0":
                raise ValueError("Ascend Tree TopK requires TASK_QUEUE_ENABLE=0 before Python starts")
            self.candidate_topk = AscendTreeTopK(library, device)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Target graphs are sized in verification tokens (up to 32 per row),
        # while the draft always queries tree_depth tokens per row.
        if self.shared_tree_budget is not None and not self.speculative_config.enforce_eager:
            original = self.vllm_config
            draft_config = copy(original)
            draft_compilation = copy(original.compilation_config)
            draft_compilation.cudagraph_capture_sizes = [
                self.tree_depth * rows for rows in range(1, self.max_num_reqs + 1)
            ]
            draft_compilation.max_cudagraph_capture_size = self.tree_depth * self.max_num_reqs
            draft_config.compilation_config = draft_compilation
            self.vllm_config = draft_config
            try:
                super().init_cudagraph_manager(cudagraph_mode)
            finally:
                self.vllm_config = original
        else:
            super().init_cudagraph_manager(cudagraph_mode)
        if self.query_cudagraph_manager.needs_capture():
            self.tree_logger.info(
                "Native tree draft graph boundary: %s",
                "backbone + GRU + Top20 + device tree pruning" if getattr(self, "_device_tree", False)
                else "backbone only; reference tree sampling outside capture")

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata,
                        slot_mappings, num_tokens_across_dp,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE):
        # Native draft capture entry: device pipeline includes the entire tail.
        # Python request publication stays outside capture; no topology D2H.
        head_hidden = self._run_model(
            num_tokens_padded, attn_metadata, slot_mappings,
            num_tokens_across_dp, cudagraph_runtime_mode)
        if getattr(self, "_device_tree", False):
            self._sample_sequential(num_reqs, head_hidden)
            self._tree_eager_forward = True
            return
        if self._tree_head_hidden is None:
            self._tree_head_hidden = head_hidden.new_empty(
                (self.max_num_tokens, head_hidden.shape[-1]))
        self._tree_head_hidden[:num_tokens_padded].copy_(head_hidden)
        self._tree_eager_forward = True  # Python runs on eager/capture, not replay.

    def init_request(self, req_idx, all_token_ids):
        self.request_trees.remove(req_idx)
        super().init_request(req_idx, all_token_ids)

    def remove_request(self, req_idx):
        self.request_trees.remove(req_idx)
        super().remove_request(req_idx)

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync=None,
                dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False):
        self.shared_draft_counts = None
        self._publish_trees = not dummy_run and not is_profile
        # An idle DP replica still executes the parent forward/communication,
        # but dummy cache contents do not define a valid proposal distribution.
        # Profiling must retain the Top20 workspace for memory sizing.
        self._skip_tree_sampling = dummy_run and not is_profile
        self._tree_eager_forward = False
        try:
            if getattr(self, "shared_tree_budget", None) is not None:
                self._shared_eligible.zero_()
                if self._publish_trees:
                    rows = input_batch.num_reqs
                    self._shared_eligible[:rows].copy_(num_sampled[:rows].reshape(-1) > 0)
            super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync,
                dummy_run, skip_attn_for_dummy_run, mm_inputs, is_profile=is_profile)
            # The parent returns a view of draft_tokens before this subclass
            # fills it. Sample exactly once after either eager forward or replay,
            # while request identity and publication flags still refer to this step.
            with torch.inference_mode():
                if getattr(self, "_device_tree", False):
                    # Replay wrote both tokens and topology into persistent buffers.
                    # No candidate/parent/depth tensor is copied to CPU.
                    if self._publish_trees:
                        if getattr(self, "shared_tree_budget", None) is not None:
                            self.shared_draft_counts = self._shared_counts[:input_batch.num_reqs]
                        # Checked together with native token output, without a new sync.
                        with torch.profiler.record_function("native_tree::publish_proposals"):
                            for row in range(input_batch.num_reqs):
                                # Unscheduled requests must survive later proposals overwriting batch rows.
                                meta = self._tree_metadata[row]
                                if self.max_num_reqs > 1:
                                    meta = meta.clone()
                                layout = self._device_layout_type(meta)
                                self.request_trees.publish_device(
                                    int(input_batch.idx_mapping_np[row]), input_batch.req_ids[row], layout)
                        if not self._proposal_logged:
                            self.tree_logger.info("Native tree NPU pipeline: single-chain GRU + Top%d + build/prune; no topology D2H", self.candidate_width)
                            self._proposal_logged = True
                else:
                    self._sample_sequential(input_batch.num_reqs, self._tree_head_hidden)
            if (not self._tree_eager_forward and self._publish_trees
                    and not self._tree_draft_replay_logged):
                self.tree_logger.info("Native tree draft %s FULL graph replay",
                                      "GRU/Top20/build/prune" if getattr(self, "_device_tree", False) else "backbone")
                self._tree_draft_replay_logged = True
            return self.draft_tokens[:input_batch.num_reqs]
        finally:
            self._publish_trees = False
            self._skip_tree_sampling = False

    def load_draft_model(self, target_model, target_attn_layer_names):
        hf = self.draft_model_config.hf_config
        dfc = getattr(hf, "dflash_config", None) or {}
        if (dfc.get("correction_warmup_len", 0) or dfc.get("shared_emb_readout", False)
                or getattr(hf, "correction_warmup_len", 0) or getattr(hf, "shared_emb_readout", False)):
            raise ValueError("This vllm30 Domino model lacks correction_warmup/shared_emb_readout support")
        model = super().load_draft_model(target_model, target_attn_layer_names)
        prefix_len = int(getattr(model, "pure_draft_prefix_len", 0))
        if not 0 <= prefix_len <= self.tree_depth:
            raise ValueError(
                "Domino pure_draft_prefix_len must be in [0, block_size] for tree proposals"
            )
        options = getattr(self.draft_model_config.hf_config, "dflash_config", None) or {}
        if getattr(model, "num_sinks", 0) or options.get("hca") is not None:
            raise ValueError("Native tree does not yet support draft sinks/HCA")
        if getattr(model, "correction_top_k", None) is not None:
            raise ValueError("Native tree needs full-vocabulary correction; unset correction_top_k")
        return model

    def _sample_sequential(self, num_reqs, head_hidden):
        """One greedy GRU chain; retain each position's TopK for tree assembly."""
        if getattr(self, "_skip_tree_sampling", False) and not getattr(self, "_device_tree", False):
            self.draft_tokens[:num_reqs].zero_()
            return
        depth, width = self.tree_depth, self.candidate_width
        prefix = int(getattr(self.model, "pure_draft_prefix_len", 0))
        shared = bool(getattr(self.model, "shared_emb_readout", False))
        optimized = hasattr(self.model, "domino_optimized_prefix") and not shared
        if getattr(self, "_device_tree", False) and not optimized:
            raise ValueError("NPU tree graph requires native optimized GRU")
        hidden = head_hidden[self.sample_indices[:num_reqs * depth]].reshape(num_reqs, depth, -1)
        batched = getattr(self, "batched_candidate_selection", False)
        if batched:
            if not optimized or not self._device_tree:
                raise ValueError("Batched candidate selection requires the native optimized Domino GRU")
            # Lay out the LM head output by position so each contiguous slice
            # can hold its corrected logits without copying the vocabulary.
            flat = hidden.transpose(0, 1).reshape(-1, hidden.shape[-1])
            base = self.model.compute_draft_logits(flat).contiguous().reshape(depth, num_reqs, -1)
        else:
            flat = hidden.reshape(-1, hidden.shape[-1])
            base = self.model.head_emb(flat) if shared else self.model.compute_draft_logits(flat)
            base = base.reshape(num_reqs, depth, -1).transpose(0, 1)
        anchors = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        seeds = anchors[:, None]
        if self.correction_warmup_len:
            seeds = torch.cat((self._warmup_seed_ids[:num_reqs], seeds), dim=1)
        if optimized:
            state = self.model.domino_optimized_prefix(seeds)
            z = self.model.domino_z_part(hidden).transpose(0, 1).contiguous()
        else:
            _, state = self.model.domino_gru_forward(self.model.embed_tokens(seeds))
        control = getattr(self, "tp_control", None)
        levels = []
        recurrent_ids = []
        for position in range(depth):
            gh = None
            if shared:
                emb = base[position]
                if position >= prefix:
                    emb = emb + self.model.correction_emb(state[0])
                logits = self.model.emb_logits(emb)
            elif position < prefix:
                logits = base[position]
                if optimized and getattr(self, "_device_tree", False) and position + 1 < depth:
                    gh = self.model.domino_optimized_gh(state)
            elif optimized:
                bias, gh = self.model.domino_optimized_bias_and_gh(state, z[position])
                logits = base[position]
                if batched:
                    if logits.dtype != bias.dtype:
                        raise ValueError("Batched candidate selection requires matching logits and bias dtypes")
                    logits.add_(bias)
                else:
                    logits = logits + bias
            else:
                logits = base[position] + self.model.correction_bias(
                    torch.cat((hidden[:, position], state[0]), dim=-1))
            if logits.shape[-1] < width:
                raise ValueError("candidate_width exceeds draft vocabulary")
            if not batched:
                log_probs, ids = self._select_tree_candidates(logits, width)
                tokens = self.model.map_draft_to_target(ids)
                levels.append(torch.stack((tokens.float(), log_probs), dim=-1))
            if position + 1 < depth:
                if batched:
                    draft_ids = logits.argmax(dim=-1)
                    recurrent_ids.append(draft_ids)
                    chosen = self.model.map_draft_to_target(draft_ids)
                else:
                    chosen = tokens[:, 0].contiguous()
                if control is not None:
                    chosen = torch.tensor(control.run(lambda: chosen.cpu().tolist()),
                                          device=logits.device, dtype=torch.long)
                if optimized and gh is not None:
                    state = self.model.domino_optimized_cell(chosen, state, gh)
                else:
                    _, state = self.model.domino_gru_cell(self.model.embed_tokens(chosen), state)
        # [batch, depth, width, (token, log_probability)].
        packed = (self._pack_batched_tree_candidates(base, recurrent_ids, width)
                  if batched else torch.stack(levels, dim=1))
        if getattr(self, "_device_tree", False):
            self._tree_status.fill_(1)
            if getattr(self, "shared_tree_budget", None) is not None:
                self._build_shared_position_trees(
                    packed, self._tree_metadata[:num_reqs], self.draft_tokens[:num_reqs],
                    self._tree_status[:num_reqs], self._shared_counts[:num_reqs],
                    self._shared_eligible[:num_reqs], self.shared_tree_budget,
                    self.shared_tree_budget_per_request,
                )
            elif num_reqs == 1:
                self._construct_tree(packed, self._tree_metadata[0],
                                     self.draft_tokens[0], self._tree_status[:1])
            else:
                self._construct_tree_batch(packed, self._tree_metadata[:num_reqs],
                                           self.draft_tokens[:num_reqs], self._tree_status[:num_reqs])
            return
        def assemble():
            return [build_position_tree(rows, self.num_speculative_steps + 1)
                    for rows in packed.detach().cpu().tolist()]
        trees = control.run(assemble) if control is not None else assemble()
        for row, nodes in enumerate(trees):
            layout = NativeTreeLayout(tuple(n["parent_id"] - 1 for n in nodes),
                                      tuple(n["depth"] for n in nodes))
            tokens = [n["token_id"] for n in nodes]
            self.draft_tokens[row].copy_(torch.tensor(tokens, device=self.draft_tokens.device,
                                                     dtype=self.draft_tokens.dtype))
            if self._publish_trees:
                self.request_trees.publish(int(self.input_batch.idx_mapping_np[row]),
                    self.input_batch.req_ids[row], layout, token_ids=tokens)
                if not self._proposal_logged:
                    self.tree_logger.info(
                        "Native tree single-chain Top%d: depth=%d budget=%d optimized_gru=%s; frozen-position tree",
                        width, depth, self.num_speculative_steps + 1, optimized)
                    self._proposal_logged = True


    def _pack_batched_tree_candidates(self, logits, recurrent_ids, width):
        depth, rows, vocab = logits.shape
        log_probs, ids = self._select_tree_candidates(
            logits.reshape(depth * rows, vocab), width, batched=True
        )
        ids = ids.reshape(depth, rows, width)
        if recurrent_ids:
            top1 = torch.stack(recurrent_ids, dim=0).unsqueeze(-1)
            # Include the recurrent choice first even if TopK resolves max-score
            # ties differently. Swapping equal maxima leaves their scores intact.
            first = ids[:-1, :, :1]
            rest = ids[:-1, :, 1:]
            rest.copy_(torch.where(rest == top1, first, rest))
            first.copy_(top1)
        tokens = self.model.map_draft_to_target(ids)
        return torch.stack((
            tokens.transpose(0, 1).float(),
            log_probs.reshape(depth, rows, width).transpose(0, 1),
        ), dim=-1)

    def _select_tree_candidates(self, logits, width, *, batched=False):
        topk = getattr(self, "candidate_topk", None)
        chunked = batched and topk is not None and logits.shape[0] > topk.MAX_ROWS
        native_input = logits[:topk.MAX_ROWS] if chunked else logits
        use_native = topk is not None and topk.supports(native_input, width)
        if topk is not None and not self._candidate_topk_logged:
            self.tree_logger.info(
                "Domino Tree candidate TopK: %s, rows=%d, vocab=%d, dtype=%s, k=%d",
                "AscendC A2" if use_native else "torch fallback",
                logits.shape[0], logits.shape[1], logits.dtype, width,
            )
            self._candidate_topk_logged = True
        # Replay normalizes each position over its retained candidates.
        # Widen native BF16 for torch fallback, never narrow FP32 to enter A2.
        if use_native:
            if chunked:
                values_parts, ids_parts = zip(*(
                    topk(rows, width) for rows in logits.split(topk.MAX_ROWS, dim=0)
                ))
                values = torch.cat(values_parts, dim=0)
                ids = torch.cat(ids_parts, dim=0)
            else:
                values, ids = topk(logits, width)
        else:
            values, ids = logits.float().topk(width, dim=-1)
        return values.log_softmax(dim=-1), ids
