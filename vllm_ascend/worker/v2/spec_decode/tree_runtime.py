# SPDX-License-Identifier: Apache-2.0
"""Native V2 lifecycle integration with eager tree verification cores."""

import torch
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.worker.v2.spec_decode.tree_tp_control import TreeTPControl
from vllm_ascend.worker.v2.spec_decode.tree_sampling import sample_tree_predictions
from vllm_ascend.worker.v2.spec_decode.tree_ops import (
    compact_slots, incremental_attention, incremental_gdn, read_slots, write_slots,
)


class NativeTreeRuntime:
    def __init__(self, runner, settings):
        self.runner = runner
        parallel = runner.vllm_config.parallel_config
        self.tp_control = (TreeTPControl(get_tp_group())
                           if parallel.tensor_parallel_size > 1 else None)
        self.graph_mode = (not runner.model_config.enforce_eager
                           and getattr(settings, "attention_backend", "reference") == "catlass_a2")
        self.piecewise = not runner.model_config.enforce_eager and not self.graph_mode
        self.capture_preparing = False
        self.graph_caches = {}
        if self.graph_mode:
            num_slots = max(32, runner.num_speculative_steps + 1) * runner.vllm_config.scheduler_config.max_num_seqs
            self.graph_slots = torch.empty(num_slots, dtype=torch.int64, device=runner.device)
        self.verification_pending = False
        self.proposal_tokens = []
        self.candidate_width = settings.candidate_width
        self.batch = None
        self.rows = []
        self.attention_commits = []
        self.gdn_commits = []
        self.aux_hidden_states = None
        self.active = False
        self.logger = init_logger("vllm.native_tree")
        language_model = runner.model.get_language_model() if hasattr(
            runner.model, "get_language_model") else runner.model
        config = language_model.model.config
        if config.model_type not in ("qwen3", "qwen3_5_text", "qwen3_5_moe_text"):
            raise ValueError("Native tree currently supports Qwen3 and Qwen3.5/3.6 text models")
        self.target_attentions = []
        self.has_recurrent_layers = False
        for layer in language_model.model.layers:
            # Qwen3DecoderLayer is pure attention and has no layer_type field.
            layer_type = (
                "full_attention" if config.model_type == "qwen3"
                else getattr(layer, "layer_type", None)
            )
            if layer_type == "full_attention":
                attn = layer.self_attn
                self.target_attentions.append(attn)
                if attn.dual_chunk_attention_config or getattr(attn.attn, "sliding_window", None):
                    raise ValueError("Native tree does not support sliding/dual-chunk attention")
            elif layer_type == "linear_attention":
                self.has_recurrent_layers = True
                gdn = layer.linear_attn
                if gdn.num_k_heads % gdn.tp_size or gdn.num_v_heads % gdn.tp_size:
                    raise ValueError("Native tree GDN requires head counts divisible by TP")
            else:
                raise ValueError("Unsupported native tree target layer")
        self.batch_write_slots = {}
        self.uniform_batch_metadata = None
        self.ragged_batch_metadata = None
        self.shared_row_offsets = {}
        self.catlass_rows = {}
        self.catlass_pool = {}
        self.catlass_settings = settings
        self.catlass_batch = None
        self.catlass = None
        if getattr(settings, "attention_backend", "reference") == "catlass_a2":
            from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassTreeAttention

            width = runner.num_speculative_steps + 1
            wide_tree = {"max_queries": width} if width > 32 else {}
            backend = CatlassTreeAttention
            if getattr(settings, "catlass_kv_splits", 1) == 2:
                from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassSingleSplitKVAttention
                backend = CatlassSingleSplitKVAttention
            self.catlass = backend(settings.catlass_library, runner.device,
                graph_mode=self.graph_mode, max_model_len=runner.max_model_len, **wide_tree)
            max_requests = runner.vllm_config.scheduler_config.max_num_seqs
            if max_requests > 1:
                from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassBatchTreeAttention
                backend = CatlassBatchTreeAttention
                if getattr(settings, "catlass_kv_splits", 1) == 2:
                    from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassSplitKVAttention
                    backend = CatlassSplitKVAttention
                self.catlass_batch = backend(settings.catlass_library, runner.device,
                    max_requests, runner.max_model_len, graph_mode=self.graph_mode)
                self.logger.info("Native tree Catlass anybs: %s", backend.__name__)
            if getattr(settings, "fuse_qkv_rope", True):
                from vllm_ascend.worker.v2.spec_decode.tree_catlass import enable_qwen3_tree_fusion

                for attn in self.target_attentions:
                    enable_qwen3_tree_fusion(attn, self)
                self.logger.info("Native tree target QKV/RMSNorm/RoPE fusion enabled")
            self.logger.info("Native tree Attention backend: catlass_a2 graph=%s", self.graph_mode)
        self.logger.info(
            "Native V2 tree enabled: draft_nodes=%d candidate_width=%d "
            "incremental KV/GDN, target_sampling=native TP=%d DP=%d "
            "async_scheduling=%s target_graph=%s",
            runner.num_speculative_steps, settings.candidate_width,
            parallel.tensor_parallel_size, parallel.data_parallel_size,
            runner.vllm_config.scheduler_config.async_scheduling,
            "FULL_DECODE_ONLY" if self.graph_mode else "PIECEWISE" if self.piecewise else "NONE")

    def begin(self, batch, tables, slots):
        if getattr(self, "verification_pending", False):
            raise RuntimeError("Previous tree verification must commit before preparing another batch")
        self.uniform_batch_metadata = None
        self.ragged_batch_metadata = None
        self.shared_row_offsets = {}
        self.proposal_tokens = []
        self.batch, self.tables, self.slots = batch, tables, slots
        self.attention_commits.clear()
        self.gdn_commits.clear()
        self.aux_hidden_states = None
        self.rows = []
        self.active = batch.num_draft_tokens > 0
        self.verification_pending = self.active
        if not self.active:
            return
        self.linear_positions = batch.positions.clone()
        counts = batch.num_draft_tokens_per_req
        for row in range(batch.num_reqs):
            start, end = map(int, batch.query_start_loc_np[row:row + 2])
            count = int(counts[row]) if counts is not None else 0
            if count and end - start != count + 1:
                raise ValueError("Tree drafts require exactly one input anchor")
            tree, tokens = self.runner.speculator.request_trees.snapshot(batch.req_ids[row], count)
            self.proposal_tokens.append(tokens)
            # Actual sequence length from Ascend's synchronized CPU mirror.
            base = int(batch.seq_lens_np[row]) - (end - start)
            if base < 0:
                raise ValueError("Invalid native tree history length")
            self.rows.append((start, end, base, tree))
            if count:
                if getattr(tree, "device_tree", False):
                    depth = torch.cat((torch.zeros(1, device=batch.positions.device,
                                                   dtype=batch.positions.dtype),
                                       tree.depths.to(batch.positions.dtype)))
                else:
                    depth = torch.tensor((0, *tree.depths), device=batch.positions.device,
                                         dtype=batch.positions.dtype)
                batch.positions[start:end].copy_(self.linear_positions[start] + depth)

        if getattr(self, "catlass", None) is not None:
            self.catlass_rows = {}
            width = self.runner.num_speculative_steps + 1
            if (self.catlass_batch is not None and len(self.rows) > 1
                    and all(end - start == width and getattr(tree, 'device_tree', False)
                            for start, end, _, tree in self.rows)):
                metadata = torch.stack([tree.metadata for _, _, _, tree in self.rows])
                self._prepare_uniform_catlass(self.tables[0], self.slots[0, :self.rows[-1][1]], metadata)
                self.uniform_batch_metadata = metadata
                return
            shared_budget = getattr(self.runner.speculator, "shared_tree_budget", None)
            if (shared_budget is not None and self.catlass_batch is not None
                    and len(self.rows) > 1 and all(
                        base > 0 and (getattr(tree, "device_tree", False)
                        or (end - start == 1 and base >= int(batch.prefill_len_np[row])))
                        for row, (start, end, base, tree) in enumerate(self.rows)
                    )):
                nodes = torch.cat([tree.metadata for _, _, _, tree in self.rows
                                   if getattr(tree, "device_tree", False)])
                offsets = batch.query_start_loc[:len(self.rows) + 1]
                metadata = (nodes, offsets)
                self._prepare_uniform_catlass(
                    self.tables[0], self.slots[0, :self.rows[-1][1]], ragged_metadata=metadata
                )
                self.ragged_batch_metadata = metadata
                return
            for row, (start, end, base, tree) in enumerate(self.rows):
                # A shared allocation can legitimately give a decode row just
                # its anchor. Anybs can include that query in the same launch.
                anchor_only = (shared_budget is not None and end - start == 1
                               and base > 0 and base >= int(batch.prefill_len_np[row]))
                if not len(tree.parents) and not anchor_only:
                    continue
                if row == 0:
                    backend = self.catlass
                else:
                    if row not in self.catlass_pool:
                        self.catlass_pool[row] = type(self.catlass)(
                            self.catlass_settings.catlass_library, self.runner.device,
                            graph_mode=self.graph_mode, max_model_len=self.runner.max_model_len)
                    backend = self.catlass_pool[row]
                if shared_budget is not None and getattr(tree, "device_tree", False):
                    # Rebase to the single row's local input/physical-slot slices.
                    bounds = batch.query_start_loc[row:row + 2]
                    offsets = bounds - bounds[:1]
                    self.shared_row_offsets[row] = offsets
                    backend.prepare(tree, base, self.tables[0][row], row_offsets=offsets)
                else:
                    backend.prepare(tree, base, self.tables[0][row])
                if self.graph_mode:
                    self.graph_slots[:end].copy_(self.slots[0, :end])
                backend.prepare_addresses(
                    [attn.attn.kv_cache for attn in self.target_attentions],
                    self.graph_slots[start:end] if self.graph_mode else self.slots[0, start:end].long())
                self.catlass_rows[row] = backend
            self._prepare_batch_write_slots()

    def _prepare_uniform_catlass(self, tables, slots, metadata=None, ragged_metadata=None):
        caches = [attn.attn.kv_cache for attn in self.target_attentions]
        self.catlass_batch.prepare_batch(
            self.rows, tables, caches, uniform_metadata=metadata, ragged_metadata=ragged_metadata
        )
        capacity = 32 * self.runner.vllm_config.scheduler_config.max_num_seqs
        for factor in self.catlass_batch.batch_tables:
            if factor not in self.batch_write_slots:
                self.batch_write_slots[factor] = torch.empty(
                    capacity, device=self.runner.device, dtype=torch.int64)
            physical = self.batch_write_slots[factor][:slots.shape[0]]
            if factor == 1:
                physical.copy_(slots)
            else:
                physical.copy_(slots + (slots // 128) * ((factor - 1) * 128))

    def _prepare_batch_write_slots(self):
        if len(self.rows) < 2 or len(self.catlass_rows) != len(self.rows):
            return
        capacity = 32 * self.runner.vllm_config.scheduler_config.max_num_seqs
        for factor in self.catlass_rows[0].address_buffers:
            if factor not in self.batch_write_slots:
                self.batch_write_slots[factor] = torch.empty(capacity, device=self.runner.device, dtype=torch.int64)
            for row, (start, end, _, _) in enumerate(self.rows):
                self.batch_write_slots[factor][start:end].copy_(
                    self.catlass_rows[row].address_buffers[factor][1][:end-start])

        if self.catlass_batch is not None:
            self.catlass_batch.prepare_batch(self.rows,
                [self.catlass_rows[row].table for row in range(len(self.rows))],
                [attn.attn.kv_cache for attn in self.target_attentions])

    def prepare_graph_capture(self, batch):
        from vllm_ascend.worker.v2.spec_decode.tree_layout import NativeTreeLayout

        capacity = self.runner.num_speculative_steps + 1
        shared_descs = getattr(self.runner.cudagraph_manager, "shared_decode_descs", {})
        shared = shared_descs.get((batch.num_reqs, batch.num_tokens))
        lengths = [capacity] * batch.num_reqs
        use_batch = batch.num_reqs > 1 and self.catlass_batch is not None
        if shared is not None:
            if batch.num_reqs > 1 and not use_batch:
                raise ValueError("Invalid packed Catlass capture batch")
            lengths = [int(length) for length in batch.num_scheduled_tokens]
            if (len(lengths) != batch.num_reqs or sum(lengths) != batch.num_tokens
                    or any(not 1 <= length <= capacity for length in lengths)):
                raise ValueError("Invalid dummy query lengths for shared Catlass capture")
        elif batch.num_tokens != batch.num_reqs * capacity:
            raise ValueError("Catlass capture requires full-budget trees")
        self.active = True
        self.rows = []
        self.catlass_rows = {}
        self.uniform_batch_metadata = None
        self.ragged_batch_metadata = None
        start = 0
        for row, length in enumerate(lengths):
            end = start + length
            tree = NativeTreeLayout(tuple(range(-1, length - 2)), tuple(range(1, length)))
            self.rows.append((start, end, 1, tree))
            # Batched scatter uses one dummy page per request.
            page = row * 128 if use_batch else 0
            self.graph_slots[start:end].copy_(
                torch.arange(page + 1, page + length + 1, device=self.runner.device)
            )
            start = end
        if use_batch:
            pages = torch.arange(batch.num_reqs, device=self.runner.device, dtype=torch.int32)
            self._prepare_uniform_catlass(pages[:, None], self.graph_slots[:batch.num_tokens])
            return
        for row, (start, end, _, tree) in enumerate(self.rows):
            if row and row not in self.catlass_pool:
                self.catlass_pool[row] = type(self.catlass)(
                    self.catlass_settings.catlass_library, self.runner.device,
                    graph_mode=True, max_model_len=self.runner.max_model_len)
            backend = self.catlass if row == 0 else self.catlass_pool[row]
            backend.prepare(tree, 1, torch.zeros_like(backend.table))
            backend.prepare_addresses([attn.attn.kv_cache for attn in self.target_attentions],
                                      self.graph_slots[start:end])
            self.catlass_rows[row] = backend
        self._prepare_batch_write_slots()

    def prepare_graph_replay(self, count, packed_reqs=None):
        uniform = getattr(self, "uniform_batch_metadata", None) is not None
        shared_batch = packed_reqs is not None and packed_reqs > 1
        if shared_batch:
            ragged = self.ragged_batch_metadata is not None
            batch_attention = self.catlass_batch
            if (not self.active or len(self.rows) != packed_reqs or not (ragged or uniform)
                    or batch_attention is None or not batch_attention.prepared
                    or batch_attention.batch_size != packed_reqs or batch_attention.count != count
                    or self.rows[-1][1] != count):
                raise RuntimeError("Refusing to replay shared tree graph for mismatched packed batch")
        else:
            width = count if packed_reqs == 1 else self.runner.num_speculative_steps + 1
            if (not self.active or not self.rows or len(self.rows) * width != count
                    or any(end - start != width or len(tree.parents) != width - 1
                           for start, end, _, tree in self.rows)):
                raise RuntimeError("Refusing to replay tree graph for non-tree or mismatched batch")
        if not self.graph_caches:
            raise RuntimeError("Tree capture registered no attention caches")
        self.attention_commits = [(row, cache, None)
            for row in range(len(self.rows)) for cache in self.graph_caches.values()
        ] if uniform or shared_batch else [
            (row, cache, self.graph_slots[start:end])
            for row, (start, end, _, _) in enumerate(self.rows)
            for cache in self.graph_caches.values()
        ]

    def decorate_metadata(self, metadata):
        for group_id, group in enumerate(self.runner.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                if name in metadata:
                    if self.active:
                        metadata[name].native_tree = (self, group_id)
                    elif hasattr(metadata[name], "native_tree"):
                        delattr(metadata[name], "native_tree")
        return metadata

    def synchronize_linear_output(self, result):
        """Prefill/ordinary samples must match before the next TP draft embedding."""
        control = getattr(self, "tp_control", None)
        if control is not None:
            output, sampled, rejected = result
            control.group.broadcast(output.sampled_token_ids, src=0)
            control.group.broadcast(sampled, src=0)
            control.group.broadcast(rejected, src=0)
        return result

    def _check_eager_partition(self):
        if self.piecewise and torch.npu.is_current_stream_capturing():
            raise RuntimeError("Tree Attention/GDN must remain outside PIECEWISE capture")

    def _target_predictions(self, logits, batch):
        def draw():
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Non-finite logits in native tree verification")
            return sample_tree_predictions(self.runner.sampler, logits, batch, self.rows)
        control = getattr(self, "tp_control", None)
        return control.run(draw) if control is not None else draw()
    def attention(self, group_id, impl, query, key, value, cache, output):
        self._check_eager_partition()
        # All real query rows are overwritten below. Only padding needs zeroing.
        real_end = self.rows[-1][1] if self.rows else 0
        if output.shape[0] > real_end:
            output[real_end:].zero_()
        if key is None or value is None:
            raise ValueError("Native tree requires explicit query/key/value")
        q = query.reshape(-1, impl.num_heads, impl.head_size)
        k = key.reshape(-1, impl.num_kv_heads, impl.head_size)
        v = value.reshape_as(k)
        packed_batch = (getattr(self, "uniform_batch_metadata", None) is not None
                        or getattr(self, "ragged_batch_metadata", None) is not None
                        or (self.capture_preparing and len(self.rows) > 1))
        batch_written = (self.catlass is not None and len(self.rows) > 1
                         and (packed_batch or len(self.catlass_rows) == len(self.rows)))
        if batch_written:
            factor = self.catlass._page_stride_multiplier(cache[0])
            physical = self.batch_write_slots[factor][:real_end]
            self.catlass.write_cache(k[:real_end], v[:real_end], cache[0], cache[1],
                                     physical, physical_slots=physical)
        if batch_written and self.catlass_batch is not None:
            if group_id != 0:
                raise ValueError('Catlass batch requires a single KV cache group')
            result = self.catlass_batch(q[:real_end], cache[0], cache[1], impl.scale)
            output[:real_end].copy_(result.reshape_as(output[:real_end]))
            if self.capture_preparing:
                self.graph_caches[id(cache[0])] = cache
            for row in range(len(self.rows)):
                self.attention_commits.append((row, cache, None))
            return output
        for row, (start, end, base, tree) in enumerate(self.rows):
            backend = self.catlass_rows.get(row) if self.catlass is not None else None
            if backend is not None:
                if group_id != 0:
                    raise ValueError("Catlass tree requires the single target KV group")
                slots = (self.graph_slots[start:end] if self.graph_mode
                         else self.slots[group_id, start:end].long())
                if self.capture_preparing:
                    self.graph_caches[id(cache[0])] = cache
                if not batch_written:
                    backend.write_cache(k[start:end], v[start:end], cache[0], cache[1], slots)
                result = backend(q[start:end], cache[0], cache[1], impl.scale)
                output[start:end].copy_(result.reshape_as(output[start:end]))
                self.attention_commits.append((row, cache, slots.clone()))
                continue
            slots = self.slots[group_id, start:end].long()
            block_size = cache[0].shape[1]
            history_pos = torch.arange(base, device=q.device, dtype=torch.long)
            history_slots = (
                self.tables[group_id][row, history_pos // block_size].long() * block_size
                + history_pos % block_size)
            hk, hv = (read_slots(c, history_slots) for c in cache[:2])
            if tree.parents:
                visible = torch.tensor(tree.visible(), device=q.device, dtype=torch.bool)
            else:
                visible = torch.ones((end - start, end - start),
                                     device=q.device, dtype=torch.bool).tril()
            result = incremental_attention(q[start:end], k[start:end], v[start:end],
                                           hk, hv, visible, impl.scale)
            output[start:end].copy_(result.reshape_as(output[start:end]))
            write_slots(cache[0], slots, k[start:end])
            write_slots(cache[1], slots, v[start:end])
            if tree.parents:
                self.attention_commits.append((row, cache, slots.clone()))
        return output

    def gdn(self, group_id, layer, mixed, b, a, output):
        self._check_eager_partition()
        output.zero_()
        conv_cache, recurrent_cache = layer.kv_cache[:2]
        width = layer.conv1d.weight.shape[-1] - 1
        for row, (start, end, base, tree) in enumerate(self.rows):
            state_id = self.tables[group_id][row, 0].long()
            conv = conv_cache[state_id]
            if conv.shape[-1] != mixed.shape[-1]:
                raise ValueError("Native tree requires Ascend [state,time,channel] conv cache")
            history = conv[:width].clone()
            state = recurrent_cache[state_id].transpose(-1, -2).float().clone()
            if base == 0:
                history.zero_()
                state.zero_()
            parents = tree.query_parents() if tree.parents else tuple(range(-1, end - start - 1))
            result, histories, states = incremental_gdn(
                mixed[start:end], b[start:end], a[start:end], layer,
                parents, history, state, keep_all=bool(tree.parents))
            output[start:end].copy_(result)
            if tree.parents:
                state_ids = self.tables[group_id][row, :end - start].long()
                if len(state_ids) != len(states):
                    raise ValueError("Insufficient native GDN speculative state slots")
                # Store candidates in the native speculative state pool, so
                # per-layer temporary FP32 states can be released immediately.
                conv_cache[state_ids, :width] = torch.stack(histories)
                recurrent_cache[state_ids] = torch.stack(states).transpose(-1, -2).to(
                    recurrent_cache.dtype)
                self.gdn_commits.append((row, conv_cache, recurrent_cache, state_ids.clone(), width))
            else:
                conv_cache[state_id, :width] = histories[-1]
                recurrent_cache[state_id] = states[-1].transpose(-1, -2).to(recurrent_cache.dtype)

    def sample(self, hidden, batch, grammar_output):
        if grammar_output is not None:
            raise ValueError("Native tree grammar validation is not implemented")
        logits = self.runner.model.compute_logits(hidden[batch.logits_indices])
        if self.catlass is not None and len(self.rows) > 1:
            return self._sample_device_batch(hidden, logits, batch)
        if len(self.rows) == 1 and getattr(self.rows[0][3], "device_tree", False):
            return self._sample_device_tree(hidden, logits, batch)
        predictions = self._target_predictions(logits, batch)
        input_ids = batch.input_ids[:batch.num_tokens].cpu().tolist()
        outputs, sampled, rejected, paths = [], [], [], []
        for row, (start, end, base, tree) in enumerate(self.rows):
            logit_start, logit_end = map(int, batch.cu_num_logits_np[row:row + 2])
            if tree.parents:
                snapshots = getattr(self, "proposal_tokens", ())
                expected = snapshots[row] if snapshots else None
                if expected is not None and tuple(input_ids[start + 1:end]) != expected:
                    raise RuntimeError("Scheduled draft tokens do not match the bound tree proposal")
                accepted, bonus, terminal = tree.walk(
                    input_ids[start + 1:end], predictions[logit_start:logit_end])
                tokens = [input_ids[start + 1 + i] for i in accepted] + [bonus]
                path = tree.path(terminal)
                rejection = len(tree.parents) - len(accepted)
            else:
                complete = base + end - start >= int(batch.prefill_len_np[row])
                tokens = [predictions[logit_start]] if complete else []
                path, rejection = tuple(range(end - start)), 0
            paths.append(path)
            sampled.append(len(tokens))
            rejected.append(rejection)
            outputs.append(tokens + [-1] * (self.runner.num_speculative_steps + 1 - len(tokens)))
        if getattr(self, "catlass", None) is not None:
            self.catlass.compact_caches([cache for _, cache, _ in self.attention_commits], paths[0])
        else:
            path_indices = {}
            for row, cache, slots in self.attention_commits:
                if paths[row] == tuple(range(len(paths[row]))):
                    continue
                if row not in path_indices:
                    path_indices[row] = torch.tensor(paths[row], device=slots.device, dtype=torch.long)
                for tensor in cache[:2]:
                    compact_slots(tensor, slots, path_indices[row])
        for row, conv, recurrent, state_ids, width in self.gdn_commits:
            source = state_ids[paths[row][-1]]
            destination = state_ids[0]
            conv[destination, :width] = conv[source, :width].clone()
            recurrent[destination] = recurrent[source].clone()
        # Native Domino's context insertion expects a linear accepted prefix.
        # Compact all tapped features, not just final hidden states.
        features = [hidden, *(self.aux_hidden_states or [])]
        for row, (start, end, _, tree) in enumerate(self.rows):
            if not tree.parents:
                continue
            if paths[row] != tuple(range(len(paths[row]))):
                indices = torch.tensor(paths[row], device=hidden.device, dtype=torch.long) + start
                # index_select snapshots all aliased taps before any write.
                selected_features = [torch.index_select(feature, 0, indices) for feature in features]
                for feature, selected in zip(features, selected_features):
                    feature[start:start + len(paths[row])].copy_(selected)
                selected_ids = torch.index_select(batch.input_ids, 0, indices)
                batch.input_ids[start:start + len(paths[row])].copy_(selected_ids)
            spec = self.runner.speculator
            # The warmup ring consumes accepted previous drafts in linear order.
            if getattr(spec, "_warmup_last_drafts", None) is not None:
                state_index = batch.idx_mapping[row].long()
                accepted_tokens = outputs[row][:len(paths[row]) - 1]
                if accepted_tokens:
                    spec._warmup_last_drafts[state_index, :len(accepted_tokens)] = torch.tensor(
                        accepted_tokens, device=hidden.device)
        batch.positions.copy_(self.linear_positions)
        self.verification_pending = False
        self.attention_commits.clear()
        self.gdn_commits.clear()
        self.logger.info("Native tree verify: accepted=%s scheduled=%s",
                         [max(0, n - 1) for n in sampled],
                         [len(item[3].parents) for item in self.rows])
        device = hidden.device
        result = SamplerOutput(
            sampled_token_ids=torch.tensor(outputs, device=device, dtype=torch.int32),
            logprobs_tensors=None, num_nans=None,
            num_sampled=torch.tensor(sampled, device=device, dtype=torch.int32),
            num_rejected=torch.tensor(rejected, device=device, dtype=torch.int32))
        return result, result.num_sampled, result.num_rejected

    def _sample_device_batch(self, hidden, logits, batch):
        from vllm_ascend.worker.v2.spec_decode.tree_device import walk_tree, compact_device_caches

        local = []
        for row, (_, _, _, tree) in enumerate(self.rows):
            depths = torch.cat((torch.zeros(1, device=logits.device, dtype=torch.int32),
                                tree.depths.to(torch.int32))) if len(tree.parents) else torch.zeros(1, device=logits.device, dtype=torch.int32)
            if len(depths) != int(batch.cu_num_logits_np[row + 1] - batch.cu_num_logits_np[row]):
                raise ValueError("Tree batch logits/topology mismatch")
            local.append(depths)
        predictions, _ = self.runner.sampler.sample(
            logits, batch.expanded_idx_mapping, batch.idx_mapping, batch.idx_mapping_np,
            batch.positions[batch.logits_indices], batch.input_ids[batch.logits_indices],
            torch.cat(local), return_logprobs=False)
        width = self.runner.num_speculative_steps + 1
        uniform = all(end - start == width and len(tree.parents) == width - 1
                      for start, end, _, tree in self.rows)
        ragged = getattr(self, "ragged_batch_metadata", None)
        if ragged is not None:
            from vllm_ascend.worker.v2.spec_decode.tree_device import (
                compact_ragged_caches,
                walk_ragged_trees,
            )

            with torch.profiler.record_function("native_tree::shared_ragged_commit"):
                nodes, offsets = ragged
                total = self.rows[-1][1]
                inputs = batch.input_ids[:total]
                outputs, path, sampled, rejected, status = walk_ragged_trees(
                    nodes, offsets, inputs, predictions, width
                )
                caches = [cache for row, cache, _ in self.attention_commits if row == 0]
                compact_ragged_caches(caches, self.catlass, self.batch_write_slots,
                                     path, sampled, offsets, width)
                features = [hidden, *(self.aux_hidden_states or [])]
                snapshots = [torch.index_select(feature, 0, path) for feature in features]
                tokens = torch.index_select(inputs, 0, path)
                for feature, snapshot in zip(features, snapshots):
                    feature[:total].copy_(snapshot)
                inputs.copy_(tokens)
        elif uniform:
            from vllm_ascend.worker.v2.spec_decode.tree_commit_graph import BatchTreeCommit
            if not hasattr(self, "batch_commit"):
                self.batch_commit = BatchTreeCommit()
            outputs, sampled, rejected, status = self.batch_commit.run(self, hidden, batch, predictions)
        if uniform or ragged is not None:
            self.pending_checks = (torch.isfinite(logits).all(), status.bool().all())
            batch.positions.copy_(self.linear_positions)
            self.verification_pending = False
            self.attention_commits.clear(); self.gdn_commits.clear()
            result = SamplerOutput(sampled_token_ids=outputs, logprobs_tensors=None, num_nans=None,
                                   num_sampled=sampled, num_rejected=rejected)
            return result, sampled, rejected
        outputs, counts, rejects, checks = [], [], [], []
        features = [hidden, *(self.aux_hidden_states or [])]
        for row, (start, end, base, tree) in enumerate(self.rows):
            lo, hi = map(int, batch.cu_num_logits_np[row:row + 2])
            if len(tree.parents):
                inputs = batch.input_ids[start:end]
                row_predictions = predictions[lo:hi]
                offsets = getattr(self, "shared_row_offsets", {}).get(row)
                if offsets is not None:
                    out, path, count, rejected, status = self._walk_and_commit_shared_row(
                        row, tree, inputs, row_predictions, offsets
                    )
                else:
                    out, path, count, rejected, status = walk_tree(
                        tree, inputs, row_predictions, width, return_status=True)
                    caches = [cache for request_row, cache, _ in self.attention_commits
                              if request_row == row]
                    compact_device_caches(self.catlass_rows[row], caches, path, count)
                indices = path + start
                snapshots = [torch.index_select(feature, 0, indices) for feature in features]
                ids = torch.index_select(batch.input_ids, 0, indices)
                for feature, snapshot in zip(features, snapshots):
                    feature[start:end].copy_(snapshot)
                batch.input_ids[start:end].copy_(ids)
                checks.append(status)
            else:
                complete = base + end - start >= int(batch.prefill_len_np[row])
                out = torch.full((1, width), -1, device=logits.device, dtype=torch.int32)
                if complete:
                    out[:, 0].copy_(predictions[lo:lo + 1])
                count = torch.full((1,), int(complete), device=logits.device, dtype=torch.int32)
                rejected = torch.zeros_like(count)
            outputs.append(out); counts.append(count); rejects.append(rejected)
        self.pending_checks = (torch.isfinite(logits).all(), torch.cat(checks).bool().all())
        batch.positions.copy_(self.linear_positions)
        self.verification_pending = False
        self.attention_commits.clear()
        self.gdn_commits.clear()
        sampled, rejected = torch.cat(counts), torch.cat(rejects)
        result = SamplerOutput(sampled_token_ids=torch.cat(outputs), logprobs_tensors=None,
                               num_nans=None, num_sampled=sampled, num_rejected=rejected)
        return result, sampled, rejected

    def _walk_and_commit_shared_row(self, row, tree, inputs, predictions, offsets):
        from vllm_ascend.worker.v2.spec_decode.tree_device import (
            compact_ragged_caches,
            walk_ragged_trees,
        )

        width = self.runner.num_speculative_steps + 1
        backend = self.catlass_rows[row]
        caches = [cache for request_row, cache, _ in self.attention_commits if request_row == row]
        addresses = {factor: slots for factor, (_, slots) in backend.address_buffers.items()}
        with torch.profiler.record_function("native_tree::shared_row_commit"):
            result = walk_ragged_trees(tree.metadata, offsets, inputs, predictions, width)
            _, path, sampled, _, _ = result
            compact_ragged_caches(caches, backend, addresses, path, sampled, offsets, width)
        return result

    def _sample_device_tree(self, hidden, logits, batch):
        from vllm_ascend.worker.v2.spec_decode.tree_device import walk_tree, compact_device_caches

        start, end, _, tree = self.rows[0]
        local = torch.cat((torch.zeros(1, device=logits.device, dtype=torch.int32),
                           tree.depths.to(torch.int32)))
        if logits.shape[0] != end - start:
            raise ValueError("Device tree logits/query mismatch")
        finite_logits = torch.isfinite(logits).all()
        predictions, _ = self.runner.sampler.sample(
            logits, batch.expanded_idx_mapping, batch.idx_mapping, batch.idx_mapping_np,
            batch.positions[batch.logits_indices], batch.input_ids[batch.logits_indices],
            local, return_logprobs=False)
        offsets = getattr(self, "shared_row_offsets", {}).get(0)
        if self.graph_mode and offsets is None:
            from vllm_ascend.worker.v2.spec_decode.tree_commit_graph import TreeCommitGraph
            if not hasattr(self, "commit_graph"):
                self.commit_graph = TreeCommitGraph()
            outputs, sampled, rejected, status = self.commit_graph.run(
                self, tree, batch.input_ids[start:end], predictions, hidden, start, end)
            if not getattr(self, "_commit_graph_logged", False):
                self.logger.info("Native tree acceptance/KV/features commit graph replay")
                self._commit_graph_logged = True
        else:
            inputs = batch.input_ids[start:end]
            if offsets is not None:
                # The BS1 shared fallback runs an eager target; capturing
                # against its transient hidden buffers would keep recapturing.
                outputs, path, sampled, rejected, status = self._walk_and_commit_shared_row(
                    0, tree, inputs, predictions, offsets
                )
            else:
                outputs, path, sampled, rejected, status = walk_tree(
                    tree, inputs, predictions, self.runner.num_speculative_steps + 1,
                    return_status=True)
                compact_device_caches(
                    self.catlass, [cache for _, cache, _ in self.attention_commits], path, sampled
                )
            indices = path + start
            features = [hidden, *(self.aux_hidden_states or [])]
            selected = [torch.index_select(feature, 0, indices) for feature in features]
            ids = torch.index_select(batch.input_ids, 0, indices)
            for feature, snapshot in zip(features, selected):
                feature[start:end].copy_(snapshot)
            batch.input_ids[start:end].copy_(ids)
        self.pending_checks = (finite_logits, status)
        spec = self.runner.speculator
        if getattr(spec, "_warmup_last_drafts", None) is not None:
            slot = batch.idx_mapping[0].long()
            n = end - start - 1
            previous = spec._warmup_last_drafts[slot, :n]
            spec._warmup_last_drafts[slot, :n] = torch.where(
                torch.arange(n, device=outputs.device) < sampled[0] - 1, outputs[0, :n], previous)
        batch.positions.copy_(self.linear_positions)
        self.verification_pending = False
        self.attention_commits.clear()
        self.gdn_commits.clear()
        result = SamplerOutput(sampled_token_ids=outputs, logprobs_tensors=None, num_nans=None,
                               num_sampled=sampled, num_rejected=rejected)
        return result, sampled, rejected


class TreeModelState:
    """Delegate native model state, adding tree metadata and text MRoPE."""

    def __init__(self, state, runtime):
        self.state, self.runtime = state, runtime

    def __setattr__(self, name, value):
        if name in ("state", "runtime"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.state, name, value)

    def __getattr__(self, name):
        return getattr(self.state, name)

    def prepare_attn(self, *args, **kwargs):
        metadata = self.state.prepare_attn(*args, **kwargs)
        if self.runtime.capture_preparing and kwargs.get("for_capture", False):
            self.runtime.prepare_graph_capture(args[0])
        return self.runtime.decorate_metadata(metadata)

    def prepare_inputs(self, batch, req_states):
        inputs = self.state.prepare_inputs(batch, req_states)
        if self.runtime.active:
            positions = inputs.get("positions")
            if positions is not None and positions.ndim == 2:
                # Text MRoPE: T/H/W use the same depth-based logical position.
                # Preserve the native MRoPE buffer address used by graph capture.
                positions.copy_(batch.positions.unsqueeze(0).expand(
                    positions.shape[0], -1))
        return inputs

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        # Every tree commit materializes the final recurrent/conv state in slot
        # zero; native linear speculative offsets must not be applied next round.
        state_samples = 1 if self.runtime.has_recurrent_layers else num_sampled
        return self.state.postprocess_state(idx_mapping, state_samples, num_computed_tokens)
