# SPDX-License-Identifier: Apache-2.0
"""Fixed-width and packed Catlass target graphs on native V2 buffers."""
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.logger import logger
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


class TreeAclGraphManager(ModelAclGraphManager):
    def _init_candidates(self):
        # Shared verification uses the existing capture entry point, with an
        # exact (request count, total query count) descriptor and no row padding.
        self.shared_decode_descs = {}
        options = self.vllm_config.additional_config["native_tree_config"]
        budget = options.get("shared_tree_budget")
        per_request = options.get("shared_tree_budget_per_request")
        sizes = self.compilation_config.cudagraph_capture_sizes or ()
        if self.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            shapes = []
            if per_request is not None:
                shapes = [(bs, bs * per_request) for bs in range(self.max_num_reqs, 0, -1)]
                shapes.extend(options.get("shared_tree_extra_graph_shapes") or ())
            elif budget is not None and budget > self.max_num_reqs:
                shapes = [(self.max_num_reqs, budget)]
            self.shared_decode_descs = {
                (bs, total): BatchExecutionDescriptor(
                    CUDAGraphMode.FULL, total, bs, max_query_len=min(self.decode_query_len, total - bs + 1)
                )
                for bs, total in shapes if total in sizes
            }
            if self.shared_decode_descs:
                self._capture_descs[CUDAGraphMode.FULL] = list(self.shared_decode_descs.values())
                return
        super()._init_candidates()

    def capture(self, *args, **kwargs):
        runtime = self.model_runner.native_tree
        runtime.capture_preparing = True
        runtime.graph_caches.clear()
        try:
            return super().capture(*args, **kwargs)
        finally:
            runtime.capture_preparing = False
            runtime.active = False
            runtime.rows = []
            runtime.attention_commits.clear()

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras,
                 max_query_len=None, num_ubatches=1):
        shared_descs = getattr(self, "shared_decode_descs", {})
        if shared_descs:
            shared = shared_descs.get((num_reqs, num_tokens))
            if (shared is not None and not getattr(self.model_runner, "tree_graph_dummy", False)
                    and getattr(self.model_runner, "shared_tree_graph_eligible", False)
                    and max_query_len is not None and 0 < max_query_len <= shared.max_query_len
                    and num_active_loras == 0 and num_ubatches == 1 and shared in self.graphs):
                return shared
            return BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, num_reqs,
                                            num_active_loras=num_active_loras)
        if (getattr(self.model_runner, "tree_graph_dummy", False)
                or num_reqs < 1 or num_tokens != num_reqs * self.decode_query_len
                or uniform_token_count != self.decode_query_len):
            return BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, num_reqs,
                                            num_active_loras=num_active_loras)
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras,
                                max_query_len=max_query_len, num_ubatches=num_ubatches)
        # Do not execute padded requests against real KV: only exact shapes replay.
        if desc.num_tokens != num_tokens or desc.num_reqs != num_reqs:
            return BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, num_reqs,
                                            num_active_loras=num_active_loras)
        return desc

    def run_fullgraph(self, desc):
        runtime = self.model_runner.native_tree
        # Catlass buffers were updated on this stream before replay, without
        # FIA task-handle updates.
        if desc == self.shared_decode_descs.get((desc.num_reqs, desc.num_tokens)):
            runtime.prepare_graph_replay(desc.num_tokens, packed_reqs=desc.num_reqs)
            with torch.profiler.record_function("native_tree::shared_target_graph_replay"):
                output = ModelCudaGraphManager.run_fullgraph(self, desc)
            logger.info_once("Native tree shared FULL_DECODE_ONLY replay: requests=%d tokens=%d",
                             desc.num_reqs, desc.num_tokens)
            return output

        runtime.prepare_graph_replay(desc.num_tokens)
        logger.info_once("Native tree FULL_DECODE_ONLY replay: tokens=%d", desc.num_tokens)
        return ModelCudaGraphManager.run_fullgraph(self, desc)
