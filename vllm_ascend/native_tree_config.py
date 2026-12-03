# SPDX-License-Identifier: Apache-2.0
"""Explicit admission checks for the experimental native V2 tree backend."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class NativeTreeConfig:
    candidate_width: int = 20
    attention_backend: str = "reference"
    catlass_library: str | None = None
    fuse_qkv_rope: bool = True
    candidate_topk_library: str | None = None
    batched_candidate_selection: bool = False
    # Omitted/null keeps fixed per-request verification. A positive value
    # enables redistribution and includes one anchor per eligible request.
    shared_tree_budget: int | None = None
    # If set, each eligible row contributes this many positions to the pool.
    shared_tree_budget_per_request: int | None = None
    # Additional exact (requests, packed queries) target graph shapes.
    shared_tree_extra_graph_shapes: list[list[int]] | None = None
    fused_shared_tree_builder: bool = False
    catlass_kv_splits: int = 1

    def __post_init__(self):
        if type(self.catlass_kv_splits) is not int or self.catlass_kv_splits not in (1, 2):
            raise ValueError("catlass_kv_splits must be 1 or 2")
        if self.catlass_kv_splits == 2 and self.attention_backend != "catlass_a2":
            raise ValueError("catlass_kv_splits=2 requires catlass_a2")
        if type(self.fuse_qkv_rope) is not bool:
            raise ValueError("native_tree_config.fuse_qkv_rope must be a boolean")
        if self.attention_backend not in ("reference", "catlass_a2"):
            raise ValueError("Unknown native tree attention_backend")
        if type(self.candidate_width) is not int or self.candidate_width < 1:
            raise ValueError("native_tree_config.candidate_width must be a positive integer")
        if type(self.batched_candidate_selection) is not bool:
            raise ValueError("native_tree_config.batched_candidate_selection must be a boolean")
        if self.batched_candidate_selection and self.attention_backend != "catlass_a2":
            raise ValueError("Batched candidate selection requires catlass_a2")
        if self.candidate_topk_library is not None:
            if not isinstance(self.candidate_topk_library, str) or not self.candidate_topk_library.strip():
                raise ValueError("native_tree_config.candidate_topk_library must be a shared-library path")
            if self.attention_backend != "catlass_a2" or self.candidate_width > 32:
                raise ValueError("Ascend Tree TopK requires catlass_a2 and candidate_width <= 32")

        if self.shared_tree_budget is not None:
            if type(self.shared_tree_budget) is not int or self.shared_tree_budget < 1:
                raise ValueError("shared_tree_budget must be a positive integer including anchors")
            if self.attention_backend != "catlass_a2":
                raise ValueError("shared_tree_budget requires catlass_a2")
        if type(self.fused_shared_tree_builder) is not bool:
            raise ValueError("fused_shared_tree_builder must be a boolean")
        if self.fused_shared_tree_builder and self.shared_tree_budget is None:
            raise ValueError("fused_shared_tree_builder requires shared_tree_budget")
        per_request = self.shared_tree_budget_per_request
        if per_request is not None:
            if type(per_request) is not int or per_request < 2:
                raise ValueError("shared_tree_budget_per_request must be an integer >= 2 including the anchor")
            if self.shared_tree_budget is None:
                raise ValueError("shared_tree_budget_per_request requires shared_tree_budget")
        extra_shapes = self.shared_tree_extra_graph_shapes
        if extra_shapes is not None:
            if per_request is None:
                raise ValueError("shared_tree_extra_graph_shapes requires shared_tree_budget_per_request")
            if not isinstance(extra_shapes, (list, tuple)) or any(
                not isinstance(shape, (list, tuple))
                or len(shape) != 2
                or any(type(value) is not int for value in shape)
                or not 1 <= shape[0] < shape[1]
                for shape in extra_shapes
            ):
                raise ValueError(
                    "shared_tree_extra_graph_shapes must contain [requests, total_queries] "
                    "integer pairs with at least one draft query"
                )

    def validate_engine(self, config):
        if self.attention_backend == "catlass_a2":
            self.validate_catlass(config)
        spec = config.speculative_config
        if spec is None or not spec.use_domino():
            raise ValueError("native_tree_config requires speculative_config.method=domino")
        budget = getattr(spec, "tree_budget", None)
        depth = getattr(spec.draft_model_config.hf_config, "block_size", 0)
        if budget is None or not 2 <= budget <= 1 + self.candidate_width * depth:
            raise ValueError("Set speculative_config.tree_budget in [2, 1 + candidate_width * block_size]")
        if spec.num_speculative_tokens != budget - 1:
            raise ValueError("Native tree verification count must equal tree_budget - 1")
        if config.additional_config.get("domino_tree_config") is not None:
            raise ValueError("native_tree_config and domino_tree_config are mutually exclusive")
        if not config.use_v2_model_runner:
            raise ValueError("Native tree requires V2")
        if not config.model_config.enforce_eager:
            if self.attention_backend != "catlass_a2":
                self.configure_piecewise(config.compilation_config)
        p = config.parallel_config
        for name in ("pipeline_parallel_size", "prefill_context_parallel_size",
                     "decode_context_parallel_size"):
            if getattr(p, name, 1) != 1:
                raise ValueError("Native tree requires PP/PCP/DCP=1")
        tp = getattr(p, "tensor_parallel_size", 1)
        if getattr(spec, "draft_tensor_parallel_size", None) not in (None, tp):
            raise ValueError("Native tree requires draft TP equal to target TP")
        if p.enable_expert_parallel or getattr(p, "enable_dbo", False):
            raise ValueError("Native tree requires EP and dual batch overlap disabled")
        if config.cache_config.enable_prefix_caching:
            raise ValueError("Native tree prefix caching is not implemented")
        if config.cache_config.mamba_cache_mode != "none":
            raise ValueError("Native tree requires mamba_cache_mode=none")
        if config.cache_config.cache_dtype not in ("auto", "bfloat16", "float16"):
            raise ValueError("Native tree requires unquantized KV cache")
        if config.additional_config.get("enable_kv_nz", False):
            raise ValueError("Native tree requires ND KV cache (enable_kv_nz=false)")
        for name in ("lora_config", "kv_transfer_config", "ec_transfer_config"):
            if getattr(config, name, None) is not None:
                raise ValueError(f"Native tree does not yet support {name}")
        if getattr(config, "watermark_config", None) is not None:
            raise ValueError("Native tree does not yet support watermarking")
        if spec.draft_sample_method != "greedy":
            raise ValueError("Native tree requires greedy draft sampling")

    def validate_catlass(self, config):
        model = config.model_config
        hf = getattr(model, "hf_text_config", None) or model.hf_config
        parallel = config.parallel_config
        if (hf.model_type != "qwen3" or hf.num_attention_heads != 32
                or hf.num_key_value_heads != 8
                or getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads) != 128):
            raise ValueError("catlass_a2 requires Qwen3 with Hq=32, Hkv=8, head_dim=128")
        if str(model.dtype).split(".")[-1] != "bfloat16":
            raise ValueError("catlass_a2 requires bfloat16")
        if not model.enforce_eager:
            compilation = getattr(config, "compilation_config", None)
            if compilation is None:
                raise ValueError("catlass_a2 graphs require explicit compilation_config")
            mode = getattr(compilation.cudagraph_mode, "name", compilation.cudagraph_mode)
            if mode != "FULL_DECODE_ONLY":
                raise ValueError("catlass_a2 supports eager or FULL_DECODE_ONLY")
            if getattr(compilation, "mode", 0) != 0:
                raise ValueError("catlass_a2 FULL_DECODE_ONLY requires compilation_config.mode=0")
            passes = getattr(compilation, "pass_config", None)
            for name in ("fuse_attn_quant", "fuse_qk_norm_rope_kvcache", "enable_sp", "fuse_gemm_comms"):
                if getattr(passes, name, False):
                    raise ValueError(f"catlass_a2 full graph requires {name}=false")
        if (parallel.tensor_parallel_size != 1 or parallel.data_parallel_size != 1
                or config.scheduler_config.async_scheduling):
            raise ValueError("catlass_a2 requires TP=DP=1 and synchronous scheduling")
        if config.cache_config.block_size != 128:
            raise ValueError("catlass_a2 requires block_size=128")
        budget = getattr(config.speculative_config, "tree_budget", None)
        max_reqs = config.scheduler_config.max_num_seqs
        if self.catlass_kv_splits == 2 and budget is not None and budget > 32:
            raise ValueError("Catlass Split-KV supports at most 32 verification queries per request")
        max_budget = 64 if max_reqs == 1 and self.shared_tree_budget is None else 32
        if budget is None or not 2 <= budget <= max_budget:
            raise ValueError(f"catlass_a2 requires tree_budget in [2,{max_budget}], including anchor")
        if self.shared_tree_budget is not None:
            if not max_reqs <= self.shared_tree_budget <= max_reqs * budget:
                raise ValueError(
                    "shared_tree_budget must be between max_num_seqs and max_num_seqs * tree_budget"
                )
            per_request = self.shared_tree_budget_per_request
            if per_request is not None and self.shared_tree_budget < max_reqs * per_request:
                raise ValueError(
                    "shared_tree_budget must cover max_num_seqs * shared_tree_budget_per_request"
                )
            for requests, queries in self.shared_tree_extra_graph_shapes or ():
                if requests > max_reqs or queries > min(requests * budget, self.shared_tree_budget):
                    raise ValueError(
                        f"Shared tree graph shape ({requests}, {queries}) exceeds "
                        "max_num_seqs, tree_budget or shared_tree_budget"
                    )
            if (getattr(config.speculative_config, "enable_adaptive_verification", False)
                    or getattr(config.speculative_config, "num_speculative_tokens_per_batch_size", None)):
                raise ValueError("shared_tree_budget cannot be combined with other dynamic draft sizing")
        if not self.catlass_library:
            raise ValueError("catlass_a2 requires an explicit catlass_library path")
    def configure_piecewise(self, compilation):
        """Keep dynamic tree/cache operations outside native graph partitions."""
        mode = getattr(compilation.cudagraph_mode, "name", compilation.cudagraph_mode)
        if mode != "PIECEWISE":
            raise ValueError("Native tree supports eager or PIECEWISE, not FULL graphs")
        passes = getattr(compilation, "pass_config", None)
        for name in ("fuse_attn_quant", "fuse_qk_norm_rope_kvcache", "enable_sp", "fuse_gemm_comms"):
            if getattr(passes, name, False):
                raise ValueError(f"Native tree PIECEWISE requires {name}=false")
        # None lets the platform install the complete default splitting list.
        # Explicit lists must still split both dynamic tree attention cores.
        if compilation.splitting_ops is not None:
            required = ("vllm::unified_attention_with_output", "vllm::qwen_gdn_attention_core")
            for op in required:
                if op not in compilation.splitting_ops:
                    compilation.splitting_ops.append(op)

    def validate_request(self, inputs, params):
        if inputs.get("type") != "token" or inputs.get("mm_kwargs") or inputs.get("mm_hashes"):
            raise ValueError("Native tree currently supports text only")
        if not math.isfinite(params.temperature) or params.temperature < 0:
            raise ValueError("Native tree requires finite temperature >= 0")
        for name, default in (("presence_penalty", 0), ("frequency_penalty", 0),
                              ("repetition_penalty", 1), ("min_tokens", 0)):
            if getattr(params, name, default) != default:
                raise ValueError(f"Native tree requires {name}={default}")
        for name in ("logprobs", "prompt_logprobs", "logit_bias", "allowed_token_ids",
                     "bad_words", "structured_outputs", "logits_processors",
                     "prompt_logprob_token_ids", "return_sampling_mask"):
            value = getattr(params, name, None)
            if value is not None and value is not False and value != [] and value != {}:
                raise ValueError(f"Native tree does not yet support {name}")
