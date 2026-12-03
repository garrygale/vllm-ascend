# SPDX-License-Identifier: Apache-2.0
"""Host-side TP/DP isolation, async ownership and native graph-boundary tests."""
import ast
from copy import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Config = load("compat_config", "native_tree_config.py").NativeTreeConfig
layout = load("compat_layout", "worker/v2/spec_decode/tree_layout.py")
Control = load("compat_control", "worker/v2/spec_decode/tree_tp_control.py").TreeTPControl


def config(tp=1, dp=1, async_=False, mode=None):
    return NS(speculative_config=NS(use_domino=lambda: True, tree_budget=16,
        num_speculative_tokens=15, draft_model_config=NS(hf_config=NS(block_size=7)),
        draft_tensor_parallel_size=tp, draft_sample_method="greedy"),
        additional_config={}, use_v2_model_runner=True,
        parallel_config=NS(tensor_parallel_size=tp, data_parallel_size=dp,
                           pipeline_parallel_size=1, enable_expert_parallel=False),
        scheduler_config=NS(async_scheduling=async_),
        model_config=NS(enforce_eager=mode is None),
        compilation_config=NS(cudagraph_mode=mode, splitting_ops=[], pass_config=NS()),
        cache_config=NS(enable_prefix_caching=False, mamba_cache_mode="none", cache_dtype="auto"))


def runtime_class():
    source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
    source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
    env = {"torch": NS(npu=NS(is_current_stream_capturing=lambda: True))}
    exec(compile(source, "<tree runtime>", "exec"), env)
    return env["NativeTreeRuntime"]


class CompatibilityTests(unittest.TestCase):
    def test_domino_registers_ascend_draft_before_loading(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/domino/speculator.py")
                           .read_text(encoding="utf-8"))
        ensure = next(n for n in source.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_ensure_ascend_domino_registration")
        ensure.body = [n for n in ensure.body if not isinstance(n, ast.ImportFrom)]
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
                   and n.name == "AscendDominoSpeculator")
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == "__init__"]

        class BaseModel:
            pass

        class AscendModel(BaseModel):
            pass

        class CustomModel(BaseModel):
            pass

        class Parent:
            def __init__(self, cfg, device):
                draft = cfg.speculative_config.draft_model_config
                self.model_cls, _ = draft.registry.resolve_model_cls(
                    draft.hf_config.architectures, draft
                )

        env = {"Qwen3DominoForCausalLM": BaseModel, "AscendDominoSpeculator": Parent,
               "DominoSpeculator": Parent, "VllmConfig": object, "torch": NS(device=object),
               "logger": NS(info=lambda *args: None)}
        exec(compile(ast.Module(body=[ensure, cls], type_ignores=[]), "<domino registry>", "exec"), env)
        for arch in ("Qwen3DominoModel", "DominoDraftModel"):
            for original in (BaseModel, AscendModel, CustomModel):
                with self.subTest(architecture=arch, original=original):
                    registry_entries = {arch: original}
                    calls = []

                    def register(name, model_path):
                        calls.append((name, model_path))
                        registry_entries[name] = AscendModel

                    registry = NS(resolve_model_cls=lambda names, model_config: (registry_entries[names[0]], names[0]),
                                  register_model=register)
                    draft = NS(hf_config=NS(architectures=[arch]), registry=registry)
                    cfg = NS(speculative_config=NS(draft_model_config=draft))
                    speculator = env["AscendDominoSpeculator"](cfg, None)
                    expected = AscendModel if original is BaseModel else original
                    self.assertIs(speculator.model_cls, expected)
                    self.assertEqual(calls, [
                        (arch, "vllm_ascend.models.qwen3_domino:AscendQwen3DominoForCausalLM")
                    ] if original is BaseModel else [])

    def test_tree_draft_delegates_graph_mode_without_changing_target_config(self):
        # Execute the real subclass method with a parent that records the mode
        # handed to its manager; no NPU or imported vLLM runtime is required.
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_speculator.py").read_text(encoding="utf-8"))
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef))
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == "init_cudagraph_manager"]
        modes = NS(NONE="NONE")

        class Parent:
            def init_cudagraph_manager(self, mode):
                self.query_cudagraph_manager = NS(
                    mode=mode, needs_capture=lambda: mode != "NONE",
                    sizes=self.vllm_config.compilation_config.cudagraph_capture_sizes,
                )

        env = {"AscendDominoSpeculator": Parent, "CUDAGraphMode": modes,
               "init_logger": lambda name: NS(info=lambda *args: None), "copy": copy}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<tree draft graph>", "exec"), env)
        for target_mode in ("NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL"):
            for budget, draft_eager in ((None, False), (32, False), (32, True)):
                with self.subTest(target_mode=target_mode, budget=budget, draft_eager=draft_eager):
                    spec = env["AscendDominoTreeSpeculator"]()
                    cfg = config(mode=target_mode)
                    cfg.compilation_config.cudagraph_capture_sizes = [32]
                    cfg.speculative_config.enforce_eager = draft_eager
                    spec.vllm_config = cfg
                    spec.speculative_config = cfg.speculative_config
                    spec.shared_tree_budget = budget
                    spec.tree_depth = 7
                    spec.max_num_reqs = 4
                    spec.tree_logger = NS(info=lambda *args: None)
                    before = repr(cfg)
                    spec.init_cudagraph_manager(target_mode)
                    self.assertEqual(spec.query_cudagraph_manager.mode, target_mode)
                    expected = [7, 14, 21, 28] if budget and not draft_eager else [32]
                    self.assertEqual(spec.query_cudagraph_manager.sizes, expected)
                    self.assertIs(spec.vllm_config, cfg)
                    self.assertEqual(repr(cfg), before)

    def test_supported_config_matrix_preserves_graph_boundaries(self):
        for tp in (1, 2, 4):
            for dp in (1, 2):
                for async_ in (False, True):
                    for mode in (None, "PIECEWISE"):
                        cfg = config(tp, dp, async_, mode)
                        Config().validate_engine(cfg)
                        if mode:
                            self.assertIn("vllm::qwen_gdn_attention_core", cfg.compilation_config.splitting_ops)
                            self.assertIn("vllm::unified_attention_with_output", cfg.compilation_config.splitting_ops)
                            Config().validate_engine(cfg)
                            self.assertEqual(len(cfg.compilation_config.splitting_ops), 2)

    def test_unsupported_parallel_and_fused_attention_still_rejected(self):
        for key in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
            cfg = config()
            setattr(cfg.parallel_config, key, 2)
            with self.assertRaises(ValueError): Config().validate_engine(cfg)
        for key in ("enable_expert_parallel", "enable_dbo"):
            cfg = config()
            setattr(cfg.parallel_config, key, True)
            with self.assertRaises(ValueError): Config().validate_engine(cfg)
        cfg = config(tp=2)
        cfg.speculative_config.draft_tensor_parallel_size = 1
        with self.assertRaises(ValueError): Config().validate_engine(cfg)
        for key in ("fuse_attn_quant", "fuse_qk_norm_rope_kvcache", "enable_sp", "fuse_gemm_comms"):
            cfg = config(mode="PIECEWISE")
            setattr(cfg.compilation_config.pass_config, key, True)
            with self.assertRaises(ValueError): Config().validate_engine(cfg)
        for mode in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            with self.assertRaises(ValueError): Config().validate_engine(config(mode=mode))

    def test_default_splits_remain_platform_owned(self):
        cfg = config(mode="PIECEWISE")
        cfg.compilation_config.splitting_ops = None
        Config().validate_engine(cfg)
        self.assertIsNone(cfg.compilation_config.splitting_ops)

    def test_async_bound_snapshot_survives_next_proposal_and_slot_reuse(self):
        trees = layout.RequestTrees()
        first = layout.NativeTreeLayout((-1, -1, 1), (1, 1, 2))
        second = layout.NativeTreeLayout((-1, 0, 1), (1, 2, 3))
        trees.publish(3, "request", first, [10, 20, 30])
        snapshot = trees.snapshot("request", 2)
        trees.publish(3, "request", second, [40, 50, 60])
        self.assertEqual(snapshot, (first.truncate(2), (10, 20)))
        self.assertEqual(trees.snapshot("request", 3), (second, (40, 50, 60)))
        trees.remove(3)
        with self.assertRaises(ValueError): trees.snapshot("request", 1)
        self.assertEqual(snapshot[1], (10, 20))
        self.assertEqual(trees.snapshot("prefill", 0), (layout.NativeTreeLayout((), ()), None))
        with self.assertRaises(ValueError): trees.publish(3, "bad", second, [1])

    def test_reused_metadata_drops_stale_tree_on_idle_dp_rank(self):
        runtime = object.__new__(runtime_class())
        runtime.runner = NS(kv_cache_config=NS(kv_cache_groups=[NS(layer_names=["attn", "gdn"])]))
        metadata = {"attn": NS(), "gdn": NS()}
        runtime.active = True
        runtime.decorate_metadata(metadata)
        self.assertIs(metadata["attn"].native_tree[0], runtime)
        runtime.active = False
        runtime.decorate_metadata(metadata)
        self.assertFalse(hasattr(metadata["attn"], "native_tree"))
        self.assertFalse(hasattr(metadata["gdn"], "native_tree"))

    def test_dynamic_core_fails_if_accidentally_captured(self):
        runtime = object.__new__(runtime_class())
        runtime.piecewise = True
        with self.assertRaisesRegex(RuntimeError, "outside PIECEWISE"):
            runtime._check_eager_partition()
        runtime.piecewise = False
        runtime._check_eager_partition()

    def test_next_batch_cannot_overwrite_pending_verification(self):
        runtime = object.__new__(runtime_class())
        runtime.verification_pending = True
        with self.assertRaisesRegex(RuntimeError, "must commit"):
            runtime.begin(None, None, None)

    def test_tp_driver_decisions_and_failures_are_group_local(self):
        class Group:
            def __init__(self, rank, queue): self.rank_in_group, self.queue = rank, queue
            def broadcast_object(self, obj, src):
                if self.rank_in_group == src: self.queue.append(obj); return obj
                return self.queue.pop(0)
        for payload in ([1, 3], [8, 9]):  # independent DP replicas/TP groups
            queue = []
            driver, follower = Control(Group(0, queue)), Control(Group(1, queue))
            self.assertEqual(driver.run(lambda: payload), payload)
            self.assertEqual(follower.run(lambda: self.fail("Follower must not select")), payload)
            def fail(): raise ValueError("bad logits")
            with self.assertRaisesRegex(RuntimeError, "bad logits"): driver.run(fail)
            with self.assertRaisesRegex(RuntimeError, "bad logits"): follower.run(lambda: None)

    def test_tree_mrope_updates_native_buffer_without_replacing_graph_input(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {}
        exec(compile(source, "<tree state>", "exec"), env)
        writes = []
        positions = NS(ndim=2, shape=(3, 4), copy_=lambda x: writes.append(x))
        state = NS(prepare_inputs=lambda *a: {"positions": positions})
        wrapper = env["TreeModelState"](state, NS(active=True))
        for marker in ("first-tree", "second-tree"):
            batch = NS(positions=NS(unsqueeze=lambda dim: NS(expand=lambda *a: marker)))
            result = wrapper.prepare_inputs(batch, None)
            self.assertIs(result["positions"], positions)
        self.assertEqual(writes, ["first-tree", "second-tree"])
    def test_first_linear_sample_is_broadcast_before_drafting(self):
        runtime = object.__new__(runtime_class())
        calls = []
        runtime.tp_control = NS(group=NS(broadcast=lambda x, src: calls.append((x, src))))
        result = (NS(sampled_token_ids="tokens"), "accepted", "rejected")
        self.assertIs(runtime.synchronize_linear_output(result), result)
        self.assertEqual(calls, [("tokens", 0), ("accepted", 0), ("rejected", 0)])


class TargetArchitectureTests(unittest.TestCase):
    def setUp(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        self.env = {"init_logger": lambda name: NS(info=lambda *args: None)}
        exec(compile(source, "<tree runtime>", "exec"), self.env)

    def runner(self, model_type, layers):
        model = NS(model=NS(config=NS(model_type=model_type), layers=layers))
        return NS(model=model, vllm_config=config(), model_config=NS(enforce_eager=True),
                  num_speculative_steps=15)

    def attention_layer(self, **kwargs):
        return NS(self_attn=NS(dual_chunk_attention_config=None,
                              attn=NS(sliding_window=None)), **kwargs)

    def test_qwen3_without_hybrid_layer_type_initializes(self):
        runner = self.runner("qwen3", [self.attention_layer()])
        runtime = self.env["NativeTreeRuntime"](runner, Config())
        self.assertFalse(runtime.has_recurrent_layers)
        self.assertIs(runtime.runner, runner)

    def test_hybrid_model_keeps_recurrent_state_handling(self):
        layers = [self.attention_layer(layer_type="full_attention"),
                  NS(layer_type="linear_attention",
                     linear_attn=NS(num_k_heads=4, num_v_heads=8, tp_size=2))]
        runner = self.runner("qwen3_5_moe_text", layers)
        language_model = runner.model
        runner.model = NS(get_language_model=lambda: language_model)
        runtime = self.env["NativeTreeRuntime"](runner, Config())
        self.assertTrue(runtime.has_recurrent_layers)

    def test_unknown_model_and_missing_hybrid_layer_type_still_fail(self):
        for model_type in ("qwen2", "qwen3_5_text"):
            with self.subTest(model_type=model_type), self.assertRaises(ValueError):
                self.env["NativeTreeRuntime"](
                    self.runner(model_type, [self.attention_layer()]), Config())

    def test_qwen3_sliding_window_is_not_silently_treated_as_full_attention(self):
        layer = self.attention_layer()
        layer.self_attn.attn.sliding_window = 4096
        with self.assertRaisesRegex(ValueError, "sliding"):
            self.env["NativeTreeRuntime"](self.runner("qwen3", [layer]), Config())

    def test_dense_state_receives_real_sample_counts_hybrid_uses_committed_slot(self):
        sampled, computed = object(), object()
        for hybrid in (False, True):
            calls = []
            state = NS(postprocess_state=lambda *args: calls.append(args))
            wrapper = self.env["TreeModelState"](
                state, NS(has_recurrent_layers=hybrid))
            wrapper.postprocess_state("request-map", sampled, computed)
            self.assertEqual(calls[0][0], "request-map")
            self.assertIs(calls[0][2], computed)
            if hybrid:
                self.assertEqual(calls[0][1], 1)
            else:
                self.assertIs(calls[0][1], sampled)

    def test_qwen3_1d_positions_remain_owned_by_native_batch(self):
        inputs = {}
        wrapper = self.env["TreeModelState"](
            NS(prepare_inputs=lambda *args: inputs), NS(active=True))
        self.assertIs(wrapper.prepare_inputs(NS(positions=object()), None), inputs)

if __name__ == "__main__":
    unittest.main()
