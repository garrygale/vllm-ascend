# SPDX-License-Identifier: Apache-2.0
"""Topology/lifecycle tests without NPU; tensor parity tests run when torch exists.

Contract: flattened candidates keep distinct slots; only the accepted ancestor
path is committed. Compare incremental outputs against full-prefix primitives.
"""
import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


Layout = load("native_layout_test", "worker/v2/spec_decode/tree_layout.py").NativeTreeLayout
Config = load("native_config_test", "native_tree_config.py").NativeTreeConfig


def example_tree(nodes, branch):
    parents = tuple(node // branch - 1 for node in range(nodes))
    depths = []
    for parent in parents:
        depths.append(1 if parent == -1 else depths[parent] + 1)
    return Layout(parents, tuple(depths))


class TopologyTests(unittest.TestCase):
    def test_bfs_siblings_share_depth_but_not_position(self):
        tree = example_tree(6, 2)
        self.assertEqual(tree.parents, (-1, -1, 0, 0, 1, 1))
        self.assertEqual(tree.depths, (1, 1, 2, 2, 2, 2))
        self.assertEqual(tree.path(4), (0, 2, 5))

    def test_every_scheduler_prefix_is_ancestor_closed(self):
        for branch in (1, 2, 3, 8):
            tree = example_tree(31, branch)
            for count in range(32):
                truncated = tree.truncate(count)
                self.assertEqual(len(truncated.visible()), count + 1)
                for node in range(count):
                    self.assertLess(max(truncated.path(node)), count + 1)

    def test_mask_excludes_sibling_and_descendant(self):
        mask = example_tree(6, 2).visible()
        self.assertEqual([i for i, x in enumerate(mask[5]) if x], [0, 2, 5])
        self.assertFalse(mask[2][5])

    def test_parent_logits_select_noncontiguous_path(self):
        tree = example_tree(6, 2)
        accepted, bonus, terminal = tree.walk(
            [10, 20, 30, 40, 50, 60], [20, 999, 50, 1, 2, 77, 3])
        self.assertEqual((accepted, bonus, terminal), ((1, 4), 77, 4))

    def test_root_miss_does_not_accept_a_matching_descendant(self):
        tree = example_tree(6, 2)
        self.assertEqual(tree.walk([10, 20, 30, 40, 50, 60],
                                          [50] * 7), ((), 50, -1))

    def test_invalid_parent_depth_and_scheduled_count_fail(self):
        for parents, depths in (((0,), (1,)), ((-2,), (1,)), ((-1,), (2,))):
            with self.assertRaises(ValueError):
                Layout(parents, depths)
        with self.assertRaises(ValueError):
            example_tree(4, 2).truncate(5)

    def test_request_constraints_fail_before_sampling(self):
        params = NS(temperature=0)
        Config().validate_request({"type": "token"}, params)
        for key, value in (("temperature", -1), ("repetition_penalty", 1.1),
                           ("structured_outputs", {"json": {}}), ("min_tokens", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Config().validate_request({"type": "token"},
                                          NS(**({"temperature": 0} | {key: value})))

    def test_model_state_forwards_writes_to_native_state(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "TreeModelState")
        env = {}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<state>", "exec"), env)
        state = NS(kvpp_is_dummy_run=False)
        wrapped = env["TreeModelState"](state, NS())
        wrapped.kvpp_is_dummy_run = True
        self.assertTrue(state.kvpp_is_dummy_run)

    def test_engine_allows_async_but_rejects_full_graph(self):
        config = NS(
            speculative_config=NS(use_domino=lambda: True, draft_sample_method="greedy",
                tree_budget=16, num_speculative_tokens=15,
                draft_model_config=NS(hf_config=NS(block_size=7))),
            additional_config={}, use_v2_model_runner=True,
            model_config=NS(enforce_eager=True),
            parallel_config=NS(enable_expert_parallel=False),
            scheduler_config=NS(async_scheduling=False),
            cache_config=NS(enable_prefix_caching=False, mamba_cache_mode="none", cache_dtype="auto"))
        Config().validate_engine(config)
        config.scheduler_config.async_scheduling = True
        Config().validate_engine(config)
        config.scheduler_config.async_scheduling = False
        config.model_config.enforce_eager = False
        config.compilation_config = NS(cudagraph_mode="FULL")
        with self.assertRaises(ValueError):
            Config().validate_engine(config)



class NativeRunnerTests(unittest.TestCase):
    def setUp(self):
        class Parent:
            def prepare_attn(self, batch):
                self.events.append("physical_slots")
                return "tables", "slots"

            def sample(self, *args):
                return "ordinary_sample"

            def execute_model(self, *args, **kwargs):
                self.events.append(("native_forward", self.native_tree.active))
                self.execute_model_state = NS(aux_hidden_states=["tap"])
                return "native_forward_result"

        source = ast.parse((ROOT / "worker/v2/model_runner.py").read_text(encoding="utf-8"))
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
                   and n.name == "NPUModelRunner")
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name in ("prepare_attn", "sample", "execute_model")]
        for method in cls.body:
            method.decorator_list = []
        from contextlib import nullcontext
        env = {"GPUModelRunner": Parent, "SchedulerOutput": object, "IntermediateTensors": object,
               "lmhead_tp_enable": lambda: False, "has_kv_transfer_group": lambda: False,
               "should_skip_allreduce_across_dp_group": lambda *a: False,
               "nullcontext": nullcontext,
               "torch": NS(profiler=NS(record_function=lambda _: nullcontext())),
               "_start_profiling_chunk_timing": lambda *a: None,
               "_finish_profiling_chunk_timing": lambda *a: None}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<runner>", "exec"), env)
        self.runner = env["NPUModelRunner"]()
        self.runner.events = []
        self.runner.model_state = NS()
        self.runner.ascend_config = NS(scheduler_config=NS(profiling_chunk_config=None))
        self.runner.vllm_config = NS()
        self.runner.kvpp = NS(complete_forward=lambda: None)
        self.runner._maybe_send_draft_kv = lambda *a: None
        self.runner.native_tree = NS(active=True, verification_pending=False, aux_hidden_states=None,
            begin=lambda *a: self.runner.events.append(("tree_positions", a)),
            sample=lambda *a: "tree_sample", synchronize_linear_output=lambda result: result)

    def test_slots_are_computed_before_tree_positions(self):
        self.assertEqual(self.runner.prepare_attn("batch"), ("tables", "slots"))
        self.assertEqual(self.runner.events, [
            "physical_slots", ("tree_positions", ("batch", "tables", "slots"))])

    def test_native_tree_keeps_native_execute_and_auxiliary_outputs(self):
        result = self.runner.execute_model("schedule")
        self.assertEqual(result, "native_forward_result")
        self.assertEqual(self.runner.events, [("native_forward", False)])
        self.assertEqual(self.runner.native_tree.aux_hidden_states, ["tap"])

    def test_sampling_routes_only_active_tree_batches(self):
        self.assertEqual(self.runner.sample(None, None, None), "tree_sample")
        self.runner.native_tree.active = False
        self.assertEqual(self.runner.sample(None, None, None), "ordinary_sample")


try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for lifecycle adapter")
class LifecycleTests(unittest.TestCase):
    def test_commit_compacts_kv_features_and_gdn_before_next_proposal(self):
        # Executes the actual Python runtime with a small NumPy tensor adapter.
        # This checks lifecycle/indexing, not Torch/NPU operator compatibility.
        class Tensor(np.ndarray):
            def __getitem__(self, key):
                result = super().__getitem__(key)
                return np.asarray(result).view(Tensor) if np.isscalar(result) else result
            def clone(self): return self.copy().view(Tensor)
            def cpu(self): return self
            def long(self): return self.astype(np.int64).view(Tensor)
            def copy_(self, other): self[...] = other; return self
            @property
            def device(self): return "cpu"
        def tensor(x, **kwargs): return np.array(x).view(Tensor)
        fake_torch = NS(tensor=tensor, long=np.int64, int32=np.int32,
                        isfinite=np.isfinite, index_select=lambda x,dim,idx: np.take(x,idx,axis=dim).view(Tensor))
        ops_source = ast.parse((ROOT / "worker/v2/spec_decode/tree_ops.py").read_text(encoding="utf-8-sig"))
        ops_source.body = [n for n in ops_source.body if isinstance(n, ast.FunctionDef)]
        env = {"torch": fake_torch}
        exec(compile(ops_source, "<tree ops>", "exec"), env)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8-sig"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        sampling_source = ast.parse((ROOT / "worker/v2/spec_decode/tree_sampling.py").read_text(encoding="utf-8"))
        sampling_source.body = [n for n in sampling_source.body if isinstance(n, ast.FunctionDef)]
        exec(compile(sampling_source, "<tree sampling>", "exec"), env)
        env.update(SamplerOutput=lambda **kw: NS(**kw), NativeTreeLayout=Layout)
        exec(compile(source, "<tree runtime>", "exec"), env)
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime.catlass = None
        tree = example_tree(6, 2)
        runtime.rows = [(0, 7, 4, tree)]
        runtime.linear_positions = tensor(range(4, 11))
        runtime.logger = NS(info=lambda *a: None)
        cache = tensor(np.arange(5 * 2 * 1 * 1).reshape(5, 2, 1, 1))
        slots = tensor([1, 2, 3, 4, 5, 6, 7])
        expected_cache = env["read_slots"](cache, slots[tensor([0, 2, 5])]).clone()
        runtime.attention_commits = [(0, (cache,), slots)]
        conv = tensor(np.arange(7 * 2 * 3).reshape(7, 2, 3))
        recurrent = tensor(np.arange(7 * 4).reshape(7, 1, 2, 2))
        expected_conv, expected_state = conv[5].copy(), recurrent[5].copy()
        runtime.gdn_commits = [(0, conv, recurrent, tensor(range(7)), 2)]
        hidden = tensor(np.arange(7 * 2).reshape(7, 2))
        aux = tensor(hidden + 100)
        expected_hidden, expected_aux = hidden[[0, 2, 5]].copy(), aux[[0, 2, 5]].copy()
        runtime.aux_hidden_states = [aux, hidden]
        logits = np.full((7, 100), -100.)
        logits[np.arange(7), [10, 99, 60, 1, 2, 77, 3]] = 1
        runtime.runner = NS(num_speculative_steps=6,
            sampler=NS(sample=lambda *a, **kw: (tensor([20, 99, 50, 1, 2, 77, 3]), None)),
            model=NS(compute_logits=lambda x: tensor(logits)))
        # Native sampler chooses a different branch from argmax; commit must follow the draw.
        batch = NS(num_tokens=7, expanded_idx_mapping=tensor([0] * 7), idx_mapping_np=np.array([0]), input_ids=tensor([9, 10, 20, 30, 40, 50, 60]),
                   logits_indices=tensor(range(7)), cu_num_logits_np=[0, 7],
                   idx_mapping=tensor([0]), positions=tensor([4, 5, 5, 6, 6, 6, 6]))
        result, sampled, rejected = runtime.sample(hidden, batch, None)
        self.assertEqual(result.sampled_token_ids[0, :3].tolist(), [20, 50, 77])
        self.assertEqual(sampled.tolist(), [3])
        self.assertEqual(rejected.tolist(), [4])
        np.testing.assert_array_equal(env["read_slots"](cache, slots[:3]), expected_cache)
        np.testing.assert_array_equal(conv[0], expected_conv)
        np.testing.assert_array_equal(recurrent[0], expected_state)
        np.testing.assert_array_equal(hidden[:3], expected_hidden)
        np.testing.assert_array_equal(aux[:3], expected_aux)
        np.testing.assert_array_equal(batch.positions, runtime.linear_positions)
        self.assertEqual(batch.input_ids[:3].tolist(), [9, 20, 50])
        self.assertFalse(runtime.gdn_commits)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable; run these tests on inference host")
class TensorParityTests(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.ops = load("native_ops_test", "worker/v2/spec_decode/tree_ops.py")
        cls.old = load("old_tree_ops_test", "../tests/ut/worker/tree_reference_ops.py")

    def setUp(self):
        context = torch.device(self.device)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        torch.manual_seed(17)
        self.tree = example_tree(6, 2)
        self.nodes = [{"id": 0, "parent_id": -1, "token_id": 1}]
        self.nodes += [{"id": i + 1, "parent_id": p + 1, "token_id": i + 2}
                       for i, p in enumerate(self.tree.parents)]
        self.prefix = 5
        self.full = self.old.TreeLayout(self.prefix, self.nodes, self.device)

    def test_incremental_gqa_matches_full_prefix_tree(self):
        q = torch.randn(12, 4, 8)
        k, v = torch.randn(12, 2, 8), torch.randn(12, 2, 8)
        expected = self.old.tree_attention(q, k, v, self.full, 8 ** -0.5)[5:]
        actual = self.ops.incremental_attention(
            q[5:], k[5:], v[5:], k[:5], v[:5],
            torch.tensor(self.tree.visible()), 8 ** -0.5)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_padded_cache_stride_and_overlapping_path_commit(self):
        storage = torch.arange(4 * 32).reshape(4, 32)
        cache = storage[:, :16].view(4, 4, 1, 4)
        self.assertFalse(cache.is_contiguous())
        slots = torch.tensor([3, 4, 5, 6, 7, 8, 9])
        path = torch.tensor([0, 2, 5])
        expected = self.ops.read_slots(cache, slots[path]).clone()
        untouched = storage[:, 16:].clone()
        self.ops.compact_slots(cache, slots, path)
        torch.testing.assert_close(self.ops.read_slots(cache, slots[:3]), expected)
        torch.testing.assert_close(storage[:, 16:], untouched)

    def test_gdn_matches_full_prefix_and_committed_next_token(self):
        layer = NS(tp_size=1, num_k_heads=1, num_v_heads=2, head_k_dim=3, head_v_dim=2,
                   conv1d=NS(weight=torch.randn(10, 1, 4), bias=torch.randn(10)),
                   A_log=torch.randn(2), dt_bias=torch.randn(2))
        mixed, b, a = torch.randn(12, 10), torch.randn(12, 2), torch.randn(12, 2)
        prefix_out, hist, states = self.ops.incremental_gdn(
            mixed[:5], b[:5], a[:5], layer, tuple(range(-1, 4)),
            torch.zeros(3, 10), torch.zeros(2, 3, 2), keep_all=False)
        actual, histories, branch_states = self.ops.incremental_gdn(
            mixed[5:], b[5:], a[5:], layer, self.tree.query_parents(), hist[-1], states[-1])
        conv = self.old.tree_conv1d(mixed, layer.conv1d.weight, layer.conv1d.bias, self.full)
        q, k, v = conv.split((3, 3, 4), dim=-1)
        g = -layer.A_log.exp() * torch.nn.functional.softplus(a + layer.dt_bias)
        expected = self.old.tree_delta_rule(q.reshape(12, 1, 3), k.reshape(12, 1, 3),
                                            v.reshape(12, 2, 2), g, b.sigmoid(), self.full)
        torch.testing.assert_close(torch.cat((prefix_out, actual)), expected, atol=2e-6, rtol=2e-6)
        path = torch.tensor(self.tree.path(4))
        selected = torch.cat((mixed[:5], mixed[5:][path]))
        selected_b = torch.cat((b[:5], b[5:][path]))
        selected_a = torch.cat((a[:5], a[5:][path]))
        _, linear_hist, linear_states = self.ops.incremental_gdn(
            selected, selected_b, selected_a, layer, tuple(range(-1, len(selected) - 1)),
            torch.zeros(3, 10), torch.zeros(2, 3, 2), keep_all=False)
        terminal = int(path[-1])
        torch.testing.assert_close(histories[terminal], linear_hist[-1])
        torch.testing.assert_close(branch_states[terminal], linear_states[-1])
        x, nb, na = torch.randn(1, 10), torch.randn(1, 2), torch.randn(1, 2)
        got = self.ops.incremental_gdn(x, nb, na, layer, (-1,),
                                       histories[terminal], branch_states[terminal])[0]
        want = self.ops.incremental_gdn(x, nb, na, layer, (-1,),
                                        linear_hist[-1], linear_states[-1])[0]
        torch.testing.assert_close(got, want)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cpu")
    args, remaining = parser.parse_known_args()
    if args.device.startswith("npu"):
        if torch is None:
            raise SystemExit("NPU validation requires torch and torch_npu")
        import torch_npu  # noqa: F401
    TensorParityTests.device = args.device
    unittest.main(argv=[sys.argv[0], *remaining])
