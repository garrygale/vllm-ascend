# SPDX-License-Identifier: Apache-2.0
"""Shared budget optimality, variable-length scheduler handoff and NPU replay."""

import argparse
import ast
from contextlib import nullcontext
import importlib.util
import itertools
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import test_native_tree_device as device_tests
from test_native_tree_catlass import config as catlass_config

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
SPEC = ROOT / "worker/v2/spec_decode"


class Tensor(np.ndarray):
    def sum(self, dim=None, dtype=None):
        return tensor(np.asarray(self).sum(axis=dim, dtype=dtype))

    def clamp(self, min=None, max=None):
        return tensor(np.clip(np.asarray(self), min, max))

    @property
    def device(self):
        return "cpu"

    def expand(self, rows, cols):
        return tensor(np.broadcast_to(self, (self.shape[0] if rows == -1 else rows,
                                            self.shape[1] if cols == -1 else cols)))

    def copy_(self, data):
        self[...] = data
        return self

    def long(self):
        return self.to(np.int64)

    def all(self, dim=None):
        return tensor(np.asarray(self).all(axis=dim))

    def scatter_(self, dim, ids, data):
        np.put_along_axis(self, np.asarray(ids), np.asarray(data), axis=dim)
        return self

    def topk(self, k, sorted=True):
        return NS(values=tensor(np.sort(np.asarray(self))[::-1][:k]))

    def gather(self, dim, ids):
        return tensor(np.take_along_axis(self, ids, axis=dim) if self.ndim > 1 else np.take(self, ids, axis=dim))

    def to(self, dtype):
        return tensor(np.asarray(self).astype(dtype))

    def cumsum(self, dim, dtype):
        return tensor(np.asarray(self).cumsum(axis=dim, dtype=dtype))


def tensor(data):
    return np.asarray(data).view(Tensor)


def execute_source(path, env, names):
    source = ast.parse(path.read_text(encoding="utf-8"))
    source.body = [node for node in source.body if getattr(node, "name", "") in names]
    exec(compile(source, str(path), "exec"), env)


def host_budget_api():
    env = {
        "torch": NS(
            int32=np.int32, int64=np.int64, float32=np.float32, isfinite=np.isfinite,
            where=lambda condition, yes, no: tensor(np.where(condition, yes, no)),
            zeros=lambda shape, dtype, **kw: tensor(np.zeros(shape, dtype=dtype)),
            zeros_like=lambda x: tensor(np.zeros_like(x)),
            ones_like=lambda x: tensor(np.ones_like(x)),
            full_like=lambda x, value: tensor(np.full_like(x, value)),
            arange=lambda *args, **kw: tensor(np.arange(*args)),
            argsort=lambda x, dim, descending, stable: tensor(
                np.argsort(-x if descending else x, axis=dim, kind="stable")
            ),
            sort=lambda x, dim: NS(values=tensor(np.sort(x, axis=dim))),
            cat=lambda xs, dim: tensor(np.concatenate(xs, axis=dim)),
            stack=lambda xs, dim: tensor(np.stack(xs, axis=dim)),
        ),
        "DraftTokenIds": lambda req_ids, ids: NS(req_ids=req_ids, draft_token_ids=ids),
    }
    execute_source(SPEC / "tree_budget.py", env,
                   {"allocate_shared_tree_budget", "build_shared_position_trees", "SharedTreeDraftTransfer"})
    return env


class HostTests(unittest.TestCase):
    def test_optimal_prefix_lengths_against_exhaustive_search(self):
        allocate = host_budget_api()["allocate_shared_tree_budget"]
        rng = np.random.default_rng(26)
        for _ in range(24):
            scores = np.sort(-rng.integers(1, 40, size=(4, 4)) / 10, axis=1)[:, ::-1]
            eligible = rng.random(4) > .3
            limits = [4 if ok else 0 for ok in eligible]
            for budget in (4, 5, 8, 14, 20):
                counts = allocate(tensor(scores), tensor(eligible), budget).tolist()
                drafts = min(sum(limits), budget - sum(eligible))
                self.assertEqual(sum(counts), drafts)
                self.assertTrue(all(0 <= count <= cap for count, cap in zip(counts, limits)))

                def objective(counts):
                    return sum(np.exp(row[:n]).sum() for row, n in zip(scores, counts))

                optimum = max(objective(split) for split in
                              itertools.product(*(range(cap + 1) for cap in limits))
                              if sum(split) == drafts)
                self.assertAlmostEqual(objective(counts), optimum)

    def test_bs4_shares_32_nodes_and_handles_cutoff_ties(self):
        allocate = host_budget_api()["allocate_shared_tree_budget"]
        scores = tensor(-np.vstack([np.arange(31) * .01 + start for start in (0, 1, 2, 3)]))
        self.assertEqual(allocate(scores, tensor([True] * 4), 32).tolist(), [28, 0, 0, 0])
        ties = tensor(np.zeros((4, 31)))
        self.assertEqual(allocate(ties, tensor([False, True, True, False]), 32).tolist(),
                         [0, 30, 0, 0])
        self.assertEqual(allocate(ties, tensor([False] * 4), 32).tolist(), [0, 0, 0, 0])

    def test_scaled_budget_ignores_padding_and_shares_across_eligible_rows(self):
        allocate = host_budget_api()["allocate_shared_tree_budget"]
        scores = tensor(-np.vstack([np.arange(31) * .01 + start for start in range(4)]))
        for eligible in ([False] * 4, [False, True, False, False], [True, False, True, False],
                         [False, True, True, True], [True] * 4):
            with self.subTest(eligible=eligible):
                counts = allocate(scores, tensor(eligible), 32, budget_per_request=8).tolist()
                expected = [0] * 4
                if any(eligible):
                    expected[eligible.index(True)] = 7 * sum(eligible)
                self.assertEqual(counts, expected)

    def test_bounded_frontiers_match_lazy_queue_ancestry_and_ties(self):
        env = host_budget_api()
        reference = load_file("shared_tree_lazy_queue", SPEC / "tree_proposals.py").build_position_tree
        rng = np.random.default_rng(27)
        for batch, depth, width, capacity in ((1, 7, 20, 31), (4, 7, 20, 31), (4, 15, 20, 31), (4, 3, 2, 6)):
            for all_tied in (False, True):
                values = -np.sort(rng.integers(1, 40, size=(batch, depth, width)), axis=-1) / 8
                if all_tied:
                    values.fill(0)
                ids = np.arange(batch * depth * width).reshape(batch, depth, width)
                packed = tensor(np.stack((ids, values, np.zeros_like(values)), axis=-1).astype(np.float32))
                expected = [reference(row.tolist(), capacity + 1) for row in packed]
                scores = tensor([[node["score"] for node in tree] for tree in expected])
                device_meta = tensor(np.empty((batch, capacity, 4), dtype=np.int64))
                ids_out = tensor(np.empty((batch, capacity), dtype=np.int32))
                status = tensor(np.empty(batch, dtype=np.int32))
                counts = tensor(np.empty(batch, dtype=np.int32))
                eligible = tensor([row != 1 for row in range(batch)])
                limit = min(32, capacity * batch + batch)
                env["build_shared_position_trees"](packed, device_meta, ids_out, status, counts, eligible, limit)
                self.assertEqual(counts.tolist(),
                                 env["allocate_shared_tree_budget"](scores, eligible, limit).tolist())
                np.testing.assert_array_equal(status, 1)
                for row, count in enumerate(counts):
                    bits = [1]
                    for node in expected[row][:count]:
                        bits.append(bits[node["parent_id"]] | (1 << len(bits)))
                    nodes = [[node["token_id"], node["parent_id"] - 1, node["depth"], mask]
                             for node, mask in zip(expected[row][:count], bits[1:])]
                    np.testing.assert_array_equal(device_meta[row, :count], np.asarray(nodes).reshape(-1, 4))
                    np.testing.assert_array_equal(ids_out[row, count:], -1)

    def test_packed_ragged_walk_and_kv_compaction(self):
        ops = device_tests.kernels()
        tl = device_tests.TL
        ptr = device_tests.Ptr
        offsets = np.array([0, 1, 4, 6], dtype=np.int32)
        nodes = np.array([[10, -1, 1, 3], [11, -1, 1, 5], [20, -1, 1, 3]], dtype=np.int64)
        ids = np.array([8, 9, 10, 11, 19, 20])
        predictions = np.array([99, 11, 98, 77, 20, 88])
        output = np.empty((3, 32), dtype=np.int32)
        path = np.empty(6, dtype=np.int64)
        sampled = np.empty(3, dtype=np.int32)
        rejected = np.empty_like(sampled)
        status = np.empty_like(sampled)
        masks = np.full((3, 32, 32), -1, dtype=np.int32)
        slots = np.array([1, 9, 10, 11, 21, 22], dtype=np.int64)
        key = np.arange(24 * 1024).reshape(24, 1024)
        value = key.copy() + 50
        expected_k, expected_v = key.copy(), value.copy()
        expected_k[10] = key[11]
        expected_v[10] = value[11]
        original_pid = tl.program_id
        try:
            for row in range(3):
                tl.pid = row
                ops["_tree_mask"](ptr(nodes), ptr(masks), 31, 32, 32, True, ptr(offsets))
                args = (nodes, ids, predictions, output, path, sampled, rejected, status)
                ops["_walk_tree"](*(ptr(arg) for arg in args), 31, 32, 32, True, ptr(offsets))
            for row in range(3):
                for channel in range(8):
                    tl.program_id = staticmethod(lambda axis: channel if axis == 0 else row)
                    ops["_compact_kv"](*(ptr(arg) for arg in (key, value, slots, path, sampled)),
                                       32, 1024, 32, 128, True, ptr(offsets))
        finally:
            tl.pid = 0
            tl.program_id = staticmethod(original_pid)
        np.testing.assert_array_equal(output[:, :2], [[99, -1], [11, 77], [20, 88]])
        np.testing.assert_array_equal(output[:, 2:], -1)
        for row, count in enumerate(np.diff(offsets)):
            np.testing.assert_array_equal(masks[row, count:, :], -1)
            np.testing.assert_array_equal(masks[row, :, count:], -1)
        np.testing.assert_array_equal(sampled, [1, 2, 2])
        np.testing.assert_array_equal(rejected, [0, 1, 0])
        np.testing.assert_array_equal(path, [0, 1, 3, 3, 4, 5])
        np.testing.assert_array_equal(masks[0, :1, :1], [[0]])
        np.testing.assert_array_equal(masks[1, :3, :3], [[0, 1, 1], [0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(masks[2, :2, :2], [[0, 1], [0, 0]])
        np.testing.assert_array_equal(key, expected_k)
        np.testing.assert_array_equal(value, expected_v)

    def test_runner_returns_scheduled_lengths_by_request_id(self):
        transfer_class = host_budget_api()["SharedTreeDraftTransfer"]
        waits = []
        req_ids = ["second", "first", "zero", "fourth"]
        raw = tensor([1, 1, 1, 4, 8, 0, 16])
        transfer = transfer_class(req_ids, raw, 31, NS(synchronize=lambda: waits.append(True)))
        req_ids.reverse()

        path = ROOT / "worker/v2/model_runner.py"
        source = ast.parse(path.read_text(encoding="utf-8"))
        runner = next(node for node in source.body
                      if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
        runner.body = [node for node in runner.body
                       if getattr(node, "name", "") == "take_draft_token_ids"]
        runner.decorator_list = []
        runner.bases = [ast.Name(id="Parent", ctx=ast.Load())]

        class Parent:
            def take_draft_token_ids(self):
                return "fixed-budget"

        env = {"Parent": Parent}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[runner], type_ignores=[])),
                     str(path), "exec"), env)
        obj = env["NPUModelRunner"]()
        obj.native_tree = NS(shared_draft_transfer=transfer, logger=NS(debug=lambda *_: None))
        obj.speculator = NS(shared_tree_budget=32)
        proposals = obj.take_draft_token_ids()
        self.assertEqual(proposals.req_ids, ["second", "first", "zero", "fourth"])
        self.assertEqual(proposals.draft_token_ids, [[-1]*4, [-1]*8, [], [-1]*16])
        self.assertEqual(waits, [True])
        self.assertIsNone(obj.take_draft_token_ids())
        obj.native_tree.shared_draft_transfer = transfer
        for fixed_options in ({}, {"shared_tree_budget": None}):
            with self.subTest(options=fixed_options):
                obj.speculator = NS(**fixed_options)
                self.assertEqual(obj.take_draft_token_ids(), "fixed-budget")
                self.assertIs(obj.native_tree.shared_draft_transfer, transfer)
                self.assertEqual(waits, [True])

    def test_one_anchor_decode_row_stays_on_anybs_but_prefill_does_not(self):
        env = {"torch": NS()}
        execute_source(SPEC / "tree_runtime.py", env, {"NativeTreeRuntime"})
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime.verification_pending = False
        runtime.attention_commits = []
        runtime.gdn_commits = []
        runtime.target_attentions = []
        runtime.graph_mode = False
        runtime.catlass_batch = None
        runtime.runner = NS(num_speculative_steps=31, speculator=NS(shared_tree_budget=32))
        empty = NS(parents=(), depths=())

        class Positions:
            dtype = "int64"
            device = "npu"
            def clone(self):
                return self
            def __getitem__(self, key):
                return self
            def __add__(self, value):
                return self
            def copy_(self, value):
                return self

        env["torch"].zeros = lambda size, **kwargs: tensor(np.zeros(size))
        env["torch"].cat = lambda parts: tensor(np.concatenate(parts))
        full = NS(parents=(-1,), depths=tensor([1]), device_tree=True)
        runtime.runner.speculator.request_trees = NS(
            snapshot=lambda req, count: (full if count else empty, None)
        )
        prepared = []
        def backend(row):
            def prepare(tree, base, table, row_offsets=None):
                prepared.append((row, base, len(tree.parents),
                                 None if row_offsets is None else row_offsets.tolist()))
            return NS(prepare=prepare, prepare_addresses=lambda *args: None)
        runtime.catlass = backend(0)
        runtime.catlass_pool = {1: backend(1), 2: backend(2)}
        runtime._prepare_batch_write_slots = lambda: None
        batch = NS(num_draft_tokens=1, num_draft_tokens_per_req=[0, 0, 1],
                   num_reqs=3, req_ids=["prefill", "anchor", "tree"], positions=Positions(),
                   query_start_loc_np=[0, 2, 3, 5], query_start_loc=tensor([0, 2, 3, 5]),
                   seq_lens_np=[3, 21, 19], prefill_len_np=[6, 12, 8])
        class Slots:
            def __getitem__(self, key):
                return self
            def long(self):
                return self
        runtime.begin(batch, (np.zeros((3, 2)),), Slots())
        self.assertEqual(prepared, [(1, 20, 0, None), (2, 17, 1, [0, 2])])
        self.assertEqual(set(runtime.catlass_rows), {1, 2})
        self.assertEqual(runtime.shared_row_offsets[2].tolist(), [0, 2])

    def test_shared_eager_target_tail_uses_packed_commit_without_capture(self):
        class TestTensor(device_tests.T):
            def __bool__(self):
                return bool(np.asarray(self).all())

        as_tensor = lambda data: np.asarray(data).view(TestTensor)
        torch = NS(zeros=lambda size, **kw: as_tensor(np.zeros(size)),
                   cat=lambda parts: as_tensor(np.concatenate(parts)), int32=np.int32,
                   isfinite=lambda x: as_tensor(np.isfinite(x)),
                   profiler=NS(record_function=lambda _: nullcontext()),
                   index_select=lambda x, dim, idx: as_tensor(np.take(x, idx, axis=dim)))
        env = dict(torch=torch, SamplerOutput=lambda **kw: NS(**kw))
        execute_source(SPEC / "tree_runtime.py", env, {"NativeTreeRuntime"})
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime.graph_mode = True
        runtime.aux_hidden_states = None
        runtime.linear_positions = as_tensor([8, 9, 10])
        runtime.verification_pending = True
        runtime.gdn_commits = []
        runtime.shared_row_offsets = {0: as_tensor([0, 3])}
        layer = object()
        physical_slots = as_tensor([1, 2, 3])
        backend = NS(address_buffers={2: (None, physical_slots)})
        runtime.catlass_rows = {0: backend}
        runtime.attention_commits = [(0, layer, None)]
        tree = NS(depths=as_tensor([1, 1]), metadata=object())
        runtime.rows = [(0, 3, 8, tree)]
        predictions = as_tensor([12, 99, 80])
        runtime.runner = NS(num_speculative_steps=31, speculator=NS(),
                            sampler=NS(sample=lambda *a, **kw: (predictions, None)))
        batch = NS(input_ids=as_tensor([10, 11, 12]), positions=as_tensor([8, 9, 9]),
                   logits_indices=as_tensor([0, 1, 2]), expanded_idx_mapping=None,
                   idx_mapping=None, idx_mapping_np=None)
        hidden = as_tensor([[10], [11], [12]])
        output = as_tensor([[12, 80] + [-1] * 30])
        chosen = as_tensor([0, 2, 2])
        sampled, rejected, status = (as_tensor([n]) for n in (2, 1, 1))
        walk_args, compact_args = [], []

        def walk(*args):
            walk_args.append(args)
            return output, chosen, sampled, rejected, status

        ops = NS(walk_tree=None, compact_device_caches=None, walk_ragged_trees=walk,
                 compact_ragged_caches=lambda *args: compact_args.append(args))
        name = "vllm_ascend.worker.v2.spec_decode.tree_device"
        with patch.dict(sys.modules, {name: ops}):
            result, _, _ = runtime._sample_device_tree(hidden, as_tensor(np.zeros((3, 64))), batch)
        self.assertIs(result.sampled_token_ids, output)
        self.assertFalse(hasattr(runtime, "commit_graph"))
        self.assertEqual(walk_args[0][-1], 32)
        self.assertIs(walk_args[0][1], runtime.shared_row_offsets[0])
        self.assertEqual(compact_args[0][:2], ([layer], backend))
        self.assertIs(compact_args[0][2][2], physical_slots)
        self.assertEqual(compact_args[0][-1], 32)
        np.testing.assert_array_equal(hidden[:2, 0], [10, 12])
        np.testing.assert_array_equal(batch.input_ids[:2], [10, 12])

    def test_catlass_capacity_does_not_become_fia_decode_threshold(self):
        path = ROOT / "attention/attention_v1.py"
        source = ast.parse(path.read_text(encoding="utf-8"))
        builder = next(node for node in source.body
                       if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionMetadataBuilder")
        builder.body = [node for node in builder.body if getattr(node, "name", "") == "__init__"]
        builder.bases = [ast.Name(id="BuilderBase", ctx=ast.Load())]
        constant = next(node for node in source.body
                        if isinstance(node, ast.Assign)
                        and any(getattr(target, "id", "") == "_FIA_TND_MAX_DECODE_QUERIES"
                                for target in node.targets))
        helper = next(node for node in source.body if getattr(node, "name", "") == "_fia_decode_threshold")

        class BuilderBase:
            def __init__(self, *args):
                pass

        env = {
            "BuilderBase": BuilderBase,
            "VllmConfig": object,
            "AttentionSpec": object,
            "torch": NS(device=object),
            "cdiv": lambda size, block: (size + block - 1) // block,
            "AscendAttentionBackend": NS(get_supported_kernel_block_sizes=lambda: [128]),
            "AttentionMaskBuilder": lambda dev: None,
        }
        module = ast.Module(body=[constant, helper, builder], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
        create = env["AscendAttentionMetadataBuilder"]
        config = catlass_config()
        config.model_config.max_model_len = 1024
        config.parallel_config.prefill_context_parallel_size = 1
        config.compilation_config = None
        config.scheduler_config.enable_chunked_prefill = True
        config.use_v2_model_runner = True
        config.additional_config = {
            "native_tree_config": {"attention_backend": "catlass_a2", "shared_tree_budget": 32}
        }
        spec = NS(num_speculative_tokens=31, tree_budget=32, use_domino=lambda: True)
        config.speculative_config = spec

        metadata = create(None, [], config, None)
        self.assertEqual(metadata.decode_threshold, 16)
        self.assertEqual(metadata.reorder_batch_threshold, 16)
        self.assertEqual(spec.num_speculative_tokens, 31)
        self.assertEqual(spec.tree_budget, 32)

        for changes in (
            {"additional_config": {}},
            {"additional_config": {"native_tree_config": {"attention_backend": "reference"}}},
            {"use_v2_model_runner": False},
            {"speculative_config": NS(num_speculative_tokens=31, tree_budget=32, use_domino=lambda: False)},
            {"speculative_config": NS(num_speculative_tokens=32, tree_budget=33, use_domino=lambda: True)},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(AssertionError, "limit of 16"):
                create(None, [], NS(**(vars(config) | changes)), None)
        config.additional_config = {"native_tree_config": {"attention_backend": "catlass_a2"}}
        config.speculative_config = NS(num_speculative_tokens=63, tree_budget=64, use_domino=lambda: True)
        config.scheduler_config.max_num_seqs = 1
        self.assertEqual(create(None, [], config, None).decode_threshold, 16)
        config.scheduler_config.max_num_seqs = 2
        with self.assertRaisesRegex(AssertionError, "limit of 16"):
            create(None, [], config, None)

        config.additional_config = {}
        for width in (1, 8, 16):
            config.speculative_config = None if width == 1 else NS(num_speculative_tokens=width - 1)
            self.assertEqual(create(None, [], config, None).decode_threshold, width)

    def test_shared_budget_is_opt_in(self):
        module = load_file("tree_budget_opt_in", ROOT / "native_tree_config.py")
        config = catlass_config()
        config.scheduler_config.max_num_seqs = 4
        config.speculative_config.tree_budget = 8
        kwargs = dict(attention_backend="catlass_a2", catlass_library="catlass.so")
        for options in ({}, {"shared_tree_budget": None}):
            with self.subTest(options=options):
                settings = module.NativeTreeConfig(**kwargs, **options)
                self.assertIsNone(settings.shared_tree_budget)
                settings.validate_catlass(config)
        self.assertEqual(config.speculative_config.tree_budget, 8)
        for invalid in (0, False, "32"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                module.NativeTreeConfig(shared_tree_budget=invalid, **kwargs)
        self.assertFalse(module.NativeTreeConfig(**kwargs).fused_shared_tree_builder)
        module.NativeTreeConfig(shared_tree_budget=16, fused_shared_tree_builder=True, **kwargs)
        with self.assertRaisesRegex(ValueError, "requires shared_tree_budget"):
            module.NativeTreeConfig(fused_shared_tree_builder=True, **kwargs)
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            module.NativeTreeConfig(shared_tree_budget=16, fused_shared_tree_builder=1, **kwargs)

    def test_config_checks_batch_and_per_request_caps(self):
        config = catlass_config()
        config.scheduler_config.max_num_seqs = 4
        config.speculative_config.tree_budget = 32
        module = load_file("tree_budget_config", ROOT / "native_tree_config.py")
        kwargs = dict(attention_backend="catlass_a2", catlass_library="catlass.so")
        module.NativeTreeConfig(shared_tree_budget=32, **kwargs).validate_catlass(config)
        for invalid in (3, 129):
            with self.assertRaises(ValueError):
                module.NativeTreeConfig(shared_tree_budget=invalid, **kwargs).validate_catlass(config)
        scaled = module.NativeTreeConfig(shared_tree_budget=32, shared_tree_budget_per_request=8, **kwargs)
        scaled.validate_catlass(config)
        extras = dict(shared_tree_budget=32, shared_tree_budget_per_request=8, **kwargs)
        module.NativeTreeConfig(shared_tree_extra_graph_shapes=[[3, 23]], **extras).validate_catlass(config)
        for shapes in ([[5, 23]], [[3, 33]]):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                module.NativeTreeConfig(shared_tree_extra_graph_shapes=shapes, **extras).validate_catlass(config)
        for shapes in ([3, 23], [[3, 3]], [[True, 23]]):
            with self.assertRaisesRegex(ValueError, "integer pairs"):
                module.NativeTreeConfig(shared_tree_extra_graph_shapes=shapes, **extras)
        with self.assertRaisesRegex(ValueError, "must cover max_num_seqs"):
            module.NativeTreeConfig(
                shared_tree_budget=31, shared_tree_budget_per_request=8, **kwargs
            ).validate_catlass(config)
        with self.assertRaisesRegex(ValueError, "requires shared_tree_budget"):
            module.NativeTreeConfig(shared_tree_budget_per_request=8, **kwargs)
        for invalid in (0, 1, True, "8"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "integer >= 2"):
                module.NativeTreeConfig(shared_tree_budget=32, shared_tree_budget_per_request=invalid, **kwargs)
        config.speculative_config.enable_adaptive_verification = True
        with self.assertRaises(ValueError):
            module.NativeTreeConfig(shared_tree_budget=32, **kwargs).validate_catlass(config)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class NPUTests(unittest.TestCase):
    device = "cpu"

    def test_fused_shared_builder_matches_reference_on_graph_replay(self):
        if not self.device.startswith("npu"):
            self.skipTest("Pass --device npu:0 on the Ascend host")
        import torch
        import torch_npu  # noqa: F401

        from vllm_ascend.worker.v2.spec_decode.tree_budget import build_shared_position_trees

        device = torch.device(self.device)
        torch.npu.set_device(device)
        batch, depth, width, capacity = 4, 7, 20, 31
        with torch.inference_mode():
            packed = torch.empty((batch, depth, width, 3), device=device)
            ids = torch.arange(depth * width, dtype=torch.float32, device=device).view(1, depth, width)
            packed[..., 0].copy_(ids.expand(batch, -1, -1))
            eligible = torch.zeros(batch, dtype=torch.bool, device=device)
            expected = (
                torch.empty((batch, capacity, 4), dtype=torch.int64, device=device),
                torch.empty((batch, capacity), dtype=torch.int32, device=device),
                torch.empty(batch, dtype=torch.int32, device=device),
                torch.empty(batch, dtype=torch.int32, device=device),
            )
            actual = tuple(torch.empty_like(output) for output in expected)

            def set_logits(tied):
                if tied:
                    packed[..., 1].zero_()
                    packed[..., 2].zero_()
                else:
                    logits = torch.randn((batch, depth, width), device=device).sort(dim=-1, descending=True).values
                    packed[..., 1].copy_(logits)
                    packed[..., 2].copy_(logits.logsumexp(-1, keepdim=True).expand_as(logits))

            def fused():
                build_shared_position_trees(packed, *actual, eligible, 32, 8, use_fused_ops=True)

            set_logits(False)
            fused()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                fused()
            for mask, tied in (([True] * 4, False), ([True] * 4, True),
                               ([False, True, True, False], False), ([False] * 4, True)):
                with self.subTest(mask=mask, tied=tied):
                    eligible.copy_(torch.tensor(mask, device=device))
                    set_logits(tied)
                    if not tied and not mask[0]:
                        packed[1, 0, 0, 1] = float("nan")
                    graph.replay()
                    build_shared_position_trees(packed, *expected, eligible, 32, 8)
                    for output, reference in zip(actual, expected):
                        torch.testing.assert_close(output.cpu(), reference.cpu(), rtol=0, atol=0)

    def test_draft_score_capture_and_live_allocation(self):
        if not self.device.startswith("npu"):
            self.skipTest("Pass --device npu:0 on the Ascend host")
        import torch
        import torch_npu  # noqa: F401

        device = torch.device(self.device)
        torch.npu.set_device(device)
        tree = load_file("shared_budget_test_device", SPEC / "tree_device.py")
        env = {"torch": torch}
        execute_source(SPEC / "tree_budget.py", env,
                       {"allocate_shared_tree_budget", "build_shared_position_trees"})
        build_shared = env["build_shared_position_trees"]
        expected = host_budget_api()["allocate_shared_tree_budget"]
        with torch.inference_mode():
            batch, depth, width, capacity = 4, 15, 20, 31
            packed = torch.empty((batch, depth, width, 3), device=device)
            metadata = torch.empty((batch, capacity, 4), dtype=torch.int64, device=device)
            tokens = torch.empty((batch, capacity), dtype=torch.int32, device=device)
            status = torch.empty(batch, dtype=torch.int32, device=device)
            counts = torch.zeros(batch, dtype=torch.int32, device=device)
            eligible = torch.zeros(batch, dtype=torch.bool, device=device)
            expected_meta = torch.empty_like(metadata)
            expected_tokens = torch.empty_like(tokens)
            expected_status = torch.empty_like(status)
            ids = torch.arange(depth * width, device=device).view(1, depth, width)
            packed[:, :, :, 0].copy_(ids.expand(batch, -1, -1))

            def refresh():
                logits = torch.randn((batch, depth, width), device=device).sort(dim=-1, descending=True).values
                packed[:, :, :, 1].copy_(logits)
                packed[:, :, :, 2].copy_(logits.logsumexp(-1, keepdim=True).expand(-1, -1, width))

            def build():
                build_shared(packed, metadata, tokens, status, counts, eligible, 32, budget_per_request=8)

            refresh()
            build()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                build()
            for mask in ([True] * 4, [False, True, True, False], [False] * 4):
                refresh()
                eligible.copy_(torch.tensor(mask, device=device))
                graph.replay()
                tree.build_position_tree_batch(packed, expected_meta, expected_tokens, expected_status)
                self.assertEqual(expected_status.cpu().tolist(), [1] * batch)
                host_meta = expected_meta.cpu().numpy()
                host_packed = packed.cpu().numpy()
                host_scores = np.empty((batch, capacity), dtype=np.float32)
                for row, nodes in enumerate(host_meta):
                    for slot, (token, parent, level, _) in enumerate(nodes):
                        _, logit, normalizer = host_packed[row, level - 1, token % width]
                        parent_score = host_scores[row, parent] if parent >= 0 else np.float32(0)
                        host_scores[row, slot] = parent_score + (logit - normalizer)
                self.assertEqual(counts.cpu().tolist(),
                                 expected(tensor(host_scores), tensor(mask), 32, budget_per_request=8).tolist())
                self.assertEqual(status.cpu().tolist(), [1] * 4)
                for row, count in enumerate(counts.cpu().tolist()):
                    torch.testing.assert_close(metadata[row, :count], expected_meta[row, :count])
                    torch.testing.assert_close(tokens[row, :count], expected_tokens[row, :count])
                    self.assertTrue((tokens[row, count:] == -1).all().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cpu")
    args, remaining = parser.parse_known_args()
    NPUTests.device = args.device
    unittest.main(argv=[sys.argv[0], *remaining])
