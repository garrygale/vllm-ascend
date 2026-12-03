# SPDX-License-Identifier: Apache-2.0
"""Top20 proposal/pruning contracts; NumPy adapter executes production sampling.

The adapter checks algorithm and indexing only, not Torch/NPU operators.
"""
import ast
from contextlib import nullcontext
import importlib.util
import math
import os
import heapq
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"


VLLM_SOURCE = Path(os.getenv("VLLM_SOURCE_ROOT", ROOT.parents[1] / "vllm"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout_module = load("top20_layout", "worker/v2/spec_decode/tree_layout.py")
Layout, RequestTrees = layout_module.NativeTreeLayout, layout_module.RequestTrees
prune = load("top20_pruning", "worker/v2/spec_decode/tree_proposals.py").prune_tree
select = load("top20_candidates", "worker/v2/spec_decode/tree_proposals.py").prune_candidates
Config = load("top20_config", "native_tree_config.py").NativeTreeConfig


class Tensor(np.ndarray):
    def transpose(self, a, b): return tensor(np.swapaxes(np.asarray(self), a, b))
    def contiguous(self): return tensor(np.ascontiguousarray(self))
    def new_zeros(self, shape, dtype=None): return tensor(np.zeros(shape, dtype=dtype or self.dtype))
    def new_empty(self, shape): return tensor(np.empty(shape, dtype=self.dtype))
    def zero_(self): self[...] = 0; return self
    def add_(self, x): self[...] += x; return self
    def fill_(self, x): self[...] = x; return self
    def unsqueeze(self, dim): return tensor(np.expand_dims(self, dim))
    def argmax(self, dim): return tensor(np.asarray(self).argmax(axis=dim))
    def clone(self): return self.copy().view(Tensor)
    def detach(self): return self
    def cpu(self): return self
    def float(self): return self.astype(np.float32).view(Tensor)
    def index_select(self, dim, indices): return tensor(np.take(self, indices, axis=dim))
    def expand(self, *sizes):
        shape = tuple(self.shape[i] if s == -1 else s for i, s in enumerate(sizes))
        return tensor(np.broadcast_to(self, shape))
    def copy_(self, other): self[...] = other; return self
    def topk(self, k, dim=-1):
        ids = np.argsort(-self, axis=dim, kind="stable")[..., :k]
        return tensor(np.take_along_axis(self, ids, axis=dim)), tensor(ids)
    def log_softmax(self, dim=-1):
        peak = np.max(self, axis=dim, keepdims=True)
        return tensor(self - peak - np.log(np.exp(self - peak).sum(axis=dim, keepdims=True)))
    @property
    def device(self): return "cpu"


def tensor(x, dtype=None, **kwargs):
    return np.asarray(x, dtype=dtype).view(Tensor)


class Model:
    shared_emb_readout = False

    def embed_tokens(self, ids):
        return tensor(np.stack((np.sin(ids * .17), np.cos(ids * .23)), axis=-1))

    def domino_gru_cell(self, embeds, state):
        return None, tensor(np.tanh(state * .7 + embeds[None]))

    def domino_gru_forward(self, embeds):
        state = tensor(np.zeros((1, len(embeds), 2)))
        for position in range(embeds.shape[1]):
            _, state = self.domino_gru_cell(embeds[:, position], state)
        return None, state

    def compute_draft_logits(self, hidden):
        return tensor(hidden @ np.stack((np.sin(np.arange(32)), np.cos(np.arange(32) * .4))))

    def correction_bias(self, features):
        return tensor(features[:, 2:] @ np.stack((np.cos(np.arange(32) * .3), np.sin(np.arange(32) * .2))))

    def map_draft_to_target(self, ids): return ids


def sampler_class(torch_api=None):
    source = ast.parse((ROOT / "worker/v2/spec_decode/tree_speculator.py").read_text(encoding="utf-8-sig"))
    source.body = [n for n in source.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    class Parent:
        def load_draft_model(self, *args): return self.model
        def propose(self, *args, **kwargs):
            self.parent_propose_calls = getattr(self, "parent_propose_calls", 0) + 1
            self.input_batch = args[0]
            if getattr(self, "simulate_replay", False):
                self._tree_head_hidden[:len(args[3])].copy_(args[3])
            else:
                self._run_model = lambda *unused: args[3]
                self._generate_draft(args[0].num_reqs, len(args[3]), None, None, None)
            return self.draft_tokens
    env = dict(torch=torch_api or NS(tensor=tensor, long=np.int64, float32=np.float32, inference_mode=nullcontext,
                         profiler=NS(record_function=lambda _: nullcontext()),
                         arange=lambda n, **kw: tensor(np.arange(n)),
                         stack=lambda xs, dim=0: tensor(np.stack(xs, axis=dim)),
                         where=lambda condition, a, b: tensor(np.where(condition, a, b)),
                         argsort=lambda x, dim=-1, descending=False, stable=False: tensor(np.argsort(-x if descending else x, axis=dim, kind="stable")),
                         cat=lambda xs, dim=0: tensor(np.concatenate(xs, axis=dim))),
               AscendDominoSpeculator=Parent, CUDAGraphMode=NS(NONE="NONE"), NativeTreeLayout=Layout,
               RequestTrees=RequestTrees, prune_tree=prune, prune_candidates=select,
               build_position_tree=load("position_pruning", "worker/v2/spec_decode/tree_proposals.py").build_position_tree)
    exec(compile(source, "<native Top20 speculator>", "exec"), env)
    return env["AscendDominoTreeSpeculator"]


def make_sampler(budget=16, depth=7, width=20):
    obj = object.__new__(sampler_class())
    obj.tree_depth, obj.candidate_width = depth, width
    obj._tree_head_hidden = tensor(np.zeros((2 * depth, 2)))
    obj._tree_draft_replay_logged = False
    obj.num_speculative_steps = budget - 1
    obj.sample_indices = tensor(np.arange(2 * depth))
    obj._anchor_idx = tensor([0, depth])
    ids = np.zeros(2 * depth, dtype=int)
    ids[[0, depth]] = [3, 19]
    obj.input_buffers = NS(input_ids=tensor(ids))
    obj.correction_warmup_len = 0
    obj.model = Model()
    obj.draft_tokens = tensor(np.zeros((2, budget - 1), dtype=int))
    obj.request_trees = RequestTrees()
    obj.input_batch = NS(num_reqs=2, idx_mapping_np=[4, 1], req_ids=["a", "b"])
    obj._publish_trees, obj._proposal_logged = True, False
    obj.tree_logger = NS(info=lambda *args: None)
    hidden = tensor(np.arange(4 * depth).reshape(2 * depth, 2) * .09)
    return obj, hidden


def oracle(model, hidden, anchor, width, budget, warmup=()):
    # Independent greedy-chain distributions, then eager expansion of every
    # child of each best-first prefix (production uses lazy siblings).
    state = model.domino_gru_forward(model.embed_tokens(tensor([[*warmup, anchor]])))[1]
    rows = []
    for position, h in enumerate(hidden):
        pure = position < int(getattr(model, "pure_draft_prefix_len", 0))
        if model.shared_emb_readout:
            emb = model.head_emb(h[None])
            if not pure: emb = emb + model.correction_emb(state[0])
            logits = model.emb_logits(emb)[0]
        else:
            logits = model.compute_draft_logits(h[None])[0]
            if not pure:
                logits = logits + model.correction_bias(tensor(np.concatenate((h, state[0, 0]))[None]))[0]
        order = np.argsort(-np.asarray(logits), kind="stable")[:width]
        norm = math.log(sum(math.exp(float(x)) for x in logits[order]))
        rows.append([(int(i), float(logits[i]) - norm) for i in order])
        _, state = model.domino_gru_cell(model.embed_tokens(tensor([order[0]])), state)
    heap = []
    def expand(path, score):
        if len(path) < len(rows):
            for rank, (_, edge) in enumerate(rows[len(path)]):
                child = path + (rank,)
                heapq.heappush(heap, (-(score + edge), len(child), child))
    expand((), 0.)
    indices = {(): 0}
    tokens, parents, depths = [], [], []
    for i in range(budget - 1):
        negative, depth, path = heapq.heappop(heap)
        parents.append(indices[path[:-1]] - 1)
        indices[path] = i + 1
        tokens.append(rows[depth - 1][path[-1]][0]); depths.append(depth)
        expand(path, -negative)
    return tokens, Layout(tuple(parents), tuple(depths))


class Top20Tests(unittest.TestCase):
    def test_pure_prefix_matches_single_chain_position_oracle(self):
        class SharedModel(Model):
            shared_emb_readout = True
            def head_emb(self, hidden): return hidden
            def correction_emb(self, state): return state * .5
            def emb_logits(self, emb): return self.compute_draft_logits(emb)

        for model_type in (Model, SharedModel):
            for prefix_len in (0, 1, 3, 7):
                for warmup in ((), (5, 11)):
                    with self.subTest(shared=model_type is SharedModel,
                                      prefix_len=prefix_len, warmup=warmup):
                        obj, hidden = make_sampler(budget=141)
                        # Distinct per-depth logits avoid accidental equal-score
                        # path permutations caused by linearly spaced fixtures.
                        hidden = tensor(np.random.default_rng(27).normal(size=(14, 2)))
                        obj.model = model_type()
                        obj.model.pure_draft_prefix_len = prefix_len
                        obj.correction_warmup_len = len(warmup)
                        obj._warmup_seed_ids = tensor([warmup, warmup], dtype=int)
                        obj._sample_sequential(2, hidden)
                        for row, req_id in enumerate(("a", "b")):
                            expected, layout = oracle(
                                obj.model, hidden.reshape(2, 7, 2)[row],
                                (3, 19)[row], 20, 141, warmup)
                            self.assertEqual(obj.draft_tokens[row].tolist(), expected)
                            self.assertEqual(obj.request_trees.get(req_id, 140), layout)

    def test_pure_prefix_does_not_invoke_correction_head(self):
        obj, hidden = make_sampler()
        obj.model.pure_draft_prefix_len = obj.tree_depth
        def fail(*args): raise AssertionError("Pure prefix used correction")
        obj.model.correction_bias = fail
        obj._sample_sequential(2, hidden)

    def test_load_validates_prefix_against_depth_not_verification_budget(self):
        obj, _ = make_sampler(budget=2)
        obj.draft_model_config = NS(hf_config=NS(dflash_config={}))
        for prefix_len in (0, 1, 7):
            obj.model.pure_draft_prefix_len = prefix_len
            self.assertIs(obj.load_draft_model(None, set()), obj.model)
        for prefix_len in (-1, 8):
            obj.model.pure_draft_prefix_len = prefix_len
            with self.assertRaisesRegex(ValueError, "block_size"):
                obj.load_draft_model(None, set())

    def test_sampling_matches_single_chain_position_oracle(self):
        for budget in (2, 5, 16, 141):
            with self.subTest(budget=budget):
                obj, hidden = make_sampler(budget=budget)
                obj._sample_sequential(2, hidden)
                for row, req_id in enumerate(("a", "b")):
                    expected, layout = oracle(obj.model, hidden.reshape(2, 7, 2)[row],
                                              (3, 19)[row], 20, budget)
                    self.assertEqual(obj.draft_tokens[row].tolist(), expected)
                    self.assertEqual(obj.request_trees.get(req_id, budget - 1), layout)
                if budget == 141:
                    tree = obj.request_trees.get("a", 140)
                    self.assertEqual(len(tree.parents), 140)
                    self.assertGreater(tree.depths.count(2), 20)  # Cartesian combinations, not a beam

    def test_global_frontier_uses_path_scores_and_full_vocab_normalizer(self):
        chosen, scores = select([-.1, -10], [[1, 2], [3, 4]],
                                [[0., -1.], [5., 4.]], [2., 6.], width=2)
        self.assertEqual(chosen, [0, 1])
        self.assertAlmostEqual(scores[0], -2.1)
        with self.assertRaises(ValueError):
            select([0], [[1]], [[float("nan")]], [0], width=1)

    def test_capture_entry_only_updates_persistent_backbone_output(self):
        obj, hidden = make_sampler()
        obj._tree_head_hidden = None
        obj.max_num_tokens = len(hidden) + 3
        obj._sample_sequential = lambda *args: self.fail("Sampling must stay outside capture")
        obj.draft_tokens.fill(-1)
        for count in (len(hidden), len(hidden) // 2, len(hidden)):
            current = hidden[:count] + count
            obj._run_model = lambda *args: current
            previous = obj._tree_head_hidden
            obj._generate_draft(1, count, None, None, None)
            if previous is not None:
                self.assertIs(obj._tree_head_hidden, previous)
            self.assertEqual(obj._tree_head_hidden.shape, (obj.max_num_tokens, hidden.shape[-1]))
            np.testing.assert_array_equal(obj._tree_head_hidden[:count], current)
            self.assertTrue(np.all(obj.draft_tokens == -1))
            with self.assertRaises(ValueError): obj.request_trees.get("a", 15)

    def test_eager_and_replay_sample_current_output_once_and_publish_current_requests(self):
        reference, hidden = make_sampler()
        for replay in (False, True):
            obj, _ = make_sampler()
            obj.simulate_replay = replay
            calls = []
            sample = obj._sample_sequential
            def counted(num_reqs, head_hidden):
                calls.append(num_reqs)
                return sample(num_reqs, head_hidden)
            obj._sample_sequential = counted
            buffer = obj._tree_head_hidden
            for step in range(3):
                current = tensor(np.random.default_rng(step).normal(size=hidden.shape))
                ids = ["a", "b"] if step % 2 == 0 else ["b", "a"]
                slots = [4, 1] if step % 2 == 0 else [1, 4]
                for instance in (reference, obj):
                    instance.input_batch.req_ids = ids
                    instance.input_batch.idx_mapping_np = slots
                reference._sample_sequential(2, current)
                result = obj.propose(obj.input_batch, None, None, current, None,
                                     None, None, None, None, None, None)
                self.assertIs(obj._tree_head_hidden, buffer)
                self.assertEqual(len(calls), step + 1)
                np.testing.assert_array_equal(result, reference.draft_tokens)
                for req_id in ids:
                    self.assertEqual(obj.request_trees.snapshot(req_id, 15),
                                     reference.request_trees.snapshot(req_id, 15))
                self.assertEqual(obj._tree_draft_replay_logged, replay)

    def test_dummy_and_profile_do_not_overwrite_live_request_topology(self):
        obj, hidden = make_sampler()
        obj._sample_sequential(2, hidden)
        before = obj.request_trees.get("a", 15)
        args = [obj.input_batch, None, None, hidden + 4, None, None, None, None, None, None, None]
        for flags in ({"dummy_run": True}, {"is_profile": True}):
            obj.propose(*args, **flags)
            self.assertEqual(obj.request_trees.get("a", 15), before)
            self.assertFalse(obj._publish_trees)

    def test_idle_dummy_nan_skips_selection_preserves_tree_and_resumes(self):
        obj, hidden = make_sampler()
        obj._sample_sequential(2, hidden)
        expected = obj.draft_tokens.copy()
        before = obj.request_trees.snapshot("a", 15)
        compute = obj.model.compute_draft_logits
        obj.model.compute_draft_logits = lambda *_: self.fail("Dummy must not project/prune logits")
        obj.tp_control = NS(run=lambda *_: self.fail("Dummy must not enter tree control broadcast"))
        args = [obj.input_batch, None, None, hidden * float("nan"), None,
                None, None, None, None, None, None]
        result = obj.propose(*args, dummy_run=True)
        self.assertEqual(obj.parent_propose_calls, 1)  # parent forward path is retained
        self.assertTrue(np.all(result == 0))
        self.assertEqual(obj.request_trees.snapshot("a", 15), before)
        self.assertFalse(obj._skip_tree_sampling)
        self.assertFalse(obj._publish_trees)
        obj.model.compute_draft_logits, obj.tp_control = compute, None
        args[3] = hidden
        obj.propose(*args)
        self.assertEqual(obj.parent_propose_calls, 2)
        np.testing.assert_array_equal(obj.draft_tokens, expected)
        self.assertEqual(obj.request_trees.snapshot("a", 15), before)

    def test_real_nan_still_fails_and_resets_proposal_flags(self):
        obj, hidden = make_sampler()
        args = [obj.input_batch, None, None, hidden * float("nan"), None,
                None, None, None, None, None, None]
        with self.assertRaisesRegex(ValueError, "Invalid position candidate"):
            obj.propose(*args)
        self.assertFalse(obj._skip_tree_sampling)
        self.assertFalse(obj._publish_trees)
        args[3] = hidden
        obj.propose(*args)
        self.assertEqual(len(obj.request_trees.get("a", 15).parents), 15)

    def test_profile_still_executes_tree_workspace_without_publishing(self):
        obj, hidden = make_sampler()
        args = [obj.input_batch, None, None, hidden, None,
                None, None, None, None, None, None]
        obj.propose(*args, dummy_run=True, is_profile=True)
        self.assertEqual(obj.parent_propose_calls, 1)
        self.assertTrue(np.any(obj.draft_tokens != 0))
        with self.assertRaises(ValueError): obj.request_trees.get("a", 15)
        self.assertFalse(obj._skip_tree_sampling)
        self.assertFalse(obj._publish_trees)

    def test_request_reorder_truncation_and_slot_reuse(self):
        trees = RequestTrees()
        a, b = Layout((-1, -1, 1), (1, 1, 2)), Layout((-1, 0, 1), (1, 2, 3))
        trees.publish(9, "a", a)
        trees.publish(3, "b", b)
        self.assertEqual([trees.get(req, 2) for req in ("b", "a")],
                         [b.truncate(2), a.truncate(2)])
        trees.publish(9, "c", b)
        with self.assertRaises(ValueError): trees.get("a", 1)
        trees.remove(3)
        with self.assertRaises(ValueError): trees.get("b", 1)
        self.assertEqual(trees.get("missing-prefill", 0), Layout((), ()))
        with self.assertRaises(ValueError): trees.get("c", 4)

    def test_equal_probability_pruning_keeps_ancestors(self):
        tree = {"width": 1, "anchor_token_id": 0, "levels": []}
        for depth in range(1, 5):
            tree["levels"].append(dict(depth=depth, parent_node_ids=[depth - 1],
                node_ids=[depth], candidate_token_ids=[[depth]], candidate_logits=[[0]],
                parent_logsumexp=[0], selected_candidate_indices=[0], selected_path_logprobs=[0]))
        for budget in range(1, 6):
            nodes = prune(tree, budget)["nodes"]
            self.assertEqual([n["token_id"] for n in nodes], list(range(budget)))

    def test_budget_validation_is_independent_of_backbone_depth(self):
        base = NS(additional_config={}, use_v2_model_runner=True,
                  model_config=NS(enforce_eager=True), parallel_config=NS(enable_expert_parallel=False),
                  scheduler_config=NS(async_scheduling=False),
                  cache_config=NS(enable_prefix_caching=False, mamba_cache_mode="none", cache_dtype="auto"))
        for budget in (2, 5, 16, 141, 142):
            base.speculative_config = NS(use_domino=lambda: True, draft_sample_method="greedy",
                tree_budget=budget, num_speculative_tokens=budget - 1,
                draft_model_config=NS(hf_config=NS(block_size=7)))
            if budget <= 141: Config().validate_engine(base)
            else:
                with self.assertRaises(ValueError): Config().validate_engine(base)
        for width in (0, -1, True):
            with self.assertRaises(ValueError): Config(candidate_width=width)



    def test_native_config_resolves_budget_without_changing_checkpoint_depth(self):
        # Execute only the dependency-free configuration checks, without importing vLLM.
        upstream = VLLM_SOURCE / "vllm/config/speculative.py"
        source = ast.parse(upstream.read_text(encoding="utf-8-sig"))
        budget_check = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                            and any(isinstance(x, ast.Name) and x.id == "node_count"
                                    for x in ast.walk(n)) and ast.unparse(n.test) == "self.tree_budget is not None")
        predict_check = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                             and ast.unparse(n.test) == "n_predict is not None")
        domino_check = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                            and ast.unparse(n.test) == "self.method == 'domino'"
                            and any(isinstance(x, ast.Name) and x.id == "domino_block_size"
                                    for x in ast.walk(n)))
        code = compile(ast.Module(body=[budget_check, predict_check, domino_check], type_ignores=[]),
                       "<native speculative count checks>", "exec")
        for budget, supplied, expected in ((None, None, 7), (None, 7, 7),
                                          (2, None, 1), (16, None, 15), (16, 15, 15)):
            config = NS(method="domino", tree_budget=budget, num_speculative_tokens=supplied,
                        draft_model_config=NS(hf_config=NS(block_size=7)))
            exec(code, {"self": config, "n_predict": 7})
            self.assertEqual(config.num_speculative_tokens, expected)
            self.assertEqual(config.draft_model_config.hf_config.block_size, 7)
        for budget, supplied in ((None, 15), (16, 7)):
            config = NS(method="domino", tree_budget=budget, num_speculative_tokens=supplied,
                        draft_model_config=NS(hf_config=NS(block_size=7)))
            with self.assertRaises(ValueError): exec(code, {"self": config, "n_predict": 7})
        method = next(n for n in ast.walk(source) if isinstance(n, ast.FunctionDef)
                      and n.name == "max_num_new_slots_for_drafting")
        method.decorator_list = []
        env = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<draft slots>", "exec"), env)
        for budget in (2, 16, 141):
            config = NS(tree_budget=budget, parallel_drafting=True, num_speculative_tokens=budget - 1,
                        draft_model_config=NS(hf_config=NS(block_size=7)), uses_draft_model=lambda: True)
            self.assertEqual(env[method.name](config), 6)
    def test_v30_lookahead_tracks_draft_depth_not_tree_node_budget(self):
        source = ast.parse((VLLM_SOURCE / "vllm/config/vllm.py").read_text(encoding="utf-8"))
        method = next(n for n in ast.walk(source) if isinstance(n, ast.FunctionDef)
                      and n.name == "num_lookahead_tokens")
        method.decorator_list = []
        env = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<lookahead>", "exec"), env)
        for budget in (2, 16, 32):
            spec = NS(tree_budget=budget, draft_model_config=NS(hf_config=NS(block_size=7)))
            self.assertEqual(env[method.name](NS(speculative_config=spec)), 7)
        self.assertEqual(env[method.name](NS(speculative_config=None)), 0)

    def test_runtime_uses_each_requests_pruned_depths_after_reorder(self):
        obj, hidden = make_sampler()
        obj._sample_sequential(2, hidden)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8-sig"))
        source.body = [n for n in source.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        env = {"torch": NS(tensor=tensor), "SamplerOutput": object}
        exec(compile(source, "<tree runtime>", "exec"), env)
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime.runner = NS(speculator=obj)
        runtime.attention_commits, runtime.gdn_commits = [], []
        batch = NS(num_reqs=2, num_draft_tokens=5, num_draft_tokens_per_req=[3, 2],
                   req_ids=["b", "a"], query_start_loc_np=[0, 4, 7],
                   seq_lens_np=[14, 23], positions=tensor([10, 11, 12, 13, 20, 21, 22]))
        runtime.begin(batch, None, None)
        self.assertEqual(runtime.rows[0][3], obj.request_trees.get("b", 3))
        self.assertEqual(runtime.rows[1][3], obj.request_trees.get("a", 2))
        self.assertEqual(batch.positions.tolist(),
                         [10] + [10 + d for d in runtime.rows[0][3].depths]
                         + [20] + [20 + d for d in runtime.rows[1][3].depths])


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required for device Top20 sampling test")
class DeviceTop20Tests(unittest.TestCase):
    def test_npu_backbone_capture_updates_output_without_host_sampling(self):
        if not self.device.startswith("npu"):
            self.skipTest("Requires --device npu:0 and torch_npu graph support")
        # Small device forward exercises the production capture boundary and
        # shared output lifetime; full-model FIA accuracy is a server check.
        obj = object.__new__(sampler_class(torch))
        device = torch.device(self.device)
        obj.max_num_tokens = 14
        obj._tree_head_hidden = None
        inputs = torch.ones(14, 2, device=device)
        weights = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device=device)
        obj._run_model = lambda count, *args: inputs[:count] @ weights
        obj._sample_sequential = lambda *args: self.fail("CPU sampling entered capture")
        graphs = {}
        with torch.inference_mode():
            for count in (14, 7):
                obj._generate_draft(1, count, None, None, None)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    obj._generate_draft(1, count, None, None, None)
                graphs[count] = graph
            address = obj._tree_head_hidden.data_ptr()
            for step, count in enumerate((7, 14, 7, 14), 1):
                inputs.fill_(step)
                graphs[count].replay()
                torch.npu.synchronize()
                self.assertEqual(obj._tree_head_hidden.data_ptr(), address)
                torch.testing.assert_close(obj._tree_head_hidden[:count], inputs[:count] @ weights)

    device = "cpu"

    def test_real_tensor_sampling_matches_independent_oracle(self):
        device = self.device
        class DeviceModel:
            shared_emb_readout = False
            def embed_tokens(self, ids):
                return torch.stack((torch.sin(ids * .17), torch.cos(ids * .23)), dim=-1)
            def domino_gru_cell(self, embeds, state):
                return None, torch.tanh(state * .7 + embeds[None])
            def domino_gru_forward(self, embeds):
                state = torch.zeros(1, len(embeds), 2, device=device)
                for pos in range(embeds.shape[1]):
                    _, state = self.domino_gru_cell(embeds[:, pos], state)
                return None, state
            def compute_draft_logits(self, h):
                ids = torch.arange(32, device=device, dtype=torch.float32)
                return h @ torch.stack((ids.sin(), (ids * .4).cos()))
            def correction_bias(self, features):
                ids = torch.arange(32, device=device, dtype=torch.float32)
                return features[:, 2:] @ torch.stack(((ids * .3).cos(), (ids * .2).sin()))
            def map_draft_to_target(self, ids): return ids
        for budget, prefix_len in ((2, 0), (16, 0), (141, 0), (16, 1), (141, 3), (141, 7)):
            original, hidden = make_sampler(budget=budget)
            if prefix_len:
                hidden = tensor(np.random.default_rng(27).normal(size=(14, 2)))
            obj = object.__new__(sampler_class(torch))
            obj.__dict__.update(original.__dict__)
            obj.model = DeviceModel()
            obj.model.pure_draft_prefix_len = prefix_len
            reference = Model()
            reference.pure_draft_prefix_len = prefix_len
            obj.sample_indices = torch.as_tensor(np.asarray(obj.sample_indices), device=device)
            obj._anchor_idx = torch.as_tensor(np.asarray(obj._anchor_idx), device=device)
            obj.input_buffers = NS(input_ids=torch.as_tensor(
                np.asarray(original.input_buffers.input_ids), device=device))
            obj.draft_tokens = torch.zeros(2, budget - 1, device=device, dtype=torch.int64)
            obj._sample_sequential(2, torch.as_tensor(np.asarray(hidden), device=device, dtype=torch.float32))
            for row, req_id in enumerate(("a", "b")):
                expected, layout = oracle(reference, hidden.reshape(2, 7, 2)[row],
                                          (3, 19)[row], 20, budget)
                self.assertEqual(obj.draft_tokens[row].cpu().tolist(), expected)
                self.assertEqual(obj.request_trees.get(req_id, budget - 1), layout)

class SingleChainTests(unittest.TestCase):
    def test_optimized_and_reference_match_and_state_never_branches(self):
        class OptimizedModel(Model):
            def domino_optimized_prefix(self, ids):
                return self.domino_gru_forward(self.embed_tokens(ids))[1]
            def domino_z_part(self, hidden): return hidden
            def domino_optimized_bias_and_gh(self, state, z):
                assert state.shape[1] == 2  # two requests, not twenty branches
                return self.correction_bias(tensor(np.concatenate((z, state[0]), axis=-1))), state[0]
            def domino_optimized_cell(self, tokens, state, gh):
                assert tokens.shape == (2,)
                np.testing.assert_array_equal(state[0], gh)
                return self.domino_gru_cell(self.embed_tokens(tokens), state)[1]
        for prefix in (0, 2, 7):
            for budget in (2, 8, 16, 32):
                old, hidden = make_sampler(budget=budget)
                new, _ = make_sampler(budget=budget)
                old.model.pure_draft_prefix_len = prefix
                new.model = OptimizedModel(); new.model.pure_draft_prefix_len = prefix
                old._sample_sequential(2, hidden)
                calls = []; cpu = Tensor.cpu
                try:
                    Tensor.cpu = lambda x: (calls.append(x.shape), x)[1]
                    new._sample_sequential(2, hidden)
                finally: Tensor.cpu = cpu
                self.assertEqual(calls, [(2, 7, 20, 2)])
                np.testing.assert_array_equal(new.draft_tokens, old.draft_tokens)
                for req in ("a", "b"):
                    self.assertEqual(new.request_trees.get(req, budget - 1), old.request_trees.get(req, budget - 1))

    def test_batched_candidates_preserve_sequential_gru_and_tree_metadata(self):
        from test_native_tree_shared_budget import host_budget_api, tensor as budget_tensor

        class OptimizedModel(Model):
            pure_draft_prefix_len = 1

            def domino_optimized_prefix(self, ids):
                return self.domino_gru_forward(self.embed_tokens(ids - 32))[1]

            def domino_z_part(self, hidden):
                return hidden

            def domino_optimized_gh(self, state):
                projection_calls.append("gates")
                return state[0]

            def domino_optimized_bias_and_gh(self, state, z):
                projection_calls.append("correction")
                return self.correction_bias(tensor(np.concatenate((z, state[0]), axis=-1))), state[0]

            def domino_optimized_cell(self, tokens, state, gh):
                np.testing.assert_array_equal(state[0], gh)
                recurrent_inputs.append(tokens.copy().tolist())
                return self.domino_gru_cell(self.embed_tokens(tokens - 32), state)[1]

            def map_draft_to_target(self, ids):
                return ids + 32

        build = host_budget_api()["build_shared_position_trees"]
        for depth in (1, 7):
            packed_results, allocated_trees, calls, gru_inputs = [], [], [], []
            for batched in (False, True):
                obj, hidden = make_sampler(budget=16, depth=depth)
                obj.model = OptimizedModel()
                obj._device_tree = True
                obj.batched_candidate_selection = batched
                obj._tree_status = tensor(np.ones(2, dtype=np.int32))
                obj._tree_metadata = budget_tensor(np.empty((2, 15, 4), dtype=np.int64))
                obj.draft_tokens = budget_tensor(np.empty((2, 15), dtype=np.int32))
                obj._shared_eligible = budget_tensor([True, True])
                obj._shared_counts = budget_tensor(np.empty(2, dtype=np.int32))
                obj.shared_tree_budget, obj.shared_tree_budget_per_request = 16, 8
                selected_shapes, recurrent_inputs = [], []
                projection_calls = []
                select = obj._select_tree_candidates

                def select_with_trace(logits, width, **kwargs):
                    selected_shapes.append(logits.shape)
                    return select(logits, width, **kwargs)

                def build_with_trace(packed, *args):
                    packed_results.append(np.asarray(packed).copy())
                    build(budget_tensor(packed), *args)

                obj._select_tree_candidates = select_with_trace
                obj._build_shared_position_trees = build_with_trace
                obj._sample_sequential(2, hidden)
                expected_calls = ["gates"] + ["correction"] * (depth - 1) if depth > 1 else []
                self.assertEqual(projection_calls, expected_calls)
                allocated_trees.append((obj.draft_tokens.copy(), obj._tree_metadata.copy(),
                                        obj._shared_counts.copy()))
                calls.append(selected_shapes)
                gru_inputs.append(recurrent_inputs)

            self.assertEqual(calls, [[(2, 32)] * depth, [(2 * depth, 32)]])
            self.assertEqual(len(gru_inputs[1]), depth - 1)
            self.assertEqual(*gru_inputs)
            np.testing.assert_allclose(*packed_results, rtol=1e-6, atol=1e-6)
            for standard, batched in zip(*allocated_trees):
                np.testing.assert_array_equal(standard, batched)

    def test_batched_equal_maxima_keep_recurrent_choice_in_tree(self):
        obj, _ = make_sampler(depth=2, width=3)
        # Position 0 includes the recurrent choice in row 0 but omits it in row 1.
        obj._select_tree_candidates = lambda logits, width, **kwargs: (
            tensor([[5, 5, 3], [5, 5, 5], [5, 3, 2], [5, 3, 2]]),
            tensor([[11, 7, 9], [6, 8, 9], [8, 9, 10], [8, 9, 10]]),
        )
        packed = obj._pack_batched_tree_candidates(
            tensor(np.zeros((2, 2, 32))), [tensor([7, 2])], 3
        )
        np.testing.assert_array_equal(packed[:, 0, :, 0], [[7, 11, 9], [2, 8, 9]])
        np.testing.assert_array_equal(packed[:, 0, :, 1], [[5, 5, 3], [5, 5, 5]])
        np.testing.assert_array_equal(packed[:, 1, :, 0], [[8, 9, 10], [8, 9, 10]])

    def test_builder_matches_original_position_tree(self):
        original = Path(__file__).resolve().parents[5] / "scripts/dynamic_top20.py"
        if not original.is_file():
            self.skipTest("External original experiment script not installed")
        spec = importlib.util.spec_from_file_location("original_position_tree", original)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        obj, _ = make_sampler(); build = obj._sample_sequential.__globals__["build_position_tree"]
        rng = np.random.default_rng(16)
        for tied in (False, True):
            values = np.zeros((7, 20)) if tied else np.sort(rng.normal(size=(7, 20)), axis=-1)[:, ::-1]
            norms = np.log(np.exp(values).sum(axis=-1)) + 1
            ids = [list(range(i * 20, (i + 1) * 20)) for i in range(7)]
            levels = [[[t, float(v), float(n)] for t, v in zip(row, vs)] for row, vs, n in zip(ids, values, norms)]
            for budget in (2, 8, 16, 32, 141):
                expected = mod.build_tree_from_logprobs(ids, (values - norms[:, None]).tolist(), budget)
                actual = build(levels, budget)
                self.assertEqual([n['token_id'] for n in actual], expected['token_ids'][1:])
                self.assertEqual([n['parent_id'] for n in actual], expected['parent_indices'][1:])
                self.assertEqual([n['depth'] for n in actual], expected['depths'][1:])

    def test_device_graph_entry_and_replay_do_not_sample_twice(self):
        obj, hidden = make_sampler()
        obj._device_tree = True
        obj._tree_status = tensor([1])
        # Minimal status API for the publication branch, no host topology copy.
        class Status:
            def bool(self): return self
            def all(self): return True
        obj._tree_status = Status()
        obj.max_num_reqs = 1
        obj._tree_metadata = tensor(np.zeros((1,15,4),dtype=np.int64))
        obj._device_layout_type = lambda metadata: NS(metadata=metadata,tokens=metadata[:,0])
        published=[]
        obj.request_trees.publish_device=lambda slot,req,layout: published.append((slot,req,layout))
        env=obj.propose.__globals__
        env['torch']._assert_async=lambda condition,message: None
        calls=[]
        def device_sample(count, states):
            calls.append(count)
            obj.draft_tokens[:count].copy_(tensor(np.full((count,15),len(calls))))
        obj._sample_sequential=device_sample
        obj._run_model=lambda *args:hidden
        obj._generate_draft(1,7,None,None,None)
        self.assertEqual(calls,[1])
        self.assertTrue(obj._tree_eager_forward)
        # Parent's replay stub updates backbone data, representing device replay;
        # propose must publish existing device outputs, never call sampling again.
        obj.simulate_replay=True
        batch=NS(num_reqs=1,idx_mapping_np=[4],req_ids=['fresh'])
        obj.propose(batch,None,None,hidden,None,None,None,None,None,None,None)
        self.assertEqual(calls,[1])
        self.assertEqual([(a,b) for a,b,_ in published],[(4,'fresh')])

    def test_invalid_candidates(self):
        obj, _ = make_sampler(); build = obj._sample_sequential.__globals__["build_position_tree"]
        for value in (float("nan"), float("inf"), 1.):
            with self.assertRaises(ValueError): build([[[7, value, 0.]]], 2)
        with self.assertRaises(ValueError): build([[[7, -1., 0.]]], 3)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cpu")
    args, remaining = parser.parse_known_args()
    if args.device.startswith("npu"):
        if torch is None:
            raise SystemExit("NPU validation requires torch and torch_npu")
        import torch_npu  # noqa: F401
    DeviceTop20Tests.device = args.device
    unittest.main(argv=[sys.argv[0], *remaining])
