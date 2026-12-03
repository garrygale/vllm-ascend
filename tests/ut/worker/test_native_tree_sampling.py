# SPDX-License-Identifier: Apache-2.0
"""Target-sampling tree contracts and optional native NPU sampler parity."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Layout = load("random_tree_layout", "worker/v2/spec_decode/tree_layout.py").NativeTreeLayout
Config = load("random_tree_config", "native_tree_config.py").NativeTreeConfig


class Tensor(np.ndarray):
    @property
    def device(self): return "cpu"
    def cpu(self): return self


def tensor(value, **kwargs):
    return np.asarray(value).view(Tensor)


def adapter(torch_api):
    source = ast.parse((ROOT / "worker/v2/spec_decode/tree_sampling.py").read_text(encoding="utf-8"))
    source.body = [n for n in source.body if isinstance(n, ast.FunctionDef)]
    env = {"torch": torch_api}
    exec(compile(source, "<tree sampling>", "exec"), env)
    return env["sample_tree_predictions"]


def fixture():
    tree = Layout((-1, -1, 0, 1), (1, 1, 2, 2))
    batch = NS(cu_num_logits_np=np.array([0, 5, 6]),
               expanded_idx_mapping=tensor([2] * 5 + [0]), idx_mapping_np=np.array([2, 0]), idx_mapping=tensor([2, 0]),
               positions=tensor([9, 10, 10, 11, 11, 20]),
               logits_indices=tensor(range(6)), input_ids=tensor([9, 0, 1, 1, 2, 8]))
    rows = [(0, 5, 9, tree), (5, 6, 20, Layout((), ()))]
    logits = tensor([[1., .4, -.2], [-1., 1., 0.], [0., -.2, 1.],
                     [0., .2, .1], [.3, -.2, .8], [0., 1., -1.]])
    return batch, rows, logits


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.predict = adapter(NS(tensor=tensor, int32=np.int32))

    def test_native_sampler_receives_logical_positions_and_request_slots(self):
        batch, rows, logits = fixture()
        def sample(values, mapping, device_slots, slots, pos, ids, local_pos, return_logprobs):
            self.assertIs(device_slots, batch.idx_mapping)
            self.assertIs(values, logits)
            self.assertEqual(mapping.tolist(), [2, 2, 2, 2, 2, 0])
            self.assertEqual(slots.tolist(), [2, 0])
            self.assertEqual(pos.tolist(), [9, 10, 10, 11, 11, 20])
            self.assertEqual(local_pos.tolist(), [0, 1, 1, 2, 2, 0])
            self.assertFalse(return_logprobs)
            return tensor([1, 0, 2, 0, 1, 2]), values
        predictions = self.predict(NS(sample=sample), logits, batch, rows)
        self.assertEqual(rows[0][3].walk([0, 1, 1, 2], predictions[:5]), ((1, 3), 1, 3))
        self.assertEqual(predictions[5], 2)

    def test_root_miss_and_leaf_bonus_use_target_draws(self):
        tree = Layout((-1, 0), (1, 2))
        self.assertEqual(tree.walk([1, 2], [3, 2, 0]), ((), 3, -1))
        self.assertEqual(tree.walk([1, 2], [1, 2, 3]), ((0, 1), 3, 1))

    def test_topology_or_logits_count_mismatch_fails(self):
        batch, rows, logits = fixture()
        batch.cu_num_logits_np[1] = 4
        with self.assertRaises(ValueError): self.predict(None, logits, batch, rows)
        batch, rows, logits = fixture()
        with self.assertRaises(ValueError): self.predict(None, logits[:-1], batch, rows)

    def test_random_temperature_allowed_unsupported_history_processors_still_rejected(self):
        for t in (0, .6, 1., 2.):
            Config().validate_request({"type": "token"}, NS(temperature=t, top_p=.95, top_k=20, seed=42))
        for t in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Config().validate_request({"type": "token"}, NS(temperature=t))
        for key, val in (("presence_penalty", 1), ("min_tokens", 2), ("logprobs", 1),
                         ("structured_outputs", {"json": {}})):
            with self.assertRaises(ValueError):
                Config().validate_request({"type": "token"}, NS(temperature=.6, **{key: val}))

    def test_exact_tree_sampling_law_does_not_renormalize_to_draft_candidates(self):
        # Enumerate all target draws. Off-tree root token 2 must retain mass .5.
        tree = Layout((-1, -1), (1, 1))
        p_root, p_a, p_b = [.2, .3, .5], [.1, .6, .3], [.4, .2, .4]
        first, pairs = np.zeros(3), np.zeros((3, 3))
        for root in range(3):
            for a in range(3):
                for b in range(3):
                    mass = p_root[root] * p_a[a] * p_b[b]
                    accepted, bonus, _ = tree.walk([0, 1], [root, a, b])
                    out = [([0, 1][i]) for i in accepted] + [bonus]
                    first[out[0]] += mass
                    if len(out) == 2: pairs[out[0], out[1]] += mass
        np.testing.assert_allclose(first, p_root)
        np.testing.assert_allclose(pairs[0], np.array(p_a) * p_root[0])
        np.testing.assert_allclose(pairs[1], np.array(p_b) * p_root[1])


try:
    import torch
except ImportError:
    torch = None


class NativeDeviceTests(unittest.TestCase):
    device = None

    def setUp(self):
        if self.device is None:
            self.skipTest("Run --device npu on the inference host for native sampler kernels")
        from vllm.v1.worker.gpu.sample.sampler import Sampler
        from vllm.v1.worker.gpu.sample.states import SamplingStates
        self.predict = adapter(torch)
        # Use native parameter processing and Gumbel kernels. Ordinary device
        # buffers isolate sampler tests from platform-specific UVA allocation.
        states = object.__new__(SamplingStates)
        states.vocab_size = 3
        for name, values, dtype in (
            ("temperature", [0., 1., .6], torch.float32),
            ("top_k", [3, 3, 2], torch.int32),
            ("top_p", [1., 1., .95], torch.float32),
            ("min_p", [0., 0., 0.], torch.float32),
            ("seeds", [111, 222, 333], torch.int64)):
            setattr(states, name, NS(np=np.array(values), gpu=torch.tensor(values, dtype=dtype, device=self.device)))
        states.seeds_set = np.ones(3, dtype=bool)
        self.sampler = object.__new__(Sampler)
        self.sampler.sampling_states = states
        self.sampler.logprobs_mode = "processed_logits"
        self.sampler.use_flashinfer = False
        self.sampler.use_fp64_gumbel = False
        self.sampler.logit_bias_state = NS(apply_logit_bias=lambda *a: None)
        self.sampler.penalties_state = NS(apply_penalties=lambda *a: None)
        self.sampler.bad_words_state = NS(apply_bad_words=lambda *a: None)

    def test_native_tree_draws_equal_individual_draws_and_survive_reorder(self):
        batch, rows, logits = fixture()
        for name in ("idx_mapping", "expanded_idx_mapping", "positions", "logits_indices", "input_ids"):
            setattr(batch, name, torch.as_tensor(np.asarray(getattr(batch, name)), device=self.device))
        logits = torch.as_tensor(np.asarray(logits), dtype=torch.float32, device=self.device)
        got = self.predict(self.sampler, logits.clone(), batch, rows)
        expected = []
        for i, slot in enumerate([2] * 5 + [0]):
            sampled, _ = self.sampler.sample(logits[i:i + 1].clone(),
                batch.expanded_idx_mapping[i:i + 1],
                torch.tensor([slot], device=self.device, dtype=torch.int32), np.array([slot]),
                batch.positions[i:i + 1], batch.input_ids[i:i + 1],
                torch.zeros(1, dtype=torch.int32, device=self.device))
            expected.extend(sampled.cpu().tolist())
        self.assertEqual(got, expected)
        self.assertEqual(got, self.predict(self.sampler, logits.clone(), batch, rows))
        order = torch.tensor([5, 0, 1, 2, 3, 4], device=self.device)
        reordered = NS(cu_num_logits_np=np.array([0, 1, 6]), idx_mapping_np=np.array([0, 2]), idx_mapping=batch.idx_mapping.flip(0),
            expanded_idx_mapping=batch.expanded_idx_mapping[order], positions=batch.positions[order],
            input_ids=batch.input_ids[order], logits_indices=torch.arange(6, device=self.device))
        result = self.predict(self.sampler, logits[order].clone(), reordered, [rows[1], rows[0]])
        self.assertEqual(result, [got[5], *got[:5]])
        self.assertEqual(got[5], 1)  # greedy request in a mixed-temperature batch

    def test_native_random_distribution_and_top_k_one(self):
        n = 8192
        logits = torch.tensor([[.2, .6, -.1]], device=self.device).expand(n, -1).clone()
        mapping = torch.full((n,), 1, dtype=torch.int32, device=self.device)
        positions = torch.arange(n, device=self.device)
        zeros = torch.zeros(n, dtype=torch.int32, device=self.device)
        sampled, _ = self.sampler.sample(logits.clone(), mapping, torch.tensor([1], device=self.device, dtype=torch.int32), np.array([1]), positions, zeros, zeros)
        observed = np.bincount(sampled.cpu().numpy(), minlength=3) / n
        expected = torch.softmax(logits[0], dim=0).cpu().numpy()
        np.testing.assert_allclose(observed, expected, atol=.025, rtol=0)
        self.sampler.sampling_states.top_k.np[1] = 1
        self.sampler.sampling_states.top_k.gpu[1] = 1
        sampled, _ = self.sampler.sample(logits, mapping, torch.tensor([1], device=self.device, dtype=torch.int32), np.array([1]), positions, zeros, zeros)
        self.assertTrue(bool((sampled == 1).all()))
        self.sampler.sampling_states.top_k.np[1] = 3
        self.sampler.sampling_states.top_k.gpu[1] = 3
        self.sampler.sampling_states.top_p.np[1] = .01
        self.sampler.sampling_states.top_p.gpu[1] = .01
        raw = torch.tensor([[.2, .6, -.1]], device=self.device).expand(n, -1).clone()
        sampled, _ = self.sampler.sample(raw, mapping, torch.tensor([1], device=self.device, dtype=torch.int32), np.array([1]), positions, zeros, zeros)
        self.assertTrue(bool((sampled == 1).all()))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default=None)
    args, remaining = parser.parse_known_args()
    if args.device:
        if torch is None: raise SystemExit("Device tests require PyTorch and the inference vLLM environment")
        if args.device.startswith("npu"):
            import torch_npu  # noqa: F401
        NativeDeviceTests.device = args.device
    unittest.main(argv=[sys.argv[0], *remaining])
