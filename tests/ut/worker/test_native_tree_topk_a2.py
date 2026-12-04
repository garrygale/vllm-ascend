# SPDX-License-Identifier: Apache-2.0
"""Candidate dispatch contracts and optional real 910B3 graph/accuracy tests."""

import argparse
import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
WORKER = ROOT / "worker/v2/spec_decode"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_class(path, class_name, env):
    source = ast.parse(path.read_text(encoding="utf-8"))
    source.body = [
        node for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    exec(compile(source, str(path), "exec"), env)
    return env[class_name]


class HostTests(unittest.TestCase):
    def test_native_admission_for_bs4_and_row_strided_logits(self):
        native = load_class(
            WORKER / "tree_topk.py", "AscendTreeTopK",
            {"torch": NS(Tensor=object, device=object, bfloat16="bf16"),
             "torch_npu": NS(get_npu_format=lambda logits: logits.format, Format=NS(ND=2))},
        )
        op = object.__new__(native)

        def logits(shape=(4, 151936), dtype="bf16", device="npu",
                   stride=(151936 * 7, 1), pointer=128, storage_format=2):
            return NS(ndim=len(shape), shape=shape, dtype=dtype, device=NS(type=device),
                      stride=lambda axis: stride[axis], data_ptr=lambda: pointer, format=storage_format)

        self.assertTrue(op.supports(logits(), 20))
        for args in (dict(dtype="float32"), dict(device="cpu"),
                     dict(shape=(4, 151935)), dict(stride=(151936, 2)),
                     dict(stride=(151937, 1)), dict(shape=(41, 151936)),
                     dict(pointer=130), dict(storage_format=29)):
            self.assertFalse(op.supports(logits(**args), 20), args)
        self.assertFalse(op.supports(logits(), 33))

    def test_dispatch_uses_candidate_normalization_for_both_backends(self):
        cls = load_class(
            WORKER / "tree_speculator.py", "AscendDominoTreeSpeculator",
            {"AscendDominoSpeculator": object, "CUDAGraphMode": NS(NONE=None)},
        )
        events = []
        raw = NS(dtype="bf16", shape=(4, 151936))

        class Widened:
            def topk(self, width, dim):
                events.append(("torch.topk", width, dim))
                return selected, "ids"

            def log_softmax(self, dim):
                events.append(("log_softmax", dim))
                return "normalizer"

        def widen():
            events.append("float")
            return Widened()

        class Native:
            def supports(self, tensor, width):
                return tensor.dtype == "bf16"

            def __call__(self, tensor, width):
                self.assert_input(tensor, width)
                events.append("native")
                return selected, "ids"

        selected = Widened()
        raw.float = widen
        native = Native()
        native.assert_input = lambda tensor, width: self.assertEqual((tensor, width), (raw, 20))
        obj = object.__new__(cls)
        obj.candidate_topk = native
        obj._candidate_topk_logged = True
        self.assertEqual(obj._select_tree_candidates(raw, 20), ("normalizer", "ids"))
        self.assertEqual(events, ["native", ("log_softmax", -1)])
        raw.dtype = "float32"
        events.clear()
        self.assertEqual(obj._select_tree_candidates(raw, 20), ("normalizer", "ids"))
        self.assertEqual(events, ["float", ("torch.topk", 20, -1), ("log_softmax", -1)])

    def test_batched_native_row_limit_chunks_only_topk(self):
        cls = load_class(
            WORKER / "tree_speculator.py", "AscendDominoTreeSpeculator",
            {"AscendDominoSpeculator": object, "CUDAGraphMode": NS(NONE=None),
             "torch": NS(cat=lambda parts, dim: np.concatenate(parts, axis=dim).view(Logits))},
        )
        calls = []

        class Logits(np.ndarray):
            def float(self):
                return self

            def split(self, width, dim):
                return [self[i:i + width] for i in range(0, len(self), width)]

            def log_softmax(self, dim):
                calls.append(("normalize", len(self)))
                return self - np.logaddexp.reduce(self, axis=dim, keepdims=True)

        class TopK:
            MAX_ROWS = 40

            def supports(self, logits, width):
                return len(logits) <= self.MAX_ROWS

            def __call__(self, logits, width):
                calls.append(("topk", len(logits)))
                ids = np.argsort(-logits, axis=-1)[:, :width]
                return np.take_along_axis(logits, ids, axis=-1), ids

        obj = object.__new__(cls)
        obj.candidate_topk = TopK()
        obj._candidate_topk_logged = True
        for rows, expected in ((28, [28]), (60, [40, 20])):
            calls.clear()
            logits = np.random.default_rng(7).normal(size=(rows, 32)).view(Logits)
            log_probs, ids = obj._select_tree_candidates(logits, 20, batched=True)
            self.assertEqual(calls, [("topk", size) for size in expected] + [("normalize", rows)])
            values = np.take_along_axis(logits, ids, axis=-1)
            np.testing.assert_allclose(log_probs, values - np.logaddexp.reduce(values, axis=-1, keepdims=True))

    def test_config_only_accepts_library_for_compatible_tree_backend(self):
        config = load_file("tree_topk_test_config", ROOT / "native_tree_config.py").NativeTreeConfig
        self.assertIsNone(config().candidate_topk_library)
        self.assertFalse(config().batched_candidate_selection)
        config(attention_backend="catlass_a2", batched_candidate_selection=True)
        with self.assertRaisesRegex(ValueError, "requires catlass_a2"):
            config(batched_candidate_selection=True)
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            config(attention_backend="catlass_a2", batched_candidate_selection=1)
        config(attention_backend="catlass_a2", candidate_topk_library="tree_topk.so")
        for options in (dict(attention_backend="reference"),
                        dict(attention_backend="catlass_a2", candidate_width=33)):
            with self.assertRaises(ValueError):
                config(candidate_topk_library="tree_topk.so", **options)
        with self.assertRaises(ValueError):
            config(attention_backend="catlass_a2", candidate_topk_library="")


class NPUTests(unittest.TestCase):
    library = None
    benchmark = False

    def test_values_indices_noncontiguous_input_and_graph_replay(self):
        if self.library is None:
            self.skipTest("Pass --library on 910B3 with TASK_QUEUE_ENABLE=0")
        import torch
        import torch_npu  # noqa: F401

        op_type = load_file("tree_topk_device_test", WORKER / "tree_topk.py").AscendTreeTopK
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        op = op_type(self.library, device)
        torch.manual_seed(26)
        vocab = 151936

        def check(logits, result):
            values, ids = result
            reference_values = logits.float().topk(20, dim=-1).values
            torch.testing.assert_close(values, reference_values, rtol=0, atol=0)
            np_ids = ids.cpu().numpy()
            self.assertTrue(((0 <= np_ids) & (np_ids < logits.shape[1])).all())
            torch.testing.assert_close(logits.float().gather(-1, ids), values, rtol=0, atol=0)
            for row in np_ids:
                self.assertEqual(len(set(row)), 20)

        with torch.inference_mode():
            for rows in (1, 2, 3, 4):
                storage = torch.empty((rows, 2, vocab), device=device, dtype=torch.bfloat16)
                logits = storage[:, 0, :]
                self.assertTrue(op.supports(logits, 20))
                logits.normal_()
                check(logits, op(logits, 20))

                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    captured = op(logits, 20)
                for mode in ("random", "unique", "ties", "masked"):
                    if mode == "random":
                        logits.normal_()
                    elif mode == "unique":
                        logits.fill_(-2)
                        logits[:, 130000:130032].copy_(
                            torch.arange(32, device=device, dtype=torch.float32).bfloat16()
                        )
                    elif mode == "ties":
                        logits.fill_(1)
                    else:
                        # Only 21 finite tokens: covers padding Top32 then slicing to Top20.
                        logits.fill_(float("-inf"))
                        logits[:, 130000:130021].fill_(0)
                    graph.replay()
                    check(logits, captured)
                    if mode == "unique":
                        expected = torch.arange(130031, 130011, -1, device=device)
                        torch.testing.assert_close(captured[1], expected.expand(rows, -1))

                # An entirely invalid row returns safe indices and non-finite scores.
                logits.fill_(float("-inf"))
                graph.replay()
                self.assertTrue(torch.isneginf(captured[0]).all().item())
                safe = captured[1].cpu().numpy()
                self.assertTrue(((0 <= safe) & (safe < vocab)).all())

                if self.benchmark:
                    logits.normal_()
                    def native():
                        pair = op(logits, 20)
                        return pair, pair[0].log_softmax(-1)

                    def vendor():
                        wide = logits.float()
                        pair = wide.topk(20, dim=-1)
                        return pair, pair[0].log_softmax(-1)

                    def replay_us(fn):
                        fn()
                        torch.npu.synchronize()
                        captured_graph = torch.npu.NPUGraph()
                        with torch.npu.graph(captured_graph):
                            outputs = [fn() for _ in range(7)]
                        for _ in range(5):
                            captured_graph.replay()
                        torch.npu.synchronize()
                        begin = torch.npu.Event(enable_timing=True)
                        end = torch.npu.Event(enable_timing=True)
                        begin.record()
                        for _ in range(50):
                            captured_graph.replay()
                        end.record()
                        end.synchronize()
                        return 1000 * begin.elapsed_time(end) / (50 * len(outputs))

                    print(f"BS{rows} V={vocab} per step incl. log_softmax: "
                          f"torch={replay_us(vendor):.1f} us, AscendC={replay_us(native):.1f} us")


    def test_batched_candidate_tail_graph(self):
        if self.library is None:
            self.skipTest("Pass --library on 910B3 with TASK_QUEUE_ENABLE=0")
        import torch
        import torch_npu  # noqa: F401

        op_type = load_file("tree_topk_batched_npu", WORKER / "tree_topk.py").AscendTreeTopK
        cls = load_class(
            WORKER / "tree_speculator.py", "AscendDominoTreeSpeculator",
            {"AscendDominoSpeculator": object, "CUDAGraphMode": NS(NONE=None), "torch": torch},
        )
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        obj = object.__new__(cls)
        obj.candidate_topk = op_type(self.library, device)
        obj._candidate_topk_logged = True
        obj.model = NS(map_draft_to_target=lambda ids: ids)
        depth, rows, vocab, width = 7, 4, 151936, 20
        logits = torch.empty((depth, rows, vocab), device=device, dtype=torch.bfloat16)

        def fill_inputs(offset):
            logits.normal_()
            for position in range(depth):
                logits[position, :, (position + offset) % vocab] = 20

        def sequential():
            levels = []
            for row in logits.unbind(0):
                log_probs, ids = obj._select_tree_candidates(row, width)
                levels.append(torch.stack((ids.float(), log_probs), dim=-1))
            return torch.stack(levels, dim=1)

        def batched():
            recurrent = [row.argmax(dim=-1) for row in logits[:-1].unbind(0)]
            return obj._pack_batched_tree_candidates(logits, recurrent, width)

        def capture(fn):
            fn()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = fn()
            return graph, output

        def replay_us(graph):
            for _ in range(5):
                graph.replay()
            torch.npu.synchronize()
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(50):
                graph.replay()
            end.record()
            end.synchronize()
            return 1000 * begin.elapsed_time(end) / 50

        with torch.inference_mode():
            fill_inputs(0)
            old_graph, expected = capture(sequential)
            new_graph, actual = capture(batched)
            for offset in (19, vocab - 3):
                fill_inputs(offset)
                old_graph.replay()
                new_graph.replay()
                self.assertEqual(actual.shape, (rows, depth, width, 2))
                torch.testing.assert_close(actual[..., 0], expected[..., 0], rtol=0, atol=0)
                torch.testing.assert_close(actual[..., 1], expected[..., 1], rtol=0, atol=1e-4)
            if self.benchmark:
                print(
                    "BS4 depth=7 candidate stage with Top20 log_softmax and resident logits: "
                    f"sequential={replay_us(old_graph):.1f} us, "
                    f"batched={replay_us(new_graph):.1f} us"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--library")
    parser.add_argument("--benchmark", action="store_true")
    args, remaining = parser.parse_known_args()
    NPUTests.library = args.library
    NPUTests.benchmark = args.benchmark
    unittest.main(argv=[sys.argv[0], *remaining])
