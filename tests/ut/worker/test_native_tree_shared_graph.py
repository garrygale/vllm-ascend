# SPDX-License-Identifier: Apache-2.0
"""Host-side integration checks for the exact-shape shared Catlass graph."""
import ast
from collections import namedtuple
from contextlib import nullcontext
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from test_native_tree_catlass_batch import Layout, ROOT, tensor as slot_tensor


class SharedTargetGraphTests(unittest.TestCase):
    def test_shared_graph_dispatch_uses_scheduler_decode_layout(self):
        desc_type = namedtuple("Desc", "cg_mode num_tokens num_reqs max_query_len num_active_loras",
                               defaults=(None, 0))
        graph_path = ROOT / "tree_aclgraph.py"
        runner_path = ROOT.parent / "model_runner.py"

        class Base:
            def _init_candidates(self):
                self.ordinary_capture = True

            def gather_batch_req_state(self, scheduler_output, dummy_run):
                return scheduler_output.batch, None

        def replay(manager, desc):
            return desc

        env = dict(
            ModelAclGraphManager=Base, ModelCudaGraphManager=NS(run_fullgraph=replay),
            CUDAGraphMode=NS(NONE="NONE", FULL="FULL", FULL_DECODE_ONLY="FULL_DECODE_ONLY"),
            BatchExecutionDescriptor=desc_type, SchedulerOutput=object, Base=Base, np=np,
            is_pd_decode_recompute_scheduler_enabled=lambda config: False,
            logger=NS(info_once=lambda *args: None),
            torch=NS(profiler=NS(record_function=lambda _: nullcontext())),
        )
        graph = next(node for node in ast.parse(graph_path.read_text(encoding="utf-8")).body
                     if isinstance(node, ast.ClassDef))
        runner = next(node for node in ast.parse(runner_path.read_text(encoding="utf-8")).body
                      if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
        runner.decorator_list = []
        runner.bases = [ast.Name(id="Base", ctx=ast.Load())]
        runner.body = [node for node in runner.body if getattr(node, "name", "") == "gather_batch_req_state"]
        exec(compile(ast.fix_missing_locations(ast.Module(body=[graph, runner], type_ignores=[])),
                     "<shared graph dispatch>", "exec"), env)

        state = env["NPUModelRunner"]()
        state.vllm_config = None
        manager = env["TreeAclGraphManager"]()
        manager.vllm_config = NS(additional_config={"native_tree_config": {"shared_tree_budget": 32}})
        manager.compilation_config = NS(cudagraph_capture_sizes=[32])
        manager.cudagraph_mode = "FULL_DECODE_ONLY"
        manager.max_num_reqs = 4
        manager.decode_query_len = 32
        manager._capture_descs = {}
        manager._init_candidates()
        self.assertEqual(manager._capture_descs, {"FULL": [desc_type("FULL", 32, 4, 29)]})
        shared = manager.shared_decode_descs[4, 32]
        manager.model_runner = state
        manager.graphs = {}
        state.cudagraph_manager = manager

        counts = np.array([2, 6, 12, 12])
        batch = NS(req_ids=list("abcd"), num_tokens=32, num_scheduled_tokens=counts,
                   has_prefill=False, num_computed_prefill_tokens_np=np.array([7, 21, 15, 38]))
        schedule = NS(batch=batch, scheduled_spec_decode_tokens={
            req_id: [42] * (int(count) - 1) for req_id, count in zip(batch.req_ids, counts)
        })
        state.gather_batch_req_state(schedule, False)
        self.assertEqual(manager.dispatch(4, 32, None, 0, 12).cg_mode, "NONE")
        manager.graphs[shared] = object()
        self.assertIs(manager.dispatch(4, 32, None, 0, 12), shared)
        replay_args = []
        state.native_tree = NS(prepare_graph_replay=lambda count, packed_reqs:
                               replay_args.append((count, packed_reqs)))
        self.assertIs(manager.run_fullgraph(shared), shared)
        self.assertEqual(replay_args, [(32, 4)])
        for requests, tokens in ((3, 32), (4, 31)):
            self.assertEqual(manager.dispatch(requests, tokens, None, 0, 12).cg_mode, "NONE")
        batch.has_prefill = True
        state.gather_batch_req_state(schedule, False)
        self.assertEqual(manager.dispatch(4, 32, None, 0, 12).cg_mode, "NONE")
        batch.has_prefill = False
        batch.num_scheduled_tokens = np.array([29, 1, 1, 1])
        schedule.scheduled_spec_decode_tokens = {"a": [42] * 28}
        state.gather_batch_req_state(schedule, False)
        self.assertIs(manager.dispatch(4, 32, None, 0, 29), shared)
        schedule.scheduled_spec_decode_tokens.pop("a")
        state.gather_batch_req_state(schedule, False)
        self.assertEqual(manager.dispatch(4, 32, None, 0, 12).cg_mode, "NONE")
        options = manager.vllm_config.additional_config["native_tree_config"]
        options["shared_tree_budget_per_request"] = 8
        manager.compilation_config.cudagraph_capture_sizes = [8, 16, 24, 32]
        manager._init_candidates()
        self.assertEqual(list(manager.shared_decode_descs), [(4, 32), (3, 24), (2, 16), (1, 8)])
        for lengths in ([8], [1, 15], [2, 21, 1], [2, 6, 12, 12]):
            with self.subTest(lengths=lengths):
                requests, tokens = len(lengths), sum(lengths)
                desc = manager.shared_decode_descs[requests, tokens]
                batch.req_ids = list("abcd")[:requests]
                batch.num_tokens = tokens
                batch.num_computed_prefill_tokens_np = np.full(requests, 17)
                batch.num_scheduled_tokens = np.array(lengths)
                schedule.scheduled_spec_decode_tokens = {
                    req: [42] * (length - 1)
                    for req, length in zip(batch.req_ids, lengths) if length > 1
                }
                state.gather_batch_req_state(schedule, False)
                manager.graphs[desc] = object()
                self.assertIs(manager.dispatch(requests, tokens, None, 0, max(lengths)), desc)
                self.assertEqual(manager.dispatch(requests, tokens + 1, None, 0, max(lengths)).cg_mode, "NONE")
                self.assertIs(manager.run_fullgraph(desc), desc)
        self.assertEqual(replay_args[1:], [(8, 1), (16, 2), (24, 3), (32, 4)])
        options["shared_tree_extra_graph_shapes"] = [[3, 23]]
        manager.compilation_config.cudagraph_capture_sizes.append(23)
        manager._init_candidates()
        self.assertIn((3, 23), manager.shared_decode_descs)
        options.clear()
        options["shared_tree_budget"] = 16
        manager._init_candidates()
        self.assertEqual(list(manager.shared_decode_descs), [(4, 16)])
        options.clear()
        manager._init_candidates()
        self.assertFalse(manager.shared_decode_descs)
        self.assertTrue(manager.ordinary_capture)

    def test_shared_graph_captures_balanced_rows_and_replays_ragged_rows(self):
        runtime_path = ROOT / "tree_runtime.py"
        runtime = next(node for node in ast.parse(runtime_path.read_text(encoding="utf-8")).body
                       if isinstance(node, ast.ClassDef))
        runtime.body = [node for node in runtime.body if getattr(node, "name", "") in
                        {"prepare_graph_capture", "prepare_graph_replay"}]
        env = {"torch": NS(arange=lambda *args, **_: slot_tensor(np.arange(*args)), int32=np.int32,
                           zeros_like=lambda x: slot_tensor(np.zeros_like(x)))}
        exec(compile(ast.Module(body=[runtime], type_ignores=[]), "<shared graph runtime>", "exec"), env)
        state = env["NativeTreeRuntime"]()
        shapes = {(bs, bs * 8): NS(num_reqs=bs, num_tokens=bs * 8) for bs in range(1, 5)}
        state.runner = NS(device="cpu", num_speculative_steps=31,
                          cudagraph_manager=NS(shared_decode_descs=shapes))
        state.graph_slots = slot_tensor(np.empty(32, dtype=np.int64))
        state.graph_caches = {1: "cache1", 2: "cache2"}
        state.target_attentions = []
        state.catlass = NS(table=slot_tensor([0]), prepare=lambda *args: None,
                           prepare_addresses=lambda *args: None)
        state._prepare_batch_write_slots = lambda: None
        prep = []
        state._prepare_uniform_catlass = lambda pages, slots: prep.append((pages, slots.copy()))
        modules = {"vllm_ascend.worker.v2.spec_decode.tree_layout": NS(NativeTreeLayout=Layout)}

        for lengths in ([8], [15, 1], [22, 1, 1], [2, 6, 12, 12], [1, 1, 1, 29]):
            with self.subTest(lengths=lengths):
                requests, tokens = len(lengths), sum(lengths)
                state.catlass_batch = NS(prepared=True, batch_size=requests, count=tokens)
                dummy_batch = NS(num_reqs=requests, num_tokens=tokens, num_scheduled_tokens=[8] * requests)
                with patch.dict("sys.modules", modules):
                    state.prepare_graph_capture(dummy_batch)
                self.assertEqual([(a, b) for a, b, *_ in state.rows],
                                 [(8 * row, 8 * (row + 1)) for row in range(requests)])
                if requests == 1:
                    state.prepare_graph_replay(8, packed_reqs=1)
                    self.assertEqual(len(state.attention_commits), 2)
                    for row, _, slots in state.attention_commits:
                        self.assertEqual(row, 0)
                        np.testing.assert_array_equal(slots, np.arange(1, 9))
                    continue
                pages, slots = prep.pop()
                np.testing.assert_array_equal(pages[:, 0], np.arange(requests))
                np.testing.assert_array_equal(slots.reshape(requests, 8),
                                              np.arange(requests)[:, None] * 128 + np.arange(1, 9))
                offsets = np.cumsum([0, *lengths])
                state.rows = [(a, b, 1, None) for a, b in zip(offsets, offsets[1:])]
                state.ragged_batch_metadata = (None, offsets)
                state.prepare_graph_replay(tokens, packed_reqs=requests)
                self.assertEqual(state.attention_commits,
                                 [(row, cache, None) for row in range(requests)
                                  for cache in state.graph_caches.values()])
                state.ragged_batch_metadata = None
                with self.assertRaisesRegex(RuntimeError, "mismatched packed batch"):
                    state.prepare_graph_replay(tokens, packed_reqs=requests)


if __name__ == "__main__":
    unittest.main()
