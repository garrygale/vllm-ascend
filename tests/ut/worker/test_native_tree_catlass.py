# SPDX-License-Identifier: Apache-2.0
"""Host integration contracts and optional real A2 paged-attention parity."""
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


Config = load("catlass_config_test", "native_tree_config.py").NativeTreeConfig
Layout = load("catlass_layout_test", "worker/v2/spec_decode/tree_layout.py").NativeTreeLayout


def config():
    return NS(
        model_config=NS(hf_config=NS(model_type="qwen3", num_attention_heads=32,
            num_key_value_heads=8, hidden_size=4096, head_dim=128),
            dtype="torch.bfloat16", enforce_eager=True),
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1),
        scheduler_config=NS(max_num_seqs=1, async_scheduling=False),
        cache_config=NS(block_size=128),
        speculative_config=NS(tree_budget=16))


class HostTests(unittest.TestCase):
    def test_commit_only_import_does_not_load_model_operators(self):
        import builtins
        from unittest.mock import patch

        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name == "torch":
                return NS()
            if name.startswith("vllm_ascend.device") or name.startswith("vllm_ascend.ops"):
                raise AssertionError("Commit-only import loaded model operators: " + name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            module = load("catlass_import_regression", "worker/v2/spec_decode/tree_catlass.py")
        self.assertTrue(callable(module.CatlassTreeAttention._page_stride_multiplier))

    def test_commit_snapshots_overlapping_paths_and_preserves_interleaved_storage(self):
        class Tensor(np.ndarray):
            device = "npu:0"
            def stride(self): return tuple(n // self.itemsize for n in self.strides)
            def as_strided(self, shape, stride):
                return np.lib.stride_tricks.as_strided(self, shape=shape,
                    strides=tuple(n*self.itemsize for n in stride)).view(Tensor)
            def view(self, *args):
                if args and isinstance(args[0], int): return self.reshape(*args)
                return super().view(*args)
        def tensor(x, **kw): return np.asarray(x,dtype=np.int64).view(Tensor)
        writes = []
        gathers = []
        def select(x, dim, indices):
            gathers.append(x.shape)
            return np.take(x,indices,axis=dim).view(Tensor)
        def scatter(key,value,key_cache,value_cache,slot_mapping):
            writes.append(1)
            key_cache[slot_mapping//128,slot_mapping%128] = key
            value_cache[slot_mapping//128,slot_mapping%128] = value
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n,ast.ClassDef)]
        env = {"torch":NS(tensor=tensor,index_select=select,long=np.int64),
               "_device_operator":lambda: NS(reshape_and_cache=scatter)}
        exec(compile(source,"<commit>","exec"),env)
        obj = object.__new__(env["CatlassTreeAttention"])
        obj.device = "npu:0"
        obj.addresses_ready = True
        logical = np.array([127,128,129,130,255,256,257,511])
        for factor in (1,2,4):
            for path in ((0,), (0,1,2), (0,2,3,7), (0,3,5,7)):
                caches, expected, allocations = [], [], []
                for layer in range(2):
                    backing = np.arange(4*max(factor,2)*128*8*128,dtype=np.int32).reshape(4,max(factor,2),128,8,128)
                    backing += layer * 10000000
                    if factor == 1:
                        k,v = backing[:,0].copy(),backing[:,1].copy()
                    else:
                        k,v = backing[:,0],backing[:,1]
                    before = backing.copy()
                    ek,ev = k.copy(),v.copy()
                    src,dst = logical[list(path)],logical[:len(path)]
                    ek[dst//128,dst%128] = k[src//128,src%128].copy()
                    ev[dst//128,dst%128] = v[src//128,src%128].copy()
                    caches.append((k.view(Tensor),v.view(Tensor)))
                    expected.append((ek,ev))
                    allocations.append((backing,before))
                obj.address_buffers = {factor:(None,tensor(logical+(logical//128)*((factor-1)*128)))}
                writes.clear(); gathers.clear()
                obj.compact_caches(caches,path)
                for (k,v),(ek,ev),(backing,before) in zip(caches,expected,allocations):
                    np.testing.assert_array_equal(k,ek)
                    np.testing.assert_array_equal(v,ev)
                    if factor > 1:
                        before[:,0],before[:,1] = ek,ev
                        np.testing.assert_array_equal(backing,before)
                identity = path == tuple(range(len(path)))
                self.assertEqual(len(writes),0 if identity else 2)
                self.assertEqual(len(gathers),0 if identity else 5) # one slot gather per layout

    def test_feature_commit_snapshots_aliases_and_skips_identity_paths(self):
        class Tensor(np.ndarray):
            device = "cpu"
            def copy_(self,x): self[...] = x
        def tensor(x,**kw): return np.asarray(x,dtype=np.int64).view(Tensor)
        calls=[]
        def select(x,dim,indices):
            calls.append(1)
            return np.take(x,indices,axis=dim)
        source=ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=="NativeTreeRuntime")
        sample=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="sample")
        loop=next(n for n in reversed(sample.body) if isinstance(n,ast.For) and
                  isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=="enumerate")
        code=compile(ast.Module(body=[loop],type_ignores=[]),"<feature commit>","exec")
        for path in ((0,), (0,1,2), (0,2,3)):
            hidden=tensor(np.arange(24).reshape(6,4)); before=hidden.copy()
            ids=tensor(np.arange(6)); calls.clear()
            env={"self":NS(rows=[(1,5,0,NS(parents=(-1,0,1)))],runner=NS(speculator=NS())),
                 "paths":[path],"features":[hidden,hidden],"hidden":hidden,"batch":NS(input_ids=ids),
                 "torch":NS(tensor=tensor,index_select=select,long=np.int64)}
            exec(code,env)
            expected=before.copy(); expected[1:1+len(path)]=before[1+np.array(path)]
            np.testing.assert_array_equal(hidden,expected)
            np.testing.assert_array_equal(ids[1:1+len(path)],1+np.array(path))
            self.assertEqual(len(calls),0 if path==tuple(range(len(path))) else 3)

    def test_fused_forward_uses_tree_positions_and_preserves_non_tree_forward(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.FunctionDef)
                       and n.name == "qwen3_tree_fused_forward"]
        calls = []
        def fused(*args):
            calls.append(args)
            return "q", "k", "v"
        env = {"_device_operator": lambda: NS(split_qkv_rmsnorm_rope=fused)}
        exec(compile(source, "<fused forward>", "exec"), env)
        runtime = NS(active=False)
        obj = NS(_tree_runtime=runtime, _tree_original_forward=lambda p,h: "original",
                 qkv_proj=lambda h: (h, None), q_norm=NS(weight="qw", variance_epsilon=1e-6),
                 k_norm=NS(weight="kw"), q_size=4096, kv_size=1024, head_dim=128,
                 _tree_cos_sin_cache="rope", attn=lambda *args: args,
                 o_proj=lambda x: (x, None))
        positions = [100, 101, 101, 102]
        fn = env["qwen3_tree_fused_forward"]
        self.assertEqual(fn(obj, positions, "qkv"), "original")
        self.assertFalse(calls)
        runtime.active = True
        self.assertEqual(fn(obj, positions, "qkv"), ("q", "k", "v"))
        self.assertIs(calls[0][-1], positions)
        self.assertEqual(calls[0][3:7], (4096, 1024, 128, 1e-6))

    def test_address_buffers_refresh_in_place_per_layout_without_layer_arithmetic(self):
        class Tensor(np.ndarray):
            device = "npu:0"
            def numel(self): return self.size
            def copy_(self, x): self[...] = x
        def tensor(x): return np.asarray(x).view(Tensor)
        def empty(shape, dtype=None, **kw): return np.empty(shape, dtype=dtype).view(Tensor)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {"torch": NS(empty_like=lambda x: empty(x.shape, x.dtype), empty=empty,
                          mul=lambda a,b,out: np.multiply(a,b,out=out),
                          npu=NS(is_current_stream_capturing=lambda: False))}
        exec(compile(source, "<address buffers>", "exec"), env)
        obj = object.__new__(env["CatlassTreeAttention"])
        obj.address_buffers = None
        obj.max_queries = 32
        obj.table = tensor([3, 0, 2, 1]).astype(np.int32).view(Tensor)
        page = 128 * 8 * 128
        caches = [(NS(shape=(4,128,8,128), stride=lambda f=f: (f*page,1024,128,1)),)*2
                  for f in (1,2,4)]
        slots = tensor([127,128,255,511])
        obj.prepare_addresses(caches, slots)
        addresses = {f: (t.ctypes.data, sl.ctypes.data) for f,(t,sl) in obj.address_buffers.items()}
        for step in range(3):
            obj.table[:] = np.roll(obj.table, 1)
            slots[:] = [step, 129+step, 256+step, 500+step]
            obj.prepare_addresses(caches, slots)
            for factor,(k,v) in zip((1,2,4),caches):
                table, physical = obj.address_buffers[factor]
                self.assertEqual((table.ctypes.data,physical.ctypes.data), addresses[factor])
                np.testing.assert_array_equal(table,obj.table*factor)
                np.testing.assert_array_equal(physical[:4],slots+(slots//128)*((factor-1)*128))
                for _ in range(3): self.assertIs(obj._physical_block_table(k,v),table)
        obj.addresses_ready = False
        with self.assertRaisesRegex(RuntimeError,"not refreshed"):
            obj._physical_block_table(*caches[0])

    def test_b64_is_available_for_fixed_single_request_only(self):
        cfg = config()
        cfg.speculative_config.tree_budget = 64
        options = dict(attention_backend="catlass_a2", catlass_library="/tmp/lib.so")
        Config(**options).validate_catlass(cfg)
        with self.assertRaisesRegex(ValueError, r"\[2,32\]"):
            Config(**options, shared_tree_budget=32).validate_catlass(cfg)
        cfg.scheduler_config.max_num_seqs = 2
        with self.assertRaisesRegex(ValueError, r"\[2,32\]"):
            Config(**options).validate_catlass(cfg)

    def test_catlass_contract_rejects_unsupported_shapes_and_execution_modes(self):
        cfg = config()
        settings = Config(attention_backend="catlass_a2", catlass_library="/tmp/lib.so")
        settings.validate_catlass(cfg)
        changes = [
            ("model_config", "dtype", "torch.float16"),
            ("model_config", "enforce_eager", False),
            ("parallel_config", "tensor_parallel_size", 2),
            ("parallel_config", "data_parallel_size", 2),
            ("scheduler_config", "async_scheduling", True),
            ("cache_config", "block_size", 16),
            ("speculative_config", "tree_budget", 65),
        ]
        for section, key, value in changes:
            cfg = config()
            setattr(getattr(cfg, section), key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                settings.validate_catlass(cfg)
        cfg = config()
        cfg.model_config.hf_config.model_type = "qwen3_5_text"
        with self.assertRaises(ValueError):
            settings.validate_catlass(cfg)

    def test_interleaved_pages_map_to_actual_kv_addresses_without_copying_cache(self):
        class Tensor(np.ndarray):
            def stride(self): return tuple(n // self.itemsize for n in self.strides)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {}
        exec(compile(source, "<page addressing>", "exec"), env)
        bridge = object.__new__(env["CatlassTreeAttention"])
        bridge.table = np.array([3, 0, 2, 1], dtype=np.int32)
        page = 128 * 8 * 128
        for factor in (1, 2, 4):
            # Nonzero base offsets and independent K/V starts are intentional.
            storage = np.arange(29 + 4 * factor * page, dtype=np.int64)
            k = np.ndarray((4, 128, 8, 128), dtype=storage.dtype, buffer=storage,
                           offset=29 * 8, strides=(factor * page * 8, 1024 * 8, 128 * 8, 8)).view(Tensor)
            v_storage = storage if factor > 1 else storage.copy()
            v_offset = 29 + (page if factor > 1 else 0)
            v = np.ndarray(k.shape, dtype=k.dtype, buffer=v_storage,
                           offset=v_offset * 8, strides=k.strides).view(Tensor)
            mapped = bridge._physical_block_table(k, v)
            np.testing.assert_array_equal(mapped, bridge.table * factor)
            np.testing.assert_array_equal(bridge.table, [3, 0, 2, 1])
            for cache, backing in ((k, storage), (v, v_storage)):
                base_offset = (cache.ctypes.data - backing.ctypes.data) // backing.itemsize
                for logical, physical in enumerate(mapped):
                    for token, head, dim in ((0, 0, 0), (127, 7, 127), (63, 3, 8)):
                        offset = base_offset + int(physical) * page + token * 1024 + head * 128 + dim
                        self.assertEqual(backing[offset], cache[bridge.table[logical], token, head, dim])
            if factor == 1:
                self.assertIs(mapped, bridge.table)

    def test_native_kv_writer_preserves_interleaved_planes_and_unwritten_slots(self):
        class Tensor(np.ndarray):
            def stride(self): return tuple(n // self.itemsize for n in self.strides)
            def as_strided(self, shape, stride):
                return np.lib.stride_tricks.as_strided(
                    self, shape=shape, strides=tuple(n * self.itemsize for n in stride))
        calls = []
        def scatter(key, value, key_cache, value_cache, slot_mapping):
            self.assertTrue(key_cache.flags.c_contiguous)
            self.assertTrue(value_cache.flags.c_contiguous)
            calls.append(1)
            for cache, values in ((key_cache, key), (value_cache, value)):
                cache[slot_mapping // 128, slot_mapping % 128] = values
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {"_device_operator": lambda: NS(reshape_and_cache=scatter)}
        exec(compile(source, "<cache writer>", "exec"), env)
        bridge = object.__new__(env["CatlassTreeAttention"])
        for factor in (1, 2, 4):
            # The unused planes are sentinels too; compare the whole allocation.
            backing = np.full((4, max(factor, 2), 128, 8, 128), -99, dtype=np.int32)
            if factor == 1:
                k = np.full((4, 128, 8, 128), -99, dtype=np.int32)
                v = k.copy()
            else:
                k, v = backing[:, 0], backing[:, 1]
            original = backing.copy()
            k_expected, v_expected = k.copy(), v.copy()
            for slots in (np.array([0, 127, 128, 511]), np.array([510, 255, 129, 1])):
                values = np.arange(4 * 8 * 128, dtype=np.int32).reshape(4, 8, 128)
                bridge.write_cache(values, -values, k.view(Tensor), v.view(Tensor), slots)
                k_expected[slots // 128, slots % 128] = values
                v_expected[slots // 128, slots % 128] = -values
                np.testing.assert_array_equal(k, k_expected)
                np.testing.assert_array_equal(v, v_expected)
                if factor > 1:
                    original[:, 0], original[:, 1] = k_expected, v_expected
                    np.testing.assert_array_equal(backing, original)
        self.assertEqual(len(calls), 6)

    def test_unsupported_kv_strides_fail_instead_of_silently_misaddressing(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {}
        exec(compile(source, "<page validation>", "exec"), env)
        bridge = object.__new__(env["CatlassTreeAttention"])
        bridge.table = np.array([0], dtype=np.int32)
        page = 128 * 8 * 128
        good = NS(shape=(4, 128, 8, 128), stride=lambda: (page, 1024, 128, 1))
        for strides in ((page + 32, 1024, 128, 1), (page, 1024, 1, 8),
                        (0, 1024, 128, 1), (2 * page, 1024, 128, 1)):
            bad = NS(shape=good.shape, stride=lambda: strides)
            with self.subTest(strides=strides), self.assertRaises(ValueError):
                bridge._physical_block_table(good, bad)

    def test_full_decode_admission(self):
        cfg = config()
        cfg.model_config.enforce_eager = False
        cfg.compilation_config = NS(cudagraph_mode="FULL_DECODE_ONLY")
        settings = Config(attention_backend="catlass_a2", catlass_library="/tmp/lib.so")
        settings.validate_catlass(cfg)
        for mode in ("FULL", "PIECEWISE", "NONE"):
            cfg.compilation_config.cudagraph_mode = mode
            with self.assertRaises(ValueError):
                settings.validate_catlass(cfg)

    def test_graph_dispatch_excludes_prefill_partial_and_dummy_batches(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_aclgraph.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        class Base:
            def dispatch(self, *args, **kwargs): return NS(cg_mode="FULL",num_reqs=args[0],num_tokens=args[1])
        env = {"ModelAclGraphManager": Base, "CUDAGraphMode": NS(NONE="NONE"),
               "BatchExecutionDescriptor": lambda mode, *a, **k: mode}
        exec(compile(source, "<dispatch>", "exec"), env)
        manager = object.__new__(env["TreeAclGraphManager"])
        manager.model_runner = NS(tree_graph_dummy=False)
        manager.decode_query_len = 16
        self.assertEqual(manager.dispatch(1, 16, 16, 0).cg_mode, "FULL")
        self.assertEqual(manager.dispatch(4, 64, 16, 0).cg_mode, "FULL")
        for args in ((1, 16, None, 0), (1, 8, 8, 0), (2, 16, 8, 0)):
            self.assertEqual(manager.dispatch(*args), "NONE")
        manager.model_runner.tree_graph_dummy = True
        self.assertEqual(manager.dispatch(1, 16, 16, 0), "NONE")

    def test_graph_replay_restores_commits_with_current_slots(self):
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {}
        exec(compile(source, "<commit>", "exec"), env)
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime.active = True
        runtime.runner = NS(num_speculative_steps=2)
        runtime.rows = [(0, 3, 127, NS(parents=(-1, 0)))]
        runtime.graph_slots = np.array([8, 9, 10])
        runtime.graph_caches = {1: "layer1", 2: "layer2"}
        for slots in ([8, 9, 10], [255, 512, 513]):
            runtime.graph_slots[:] = slots
            runtime.prepare_graph_replay(3)
            self.assertEqual(len(runtime.attention_commits), 2)
            for row, cache, indices in runtime.attention_commits:
                np.testing.assert_array_equal(indices, slots)
        runtime.active = False
        with self.assertRaises(RuntimeError):
            runtime.prepare_graph_replay(3)

    def test_prepare_inverts_visibility_and_refreshes_after_tree_size_changes(self):
        class Tensor(np.ndarray):
            device = "npu:0"
            def is_contiguous(self): return self.flags.c_contiguous
            def numel(self): return self.size
            def fill_(self, value): self[...] = value
            def copy_(self, value): self[...] = value
            def data_ptr(self): return self.ctypes.data
        def tensor(value, dtype=None, **kwargs):
            return np.array(value, dtype=dtype).view(Tensor)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_catlass.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {"torch": NS(tensor=tensor, bool=np.bool_, int32=np.dtype("int32"))}
        exec(compile(source, "<catlass metadata>", "exec"), env)
        obj = object.__new__(env["CatlassTreeAttention"])
        obj.device, obj.cores = "npu:0", 20
        obj.mask = tensor(np.zeros((1024, 1024), dtype=np.float32))
        obj.q_len, obj.kv_len = tensor([0]), tensor([0])
        obj.tiling_cpu, obj.tiling = tensor([0], dtype=np.uint8), tensor([0], dtype=np.uint8)
        obj.max_queries = 32
        obj._tiling = lambda *args: 0
        table = tensor([7, 3, 9], dtype=np.int32)
        for tree, prefix in ((Layout((-1, -1, 0), (1, 1, 2)), 127),
                             (Layout((-1,), (1,)), 129)):
            obj.prepare(tree, prefix, table)
            count = len(tree.parents) + 1
            np.testing.assert_array_equal(obj.mask[:count, :count], ~np.array(tree.visible()))
            self.assertEqual(obj.q_len[0], count)
            self.assertEqual(obj.kv_len[0], prefix + count)
            self.assertIs(obj.table, table)
        obj.graph_mode = True
        obj.table = tensor([0, 0, 0], dtype=np.int32)
        address = obj.table.data_ptr()
        obj.prepare(tree, 129, table)
        np.testing.assert_array_equal(obj.table[:2], [7, 3])
        obj.prepare(tree, 127, tensor([2, 1, 0], dtype=np.int32))
        self.assertEqual(obj.table.data_ptr(), address)
        np.testing.assert_array_equal(obj.table[:2], [2, 1])

    def test_backend_must_be_explicit_and_library_required(self):
        self.assertEqual(Config().attention_backend, "reference")
        with self.assertRaises(ValueError):
            Config(attention_backend="unknown")
        with self.assertRaises(ValueError):
            Config(attention_backend="catlass_a2").validate_catlass(config())

    def test_runtime_writes_nodes_before_paged_kernel_and_keeps_commit_slots(self):
        zero_sizes = []
        class Tensor(np.ndarray):
            def zero_(self): zero_sizes.append(len(self)); self[...] = 0
            def long(self): return self.astype(np.int64).view(Tensor)
            def clone(self): return self.copy().view(Tensor)
            def reshape_as(self, other): return self.reshape(other.shape)
            def copy_(self, other): self[...] = other
        def tensor(a): return np.array(a).view(Tensor)
        source = ast.parse((ROOT / "worker/v2/spec_decode/tree_runtime.py").read_text(encoding="utf-8"))
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        events = []
        def write(cache, slots, values):
            cache[slots] = values
            events.append("write")
        env = {"write_slots": write}
        exec(compile(source, "<runtime>", "exec"), env)
        runtime = object.__new__(env["NativeTreeRuntime"])
        runtime._check_eager_partition = lambda: None
        tree = Layout((-1, -1), (1, 1))
        runtime.rows = [(0, 3, 5, tree)]
        runtime.slots = tensor([[11, 14, 17]])
        runtime.attention_commits = []
        query = tensor(np.zeros((3, 4)))
        key = tensor(np.arange(12).reshape(3, 4))
        value = key + 100
        cache = [tensor(np.zeros((20, 2, 2))), tensor(np.zeros((20, 2, 2)))]
        def kernel(q, k, v, scale):
            self.assertEqual(events, ["write", "write"])
            np.testing.assert_array_equal(k[[11, 14, 17]], key.reshape(3, 2, 2))
            np.testing.assert_array_equal(v[[11, 14, 17]], value.reshape(3, 2, 2))
            return tensor(np.ones((3, 2, 2)))
        kernel.write_cache = lambda k, v, kc, vc, slots: (write(kc, slots, k), write(vc, slots, v))
        runtime.catlass = kernel
        runtime.catlass_rows = {0: kernel}
        runtime.capture_preparing = False
        runtime.graph_mode = False
        out = tensor(np.full((5, 4), np.nan))
        runtime.attention(0, NS(num_heads=2, num_kv_heads=2, head_size=2, scale=1),
                          query, key, value, cache, out)
        np.testing.assert_array_equal(out[:3], 1)
        np.testing.assert_array_equal(out[3:], 0)
        self.assertEqual(zero_sizes, [2])
        zero_sizes.clear()
        events.clear()
        runtime.attention_commits.clear()
        runtime.attention(0, NS(num_heads=2, num_kv_heads=2, head_size=2, scale=1),
                          query, key, value, cache, out[:3])
        self.assertEqual(zero_sizes, [])
        self.assertEqual(len(runtime.attention_commits), 1)
        np.testing.assert_array_equal(runtime.attention_commits[0][2], [11, 14, 17])


class DeviceTests(unittest.TestCase):
    library = None
    max_queries = 32

    def test_native_commit_matches_snapshot_reference_on_npu(self):
        if not self.library:
            self.skipTest("Pass --library on an Ascend A2 host for commit validation")
        import torch
        import torch_npu  # noqa: F401
        backend=load("catlass_commit_device","worker/v2/spec_decode/tree_catlass.py")
        torch.npu.set_device(0)
        obj=object.__new__(backend.CatlassTreeAttention)
        obj.device=torch.device("npu:0"); obj.addresses_ready=True
        slots=torch.tensor([127,128,129,130,255,256,257,511],device=obj.device)
        for factor in (1,2,4):
            for path in ((0,), (0,1,2), (0,2,3,7), (0,3,5,7)):
                backing=torch.randn(4,max(factor,2),128,8,128,device=obj.device,dtype=torch.bfloat16)
                k,v=backing[:,0],backing[:,1]
                if factor==1: k,v=k.contiguous(),v.contiguous()
                before=backing.clone(); ek,ev=k.clone(),v.clone()
                indices=torch.tensor(path,device=obj.device)
                src,dst=slots[indices],slots[:len(path)]
                ek[dst//128,dst%128]=k[src//128,src%128].clone()
                ev[dst//128,dst%128]=v[src//128,src%128].clone()
                obj.address_buffers={factor:(None,slots+(slots//128)*((factor-1)*128))}
                obj.compact_caches([(k,v)],path)
                torch.testing.assert_close(k,ek,rtol=0,atol=0)
                torch.testing.assert_close(v,ev,rtol=0,atol=0)
                if factor>1:
                    before[:,0],before[:,1]=ek,ev
                    torch.testing.assert_close(backing,before,rtol=0,atol=0)

    def test_fused_qkv_rope_with_tree_positions_and_graph_replay(self):
        if not self.library:
            self.skipTest("Pass --library on an Ascend A2 host for fusion validation")
        import torch
        import torch_npu
        import importlib
        importlib.import_module("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope")
        from vllm_ascend.device.device_op import DeviceOperator
        torch.npu.set_device(0)
        device = "npu:0"
        torch.manual_seed(131)
        qkv = torch.randn(16, 6144, device=device, dtype=torch.bfloat16)
        qw = torch.randn(128, device=device, dtype=torch.bfloat16)
        kw = torch.randn_like(qw)
        theta = torch.arange(2048,device=device)[:,None] * (1000000. ** (-torch.arange(0,128,2,device=device).float()/128))
        cache = torch.cat((theta.cos(), theta.sin()),dim=-1).bfloat16()
        positions = torch.arange(16,device=device,dtype=torch.int64)
        def run():
            return DeviceOperator.split_qkv_rmsnorm_rope(qkv,qw,kw,4096,1024,128,1e-6,None,None,cache,positions)
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph): outputs = run()
        for depth in ([0]+[1]*15, list(range(16)), [0,1,1,2,2,2,2,3,3,3,3,3,3,3,3,3]):
            positions.copy_(torch.tensor(depth,device=device)+127)
            qkv.copy_(torch.randn_like(qkv))
            graph.replay()
            q,k,v = qkv.split((4096,1024,1024),dim=-1)
            expected = []
            for x,w in ((q,qw),(k,kw)):
                normalized,_ = torch_npu.npu_rms_norm(x.reshape(16,-1,128).contiguous(),w,1e-6)
                cos,sin = cache[positions].float().chunk(2,dim=-1)
                x1,x2 = normalized.float().chunk(2,dim=-1)
                y = torch.cat((x1*cos[:,None]-x2*sin[:,None],x2*cos[:,None]+x1*sin[:,None]),dim=-1)
                expected.append(y.reshape_as(x).bfloat16())
            for actual,reference in zip(outputs,(*expected,v)):
                torch.testing.assert_close(actual,reference,rtol=2e-2,atol=2e-2)

    def test_graph_replay_refreshes_mask_lengths_and_block_table(self):
        if not self.library:
            self.skipTest("Pass --library and TASK_QUEUE_ENABLE=0 on an Ascend A2 host")
        import torch
        import torch_npu  # noqa: F401
        backend = load("catlass_graph_device", "worker/v2/spec_decode/tree_catlass.py")
        ops = load("catlass_graph_reference", "worker/v2/spec_decode/tree_ops.py")
        torch.npu.set_device(0)
        device = torch.device("npu:0")
        count = 64 if self.max_queries == 64 else 16
        kernel = backend.CatlassTreeAttention(self.library, device, graph_mode=True,
                                              max_model_len=1024, max_queries=self.max_queries)
        torch.manual_seed(72)
        q = torch.rand((count, 32, 128), device=device, dtype=torch.bfloat16) - .5
        backing = torch.rand((8, 2, 128, 8, 128), device=device, dtype=torch.bfloat16) - .5
        k, v = backing[:, 0], backing[:, 1]
        self.assertFalse(k.is_contiguous())
        chain = Layout(tuple(range(-1, count - 2)), tuple(range(1, count)))
        star = Layout((-1,) * (count - 1), (1,) * (count - 1))
        tree_device = load("catlass_mask_device", "worker/v2/spec_decode/tree_device.py")

        def device_layout(tree):
            bits = [1]
            metadata = []
            for slot, (parent, depth) in enumerate(zip(tree.parents, tree.depths), 1):
                visible = bits[parent + 1] | (1 << slot)
                bits.append(visible)
                signed = visible if visible < (1 << 63) else visible - (1 << 64)
                metadata.append((slot, parent, depth, signed))
            return tree_device.DeviceTreeLayout(torch.tensor(metadata, device=device, dtype=torch.int64))
        table = torch.arange(8, device=device, dtype=torch.int32)
        kernel.prepare(device_layout(chain), 127, table)
        kernel(q, k, v, 128 ** -.5)
        torch.npu.synchronize()
        write_slots = torch.arange(127, 127 + count, device=device, dtype=torch.int64)
        new_k = torch.rand((count, 8, 128), device=device, dtype=torch.bfloat16)
        new_v = torch.rand_like(new_k)
        kernel.prepare_addresses([(k, v)], write_slots)
        kernel.write_cache(new_k, new_v, k, v, write_slots)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            kernel.write_cache(new_k, new_v, k, v, write_slots)
            captured = kernel(q, k, v, 128 ** -.5).clone()
        for history, tree in ((127, chain), (128, star), (129, chain), (511, star), (1, chain)):
            q.copy_(torch.rand_like(q) - .5)
            table = torch.randperm(8, device=device, dtype=torch.int32)
            kernel.prepare(device_layout(tree), history, table)
            positions = torch.arange(history, history + count, device=device)
            write_slots.copy_(table[positions // 128].long() * 128 + positions % 128)
            new_k.copy_(torch.rand_like(new_k))
            new_v.copy_(torch.rand_like(new_v))
            kernel.prepare_addresses([(k, v)], write_slots)
            graph.replay()
            torch.testing.assert_close(ops.read_slots(k, write_slots), new_k)
            torch.testing.assert_close(ops.read_slots(v, write_slots), new_v)
            actual = captured.clone()
            logical = torch.arange(history + count, device=device)
            slots = table[logical // 128].long() * 128 + logical % 128
            keys, values = ops.read_slots(k, slots).float(), ops.read_slots(v, slots).float()
            expected = ops.incremental_attention(q.float(), keys[history:], values[history:],
                keys[:history], values[:history], torch.tensor(tree.visible(), device=device), 128 ** -.5)
            torch.npu.synchronize()
            self.assertTrue(torch.isfinite(actual).all().item())
            self.assertLess(((actual.float() - expected).norm() / expected.norm()).item(), 5e-3)

    def test_paged_kernel_with_changing_lengths_masks_and_nonidentity_tables(self):
        if not self.library:
            self.skipTest("Pass --library on an Ascend A2 host")
        import torch
        import torch_npu  # noqa: F401
        backend = load("catlass_bridge_device", "worker/v2/spec_decode/tree_catlass.py")
        torch.npu.set_device(0)
        device = torch.device("npu:0")
        kernel = backend.CatlassTreeAttention(self.library, device, max_queries=self.max_queries)
        ops = load("catlass_reference_device", "worker/v2/spec_decode/tree_ops.py")
        torch.manual_seed(91)
        for history in (1, 127, 128, 129, 4096):
            counts = (64, 33, 32, 3, 16, 1) if self.max_queries == 64 else (32, 3, 16, 1)
            for count in counts:
                with self.subTest(history=history, count=count):
                    parents = tuple(-1 if i % 2 == 0 else i - 1 for i in range(count - 1))
                    depths = tuple(1 if p == -1 else 2 for p in parents)
                    tree = Layout(parents, depths)
                    total = history + count
                    blocks = (total + 127) // 128
                    table = torch.arange(blocks - 1, -1, -1, device=device, dtype=torch.int32)
                    k = torch.rand((blocks, 128, 8, 128), device=device, dtype=torch.bfloat16) - .5
                    v = torch.rand_like(k) - .5
                    if history in (127, 129, 4096):
                        backing = torch.empty((blocks, 2, 128, 8, 128), device=device, dtype=k.dtype)
                        backing[:, 0].copy_(k)
                        backing[:, 1].copy_(v)
                        k, v = backing[:, 0], backing[:, 1]
                    q = torch.rand((count, 32, 128), device=device, dtype=torch.bfloat16) - .5
                    kernel.prepare(tree, history, table)
                    actual = kernel(q, k, v, 128 ** -.5).clone()
                    logical = torch.arange(total, device=device)
                    slots = table[logical // 128].long() * 128 + logical % 128
                    keys, values = ops.read_slots(k, slots).float(), ops.read_slots(v, slots).float()
                    expected = ops.incremental_attention(
                        q.float(), keys[history:], values[history:],
                        keys[:history], values[:history],
                        torch.tensor(tree.visible(), device=device), 128 ** -.5)
                    torch.npu.synchronize()
                    self.assertTrue(torch.isfinite(actual).all().item())
                    rel = ((actual.float() - expected).norm() / expected.norm()).item()
                    self.assertLess(rel, 5e-3, f"relative L2={rel}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--library")
    parser.add_argument("--max-queries", type=int, choices=(32, 64), default=32)
    args, remaining = parser.parse_known_args()
    DeviceTests.library = args.library
    DeviceTests.max_queries = args.max_queries
    unittest.main(argv=[sys.argv[0], *remaining])
