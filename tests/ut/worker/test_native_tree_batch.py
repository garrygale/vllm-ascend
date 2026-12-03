# SPDX-License-Identifier: Apache-2.0
"""Multi-request routing and mixed-prefill commit regression tests (CPU)."""
import ast
import sys
import unittest
from types import SimpleNamespace as NS, ModuleType
from contextlib import contextmanager

import numpy as np
import test_native_tree_device as device
import test_native_tree_top20 as top20
from test_native_tree_catlass import Config, config


@contextmanager
def replace_module(name, module):
    """Restore only the overridden entry, preserving imports and native registrations."""
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class Tensor(device.T):
    def bool(self): return self.to(np.bool_)
    def clone(self): return self.copy().view(Tensor)
    def to(self, dtype): return tensor(np.asarray(self).astype(dtype))
    def all(self): return tensor(np.asarray(self).all())


def tensor(x): return np.asarray(x).view(Tensor)


class Torch(device.Torch):
    int32 = np.int32
    @staticmethod
    def zeros(shape, dtype=np.float32, **kw): return tensor(np.zeros(shape, dtype=dtype))
    @staticmethod
    def full(shape, value, dtype=np.float32, **kw): return tensor(np.full(shape, value, dtype=dtype))
    @staticmethod
    def cat(xs, dim=0): return tensor(np.concatenate(xs, axis=dim))
    @staticmethod
    def index_select(x, dim, ids): return tensor(np.take(x, ids, axis=dim))
    @staticmethod
    def isfinite(x): return tensor(np.isfinite(x))


class BatchTests(unittest.TestCase):
    def test_module_override_preserves_new_imports_and_restores_on_error(self):
        name = '_tree_test_override'
        imported_name = '_tree_test_late_import'
        original = ModuleType(name)
        replacement = ModuleType(name)
        imported = ModuleType(imported_name)
        self.assertNotIn(name, sys.modules)
        self.assertNotIn(imported_name, sys.modules)
        try:
            for existing in (False, True):
                if existing:
                    sys.modules[name] = original
                for fail in (False, True):
                    try:
                        with replace_module(name, replacement):
                            self.assertIs(sys.modules[name], replacement)
                            sys.modules[imported_name] = imported
                            if fail:
                                raise RuntimeError('test unwind')
                    except RuntimeError as exc:
                        self.assertEqual(str(exc), 'test unwind')
                    self.assertIs(sys.modules[imported_name], imported)
                    if existing:
                        self.assertIs(sys.modules[name], original)
                    else:
                        self.assertNotIn(name, sys.modules)
                    sys.modules.pop(imported_name)
        finally:
            sys.modules.pop(name, None)
            sys.modules.pop(imported_name, None)

    def test_admission_allows_multi_request_eager(self):
        settings = Config(attention_backend="catlass_a2", catlass_library="/tmp/lib.so")
        for size in (2, 4, 8):
            cfg = config(); cfg.scheduler_config.max_num_seqs = size
            settings.validate_catlass(cfg)
            cfg.speculative_config.enforce_eager = True
            settings.validate_catlass(cfg)
            cfg.scheduler_config.async_scheduling = True
            with self.assertRaises(ValueError): settings.validate_catlass(cfg)

    def test_publication_owns_rows_across_reordering_and_idle_requests(self):
        obj, hidden = top20.make_sampler()
        obj._device_tree = True; obj.max_num_reqs = 2
        obj._tree_metadata = top20.tensor(np.arange(2*15*4).reshape(2,15,4))
        class Layout:
            device_tree = True
            def __init__(self, meta):
                self.metadata = meta; self.tokens = meta[:,0]; self.parents = meta[:,1]
            def truncate(self, count): return Layout(self.metadata[:count])
        obj._device_layout_type = Layout
        obj.simulate_replay = True
        obj.propose(obj.input_batch,None,None,hidden,None,None,None,None,None,None,None)
        before = obj.request_trees.get("b",15).metadata.copy()
        obj._tree_metadata[:] = -5
        # Only a is scheduled next; b must keep its prior proposal.
        batch = NS(num_reqs=1, idx_mapping_np=[4], req_ids=["a"])
        obj.propose(batch,None,None,hidden,None,None,None,None,None,None,None)
        np.testing.assert_array_equal(obj.request_trees.get("b",15).metadata,before)
        self.assertTrue((obj.request_trees.get("a",15).metadata == -5).all())
        obj.request_trees.remove(1)
        with self.assertRaises(ValueError): obj.request_trees.get("b",1)

    def test_mixed_batch_walk_commit_offsets_and_feature_aliases(self):
        source = ast.parse((device.ROOT/'tree_runtime.py').read_text())
        source.body = [x for x in source.body if isinstance(x,ast.ClassDef) and x.name=='NativeTreeRuntime']
        env = dict(torch=Torch, SamplerOutput=lambda **kw:NS(**kw))
        exec(compile(source,'<runtime>','exec'),env)
        runtime = object.__new__(env['NativeTreeRuntime'])
        # Two disjoint trees separated by an incomplete prefill; last row completes prefill.
        a = NS(parents=tensor([-1,-1]),depths=tensor([1,1]),metadata=tensor([[10,-1,1,3],[11,-1,1,5]]))
        b = NS(parents=tensor([-1,0]),depths=tensor([1,2]),metadata=tensor([[20,-1,1,3],[21,0,2,7]]))
        empty = NS(parents=())
        runtime.rows = [(0,3,4,a),(3,5,0,empty),(5,8,8,b),(8,10,0,empty)]
        ids = tensor([9,10,11,30,31,19,20,21,40,41])
        hidden = tensor(np.arange(20).reshape(10,2)); original = hidden.copy()
        runtime.aux_hidden_states = [hidden]  # alias must not be permuted twice
        runtime.linear_positions = tensor(np.arange(10)); runtime.verification_pending = True
        runtime.gdn_commits = []
        cache_a,cache_b = object(),object()
        runtime.attention_commits = [(0,cache_a,None),(2,cache_b,None)]
        runtime.catlass_rows = {0:'a',2:'b'}
        predictions=tensor([11,99,88,77,20,21,66,55])
        runtime.runner=NS(num_speculative_steps=2,sampler=NS(sample=lambda *a,**kw:(predictions,None)))
        batch=NS(cu_num_logits_np=[0,3,4,7,8], expanded_idx_mapping=None,idx_mapping=None,
                 idx_mapping_np=[2,0,3,1],positions=tensor(np.arange(10)),
                 logits_indices=tensor([0,1,2,4,5,6,7,9]),input_ids=ids,prefill_len_np=[4,6,8,2])
        kernel=device.kernels()['_walk_tree']
        def walk(tree,inputs,preds,width,return_status):
            n=len(tree.parents); out=tensor(np.empty((1,width),np.int32))
            path=tensor(np.empty(n+1,np.int64))
            count=tensor(np.empty(1,np.int32)); rejected=count.copy(); status=count.copy()
            kernel(*(device.Ptr(x) for x in (tree.metadata,inputs,preds,out,path,count,rejected,status)),n,width,4)
            return out,path,count,rejected,status
        commits=[]
        module=ModuleType('test_device_import')
        module.walk_tree=walk
        module.compact_device_caches=lambda backend,caches,path,count:commits.append((backend,caches,path[:int(count[0])].tolist()))
        with replace_module('vllm_ascend.worker.v2.spec_decode.tree_device', module):
            result,counts,rejected=runtime._sample_device_batch(hidden,tensor(np.zeros((8,100))),batch)
        self.assertEqual(counts.tolist(),[2,0,3,1])
        self.assertEqual(rejected.tolist(),[1,0,0,0])
        self.assertEqual(result.sampled_token_ids.tolist(),[[11,88,-1],[-1,-1,-1],[20,21,66],[55,-1,-1]])
        self.assertEqual(commits,[('a',[cache_a],[0,2]),('b',[cache_b],[0,1,2])])
        np.testing.assert_array_equal(hidden[:2],original[[0,2]])
        np.testing.assert_array_equal(hidden[3:],original[3:])
        self.assertEqual(ids[:2].tolist(),[9,11])
        self.assertTrue(runtime.pending_checks[1])
        self.assertFalse(runtime.verification_pending)


class NPUTests(unittest.TestCase):
    device = 'cpu'

    def test_real_multi_request_commit(self):
        if not self.device.startswith('npu'):
            self.skipTest('Use --device npu:0 on Ascend')
        import torch
        import torch_npu  # noqa: F401
        import importlib.util
        def load(name, path):
            spec = importlib.util.spec_from_file_location(name,path)
            mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            return mod
        kernels = load('batch_device_kernels',device.ROOT/'tree_device.py')
        catlass = load('batch_catlass',device.ROOT/'tree_catlass.py')
        source=ast.parse((device.ROOT/'tree_runtime.py').read_text())
        source.body=[x for x in source.body if isinstance(x,ast.ClassDef) and x.name=='NativeTreeRuntime']
        env=dict(torch=torch,SamplerOutput=lambda **kw:NS(**kw))
        exec(compile(source,'<runtime>','exec'),env)
        runtime=object.__new__(env['NativeTreeRuntime'])
        dev=self.device
        with torch.inference_mode():
            meta=torch.tensor([[10,-1,1,3],[11,-1,1,5]],device=dev)
            other=torch.tensor([[20,-1,1,3],[21,0,2,7]],device=dev)
            runtime.rows=[(0,3,4,kernels.DeviceTreeLayout(meta)),(3,6,9,kernels.DeviceTreeLayout(other))]
            key=torch.randn(4,128,8,128,device=dev,dtype=torch.bfloat16);value=torch.randn_like(key)
            before_k=key.clone();before_v=value.clone()
            runtime.catlass_rows={}
            slots=[torch.tensor([125,126,127],device=dev),torch.tensor([300,301,302],device=dev)]
            for row in range(2):
                backend=object.__new__(catlass.CatlassTreeAttention)
                backend.addresses_ready=True;backend.address_buffers={1:(None,slots[row])}
                runtime.catlass_rows[row]=backend
            runtime.attention_commits=[(row,(key,value),slots[row]) for row in range(2)]
            runtime.gdn_commits=[];runtime.verification_pending=True;runtime.graph_mode=False
            runtime.logger=NS(info=lambda *args: None)
            h=torch.randn(6,128,device=dev);before_h=h.clone();runtime.aux_hidden_states=[h]
            runtime.linear_positions=torch.arange(6,device=dev)
            predictions=torch.tensor([11,90,88,20,21,77],device=dev)
            runtime.runner=NS(num_speculative_steps=2,sampler=NS(sample=lambda *a,**kw:(predictions,None)))
            batch=NS(cu_num_logits_np=[0,3,6],expanded_idx_mapping=None,idx_mapping=None,idx_mapping_np=[3,1],
                     positions=torch.arange(6,device=dev),logits_indices=torch.arange(6,device=dev),
                     input_ids=torch.tensor([9,10,11,19,20,21],device=dev),prefill_len_np=[4,9])
            print('NPU stage: multi-request eager commit', flush=True)
            with replace_module('vllm_ascend.worker.v2.spec_decode.tree_device', kernels):
                result,counts,rejected=runtime._sample_device_batch(h,torch.zeros(6,100,device=dev),batch)
            torch.npu.synchronize()
            self.assertEqual(counts.cpu().tolist(),[2,3])
            self.assertEqual(result.sampled_token_ids.cpu().tolist(),[[11,88,-1],[20,21,77]])
            expected_k=before_k.clone();expected_v=before_v.clone()
            expected_k.view(-1,1024)[126].copy_(before_k.view(-1,1024)[127])
            expected_v.view(-1,1024)[126].copy_(before_v.view(-1,1024)[127])
            torch.testing.assert_close(key,expected_k);torch.testing.assert_close(value,expected_v)
            torch.testing.assert_close(h[1],before_h[2]);torch.testing.assert_close(h[3:],before_h[3:])
            self.assertTrue(runtime.pending_checks[1].cpu().item())
            print('NPU stage: multi-request commit graph capture/replay', flush=True)
            # Real captured commit replay, including changed acceptance on identical storage.
            for chosen in (11, 10, 11):
                runtime.graph_mode=True
                key.copy_(before_k);value.copy_(before_v);h.copy_(before_h)
                batch.input_ids.copy_(torch.tensor([9,10,11,19,20,21],device=dev))
                predictions[0]=chosen
                runtime.attention_commits=[(row,(key,value),slots[row]) for row in range(2)]
                with replace_module('vllm_ascend.worker.v2.spec_decode.tree_device', kernels):
                    result,counts,rejected=runtime._sample_device_batch(h,torch.zeros(6,100,device=dev),batch)
                torch.npu.synchronize()
                self.assertEqual(counts.cpu().tolist(),[2,3])
                expected=before_k.clone();expected_value=before_v.clone()
                source=127 if chosen==11 else 126
                expected.view(-1,1024)[126].copy_(before_k.view(-1,1024)[source])
                expected_value.view(-1,1024)[126].copy_(before_v.view(-1,1024)[source])
                torch.testing.assert_close(key,expected);torch.testing.assert_close(value,expected_value)
                torch.testing.assert_close(h[1],before_h[2 if chosen==11 else 1])
                torch.testing.assert_close(h[3:],before_h[3:])



if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device',default='cpu')
    args,remaining=parser.parse_known_args()
    NPUTests.device=args.device
    unittest.main(argv=[sys.argv[0],*remaining])
