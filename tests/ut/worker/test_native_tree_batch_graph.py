# SPDX-License-Identifier: Apache-2.0
"""Arithmetic parity for vector queues and batched kernel offsets; no NPU emulation claim."""
import ast
import unittest
from types import SimpleNamespace as NS
import numpy as np
import test_native_tree_device as old


class T(old.T):
    def fill_(self, value): self.fill(value); return self
    def index_select(self, dim, indices): return tensor(np.take(np.asarray(self), indices, axis=dim))
    def to(self, dtype): return tensor(np.asarray(self).astype(dtype))
    def all(self, dim=None): return tensor(np.asarray(self).all(axis=dim))
    def amax(self, dim=None, keepdim=False): return tensor(np.asarray(self).max(axis=dim,keepdims=keepdim))
    def amin(self, dim=None, keepdim=False): return tensor(np.asarray(self).min(axis=dim,keepdims=keepdim))
    def argmax(self, dim=None, keepdim=False):
        out=np.asarray(self).argmax(axis=dim)
        return tensor(np.expand_dims(out,dim) if keepdim else out)
    def gather(self, dim, ids): return tensor(np.take_along_axis(np.asarray(self),ids,axis=dim))
    def expand(self,*shape): return tensor(np.broadcast_to(self,tuple(a if b==-1 else b for a,b in zip(self.shape,shape))))
    def clamp(self,min=None,max=None): return tensor(np.clip(np.asarray(self),min,max))


def tensor(x): return np.asarray(x).view(T)


class Torch(old.Torch):
    @staticmethod
    def arange(n, **kw): return tensor(np.arange(n))
    @staticmethod
    def ones(shape,dtype=np.float32,**kw): return tensor(np.ones(shape,dtype=dtype))
    @staticmethod
    def zeros(shape,dtype=np.float32,**kw): return tensor(np.zeros(shape,dtype=dtype))
    @staticmethod
    def zeros_like(x): return tensor(np.zeros_like(np.asarray(x)))
    @staticmethod
    def ones_like(x): return tensor(np.ones_like(np.asarray(x)))
    @staticmethod
    def isfinite(x): return tensor(np.isfinite(x))
    @staticmethod
    def where(c,a,b): return tensor(np.where(c,a,b))
    @staticmethod
    def cat(xs,dim=0): return tensor(np.concatenate(xs,axis=dim))


class Tests(unittest.TestCase):
    def test_vector_queues_match_independent_builders(self):
        source=ast.parse((old.ROOT/'tree_device.py').read_text())
        source.body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='build_position_tree_batch']
        env={'torch':Torch};exec(compile(source,'<batch builder>','exec'),env)
        build_single = old.tensor_builder()
        rng=np.random.default_rng(25)
        for batch in (2,3,4):
            for depth,n in ((7,7),(7,15),(12,31),(15,15)):
                for ties in (False,True):
                    values=np.sort(rng.normal(size=(batch,depth,20)),axis=-1)[:,:,::-1].copy()
                    if ties: values[:]=0
                    ids=np.arange(batch*depth*20).reshape(batch,depth,20)
                    norm=np.log(np.exp(values).sum(axis=-1))+1
                    packed=tensor(np.stack((ids,values,np.broadcast_to(norm[:,:,None],values.shape)),axis=-1).astype(np.float32))
                    meta=tensor(np.empty((batch,n,4),np.int64));tokens=tensor(np.empty((batch,n),np.int32));status=tensor(np.empty(batch,np.int32))
                    env['build_position_tree_batch'](packed,meta,tokens,status)
                    for row in range(batch):
                        expected=np.empty((n,4),np.int64);out=np.empty(n,np.int32);ok=np.empty(1,np.int32)
                        build_single(old.tensor(packed[row:row + 1]), old.tensor(expected),
                                     old.tensor(out), old.tensor(ok))
                        np.testing.assert_array_equal(meta[row],expected)
                        np.testing.assert_array_equal(tokens[row],out)
                    np.testing.assert_array_equal(status,1)

    def test_dispatch_never_replays_padding_requests(self):
        source=ast.parse((old.ROOT/'tree_aclgraph.py').read_text())
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef)]
        class Base:
            def dispatch(self, requests, tokens, *args, **kwargs):
                return NS(num_reqs=4,num_tokens=64,cg_mode='FULL')
        env=dict(ModelAclGraphManager=Base,CUDAGraphMode=NS(NONE='NONE'),
                 BatchExecutionDescriptor=lambda mode,tokens,requests,**kw:NS(cg_mode=mode,num_tokens=tokens,num_reqs=requests))
        exec(compile(source,'<dispatch>','exec'),env)
        manager=object.__new__(env['TreeAclGraphManager'])
        manager.model_runner=NS(tree_graph_dummy=False);manager.decode_query_len=16
        self.assertEqual(manager.dispatch(4,64,16,0).cg_mode,'FULL')
        self.assertEqual(manager.dispatch(3,48,16,0).cg_mode,'NONE')
        self.assertEqual(manager.dispatch(4,63,None,0).cg_mode,'NONE')

    def test_replay_rebuilds_each_rows_commit_slots(self):
        source=ast.parse((old.ROOT/'tree_runtime.py').read_text())
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef)]
        env={};exec(compile(source,'<runtime>','exec'),env)
        runtime=object.__new__(env['NativeTreeRuntime'])
        runtime.runner=NS(num_speculative_steps=2);runtime.active=True
        tree=NS(parents=(-1,0))
        runtime.rows=[(0,3,100,tree),(3,6,200,tree)]
        runtime.graph_slots=np.array([11,12,13,25,26,27]);runtime.graph_caches={1:'layer'}
        for shift in (0,128):
            runtime.graph_slots[:]+=shift
            runtime.prepare_graph_replay(6)
            self.assertEqual([row for row,_,_ in runtime.attention_commits],[0,1])
            for row,_,slots in runtime.attention_commits:
                np.testing.assert_array_equal(slots,runtime.graph_slots[row*3:(row+1)*3])
        runtime.rows[1]=(3,5,200,NS(parents=(-1,)))
        with self.assertRaises(RuntimeError):runtime.prepare_graph_replay(6)

    def test_uniform_mask_kernel_uses_independent_request_planes(self):
        kernel = old.kernels()['_tree_mask']
        # Same width and packed order, different branch visibility.
        meta = np.array([[[10,-1,1,3],[11,-1,1,5]],
                         [[20,-1,1,3],[21,0,2,7]]], dtype=np.int64)
        mask = np.full((2,8,8), -1, dtype=np.int32)
        try:
            for row in range(2):
                old.TL.pid = row
                kernel(old.Ptr(meta), old.Ptr(mask), 2, 8, 4, True)
        finally:
            old.TL.pid = 0
        np.testing.assert_array_equal(mask[0,:3,:3], [[0,1,1],[0,0,1],[0,1,0]])
        np.testing.assert_array_equal(mask[1,:3,:3], [[0,1,1],[0,0,1],[0,0,0]])
        np.testing.assert_array_equal(mask[:,3:,:], -1)

    def test_batch_walk_has_independent_requests(self):
        kernel=old.kernels()['_walk_tree']
        meta=np.array([[[10,-1,1,3],[11,-1,1,5]],[[20,-1,1,3],[21,0,2,7]]])
        ids=np.array([[9,10,11],[19,20,21]])
        predictions=np.array([[11,99,88],[20,21,77]])
        output=np.empty((2,3),np.int32);path=np.empty((2,3),np.int64)
        sampled=np.empty(2,np.int32);rejected=np.empty(2,np.int32);status=np.empty(2,np.int32)
        for row in range(2):
            old.TL.pid=row
            kernel(*(old.Ptr(x) for x in (meta,ids,predictions,output,path,sampled,rejected,status)),2,3,4,True)
        old.TL.pid=0
        np.testing.assert_array_equal(output,[[11,88,-1],[20,21,77]])
        np.testing.assert_array_equal(sampled,[2,3]);np.testing.assert_array_equal(status,1)

    def test_batch_kv_overlap_and_request_isolation(self):
        kernel=old.kernels()['_compact_kv']
        k=np.arange(512*1024).reshape(512,1024).copy();v=k.copy()+500
        expected=k.copy();expected_v=v.copy()
        slots=np.array([[125,126,127],[300,301,302]])
        paths=np.array([[0,2,2],[0,1,2]]);lengths=np.array([2,3],np.int32)
        expected[126]=k[127];expected_v[126]=v[127]
        original=old.TL.program_id
        try:
            for row in range(2):
                for feature in range(8):
                    old.TL.program_id=staticmethod(lambda axis: feature if axis==0 else row)
                    kernel(*(old.Ptr(x) for x in (k,v,slots,paths,lengths)),3,1024,4,128,True)
        finally: old.TL.program_id=staticmethod(original)
        np.testing.assert_array_equal(k,expected);np.testing.assert_array_equal(v,expected_v)


class NPUTests(unittest.TestCase):
    device='cpu'

    def test_vector_builder_capture_replay(self):
        if not self.device.startswith('npu'):
            self.skipTest('Use --device npu:0 on Ascend')
        import importlib.util
        import torch
        import torch_npu  # noqa: F401
        spec=importlib.util.spec_from_file_location('batch_graph_device',old.ROOT/'tree_device.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        dev=self.device
        with torch.inference_mode():
            for batch in (2,3,4):
                d,w,n=7,20,15
                packed=torch.empty(batch,d,w,3,device=dev)
                meta=torch.empty(batch,n,4,device=dev,dtype=torch.int64)
                tokens=torch.empty(batch,n,device=dev,dtype=torch.int32)
                status=torch.empty(batch,device=dev,dtype=torch.int32)
                def update():
                    values=torch.randn(batch,d,w,device=dev).sort(dim=-1,descending=True).values
                    packed[:,:,:,0].copy_(torch.arange(batch*d*w,device=dev).reshape(batch,d,w))
                    packed[:,:,:,1].copy_(values)
                    packed[:,:,:,2].copy_((values.logsumexp(-1)+1)[:,:,None].expand(-1,-1,w))
                def run(): mod.build_position_tree_batch(packed,meta,tokens,status)
                update()
                for _ in range(3):run()
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph):run()
                for _ in range(3):
                    update();graph.replay();torch.npu.synchronize()
                    self.assertEqual(status.cpu().tolist(),[1]*batch)
                    for row in range(batch):
                        expected=torch.empty_like(meta[row]);ids=torch.empty_like(tokens[row]);ok=torch.empty_like(status[:1])
                        mod.build_position_tree_tensor(packed[row:row+1],expected,ids,ok)
                        torch.testing.assert_close(meta[row],expected)
                        torch.testing.assert_close(tokens[row],ids)


if __name__=='__main__':
    import argparse
    import sys
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device',default='cpu')
    args,remaining=parser.parse_known_args()
    NPUTests.device=args.device
    unittest.main(argv=[sys.argv[0],*remaining])
