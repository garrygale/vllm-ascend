# SPDX-License-Identifier: Apache-2.0
"""Anybs bridge metadata contracts and optional real NPU numerical/graph parity."""
import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from test_native_tree_catlass import Layout

ROOT=Path(__file__).resolve().parents[3]/'vllm_ascend/worker/v2/spec_decode'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


class T(np.ndarray):
    device='cpu'
    def copy_(self,x,**kw):self[...] = x;return self
    def zero_(self):self[...] = 0;return self
    def numel(self):return self.size
    def data_ptr(self):return self
    def view(self,*shape):return self.reshape(*shape)


def tensor(x,dtype=None,**kw):return np.asarray(x,dtype=dtype).view(T)


class HostTests(unittest.TestCase):
    def test_split_tables_repack_each_row_and_keep_full_tree_in_tail(self):
        source = ast.parse((ROOT / 'tree_catlass.py').read_text())
        source.body = [n for n in source.body if isinstance(n, ast.ClassDef)]
        env = {'torch': NS(tensor=tensor, int64=np.int64, empty_like=lambda x: tensor(np.empty_like(x)))}
        exec(compile(source, '<bridge>', 'exec'), env)
        obj = object.__new__(env['CatlassSplitKVAttention'])
        obj.slice_cores = 10
        obj.q_cpu = tensor([2, 6, 12, 12], np.int64)
        obj.slice_len = [tensor([0]*4), tensor([0]*4)]
        obj.tiling_cpu = tensor([0])
        obj.slice_tiling = [tensor([0]), tensor([0])]
        obj.table = tensor(np.zeros(64, np.int32))
        obj.slice_tables = {}
        masked = []
        obj.lib = NS(tree_a2_slice_tiling=lambda *args: masked.append(args[-1]) or 0)
        for bases, cut in (([1, 127, 129, 511], 0), ([512, 636, 310, 733], 128)):
            totals = [q + b for q, b in zip(obj.q_cpu, bases)]
            blocks = (max(totals) + 127) // 128
            table = tensor(np.arange(4 * blocks, dtype=np.int32).reshape(4, blocks) * 2)
            obj.batch_tables = {2: table.reshape(-1)}
            obj._prepare_batch_tiling(obj.q_cpu, totals, blocks, [2])
            self.assertEqual(masked[-2:], [int(not cut), 1])
            for part, lens in enumerate(([cut]*4 if cut else totals, [k-cut for k in totals])):
                np.testing.assert_array_equal(obj.slice_len[part], lens)
                offset = part * cut // 128
                width = (max(lens) + 127) // 128
                np.testing.assert_array_equal(obj.slice_tables[part,2][:4*width].reshape(4,width),
                                              table[:,offset:offset+width])

    def test_packed_tables_independent_masks_and_dynamic_stride(self):
        source=ast.parse((ROOT/'tree_catlass.py').read_text())
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef)]
        api=NS(Tensor=T,int32=np.dtype('int32'),int64=np.int64,bool=np.bool_,tensor=tensor,
               empty_like=lambda x:tensor(np.empty_like(x)),npu=NS(is_current_stream_capturing=lambda:False),
               mul=lambda x,factor,out:out.copy_(x*factor))
        env={'torch':api};exec(compile(source,'<bridge>','exec'),env)
        obj=object.__new__(env['CatlassBatchTreeAttention'])
        obj.max_requests=4;obj.max_blocks=8;obj.device='cpu';obj.cores=20
        obj.q_cpu=tensor(np.zeros(4,np.int64));obj.kv_cpu=tensor(np.zeros(4,np.int64))
        obj.q_len=obj.q_cpu.copy();obj.kv_len=obj.kv_cpu.copy()
        obj.mask=tensor(np.zeros((4,32,32),np.bool_))
        obj.table=tensor(np.zeros(32,np.int32));obj.batch_tables={}
        obj.tiling_cpu=tensor([0]);obj.tiling=tensor([0])
        calls=[]
        obj.lib=NS(tree_a2_batch_tiling=lambda dst,cores,b,q,kv,blocks:(calls.append((b,q[:b].copy(),kv[:b].copy(),blocks)) or 0))
        cache=NS(shape=(8,128,8,128),stride=lambda:(2*128*1024,1024,128,1))
        star=Layout((-1,-1),(1,1));chain=Layout((-1,0,1),(1,2,3))
        for base in (126,255,1):
            rows=[(0,3,125,star),(3,7,base,chain)]
            tables=[tensor([7,6,5,4],np.int32),tensor([2,3,1,0],np.int32)]
            obj.prepare_batch(rows,tables,[(cache,cache)])
            b,q,kv,blocks=calls[-1]
            self.assertEqual(b,2);self.assertEqual(obj.count,7)
            np.testing.assert_array_equal(q,[3,4]);np.testing.assert_array_equal(kv,[128,base+4])
            packed=obj.batch_tables[2][:b*blocks].reshape(b,blocks)
            for row,total in enumerate(kv):
                used=(int(total)+127)//128
                np.testing.assert_array_equal(packed[row,:used],tables[row][:used]*2)
            np.testing.assert_array_equal(obj.mask[0,:3,:3],~np.array(star.visible()))
            np.testing.assert_array_equal(obj.mask[1,:4,:4],~np.array(chain.visible()))
        self.assertEqual(len(calls),3)

    def test_runtime_uses_one_batch_fa_and_one_scatter(self):
        source=ast.parse((ROOT/'tree_runtime.py').read_text())
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef)]
        env={};exec(compile(source,'<runtime>','exec'),env)
        runtime=object.__new__(env['NativeTreeRuntime'])
        class Tensor(T):
            def reshape_as(self,x):return self.reshape(x.shape)
        def t(x):return np.asarray(x).view(Tensor)
        runtime._check_eager_partition=lambda:None
        runtime.rows=[(0,3,127,None),(3,7,255,None)]
        runtime.graph_mode=True;runtime.capture_preparing=False
        runtime.graph_slots=t(np.arange(7));runtime.batch_write_slots={1:runtime.graph_slots}
        runtime.attention_commits=[]
        calls=[]
        runtime.catlass=NS(_page_stride_multiplier=lambda k:1,write_cache=lambda *a,**kw:calls.append('scatter'))
        def fa(q,*args):calls.append('FA');return t(np.ones(q.shape))
        runtime.catlass_batch=fa
        for uniform in (False, True):
            runtime.uniform_batch_metadata = object() if uniform else None
            runtime.catlass_rows = {} if uniform else {0:object(),1:object()}
            runtime.rows = [(0,3,127,None),(3,6 if uniform else 7,255,None)]
            count = runtime.rows[-1][1]
            calls.clear()
            runtime.attention_commits.clear()
            q=t(np.zeros((count,32,128)));out=t(np.zeros_like(q))
            runtime.attention(0,NS(num_heads=32,num_kv_heads=8,head_size=128,scale=128**-.5),
                              q,t(np.zeros((count,8,128))),t(np.zeros((count,8,128))),('k','v'),out)
            self.assertEqual(calls,['scatter','FA'])
            self.assertEqual([row for row,_,_ in runtime.attention_commits],[0,1])
            np.testing.assert_array_equal(out,1)



class NPUTests(unittest.TestCase):
    library=None
    def test_anybs_independent_masks_packed_queries_and_graph(self):
        self.check_backend(False)

    def test_splitkv2_packed_queries_and_graph(self):
        self.check_backend(True)

    def check_backend(self, split):
        if not self.library:self.skipTest('Pass --library on Ascend with TASK_QUEUE_ENABLE=0')
        import torch
        import torch_npu  # noqa: F401
        bridge=load('anybs_bridge',ROOT/'tree_catlass.py')
        ops=load('anybs_reference',ROOT/'tree_ops.py')
        dev=torch.device('npu:0');torch.npu.set_device(dev)
        backend = bridge.CatlassSplitKVAttention if split else bridge.CatlassBatchTreeAttention
        kernel=backend(self.library,dev,4,1024,graph_mode=True)
        batch_kernel = kernel
        single_kernel = bridge.CatlassSingleSplitKVAttention(self.library,dev,graph_mode=True,max_model_len=1024) if split else None
        backing=torch.randn(32,2,128,8,128,device=dev,dtype=torch.bfloat16)*.2
        k,v=backing[:,0],backing[:,1]
        def prepare(counts,variant):
            rows=[];tables=[];start=0
            for row,count in enumerate(counts):
                chain=(row+variant)%2==0
                tree=Layout(tuple(range(-1,count-2)),tuple(range(1,count))) if chain else Layout((-1,)*(count-1),(1,)*(count-1))
                base=(1,127,129,511)[(row+variant)%4]
                if split and variant % 2:
                    base += 384
                table=torch.randperm(8,device=dev,dtype=torch.int32)+row*8
                rows.append((start,start+count,base,tree));tables.append(table);start+=count
            if len(counts) == 1:
                if split:
                    kernel.prepare(rows[0][3], rows[0][2], tables[0])
                    kernel.prepare_addresses([(k, v)], torch.arange(start, device=dev))
                else:
                    kernel.prepare_batch(rows, tables, [(k, v)])
            else:
                metadata = torch.zeros((sum(counts) - len(rows), 4), dtype=torch.int64, device=dev)
                for row, (start, end, _, tree) in enumerate(rows):
                    bits = [sum(1 << col for col, ok in enumerate(mask_row) if ok)
                            for mask_row in tree.visible()[1:]]
                    metadata[start - row:end - row - 1, 3].copy_(torch.tensor(bits, device=dev))
                if len(set(counts)) == 1:
                    uniform = metadata.view(len(rows), counts[0] - 1, 4)
                    kernel.prepare_batch(rows, torch.stack(tables), [(k, v)], uniform_metadata=uniform)
                else:
                    offsets = torch.tensor([0] + [end for _, end, _, _ in rows],
                                           device=dev, dtype=torch.int32)
                    kernel.prepare_batch(rows, torch.stack(tables), [(k, v)],
                                         ragged_metadata=(metadata, offsets))
            return rows,tables
        def check(q,actual,rows,tables):
            torch.npu.synchronize()
            for row,(start,end,base,tree) in enumerate(rows):
                positions=torch.arange(base+end-start,device=dev)
                slots=tables[row][positions//128].long()*128+positions%128
                keys=ops.read_slots(k,slots).float();values=ops.read_slots(v,slots).float()
                expected=ops.incremental_attention(q[start:end].float(),keys[base:],values[base:],
                    keys[:base],values[:base],torch.tensor(tree.visible(),device=dev),128**-.5)
                error=((actual[start:end].float()-expected).norm()/expected.norm()).item()
                self.assertLess(error,5e-3,(row,error))
        with torch.inference_mode():
            for counts in ((3,), (3, 23), (1, 17, 23), (3, 3, 3, 23), (23, 3, 3, 3),
                           (16, 16, 16, 16), (8, 8), (7, 8, 8), (8, 8, 8), (8, 8, 8, 8),
                           (29, 1, 1, 1), (1, 1, 1, 29), (32,)):
                kernel = single_kernel if split and len(counts) == 1 else batch_kernel
                q=torch.randn(sum(counts),32,128,device=dev,dtype=torch.bfloat16)*.2
                rows,tables=prepare(counts,0)
                actual=kernel(q,k,v,128**-.5).clone();check(q,actual,rows,tables)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph):captured=kernel(q,k,v,128**-.5).clone()
                replay_counts = (counts,) * 3
                if counts == (8, 8):
                    replay_counts = ((3, 13), (15, 1), (1, 15))
                elif counts == (7, 8, 8):
                    replay_counts = ((2, 20, 1), (21, 1, 1), (1, 1, 21))
                elif counts == (8, 8, 8):
                    replay_counts = ((7, 5, 12), (22, 1, 1), (1, 1, 22))
                elif counts == (8, 8, 8, 8):
                    replay_counts = ((2, 6, 12, 12), (29, 1, 1, 1), (1, 1, 1, 29))
                for variant, live_counts in enumerate(replay_counts, start=1):
                    q.copy_(torch.randn_like(q)*.2)
                    rows,tables=prepare(live_counts,variant)
                    graph.replay();check(q,captured,rows,tables)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--library')
    args,remaining=parser.parse_known_args();NPUTests.library=args.library
    unittest.main(argv=[sys.argv[0],*remaining])
