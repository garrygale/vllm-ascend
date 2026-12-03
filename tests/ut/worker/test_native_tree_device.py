# SPDX-License-Identifier: Apache-2.0
"""Execute production Triton kernel bodies with NumPy; optional real NPU replay.

The interpreter checks arithmetic/indexing, not Ascend compilation or ordering.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode"


class T(np.ndarray):
    def to(self, dtype): return tensor(np.asarray(self).astype(dtype))
    def float(self): return self.to(np.float32)
    def long(self): return self.to(np.int64)
    def all(self): return tensor(np.asarray(self).all())
    def max(self): return tensor(np.asarray(self).max())
    def min(self): return tensor(np.asarray(self).min())
    def argmax(self): return tensor(np.asarray(self).argmax())
    def index_select(self, dim, indices): return tensor(np.take(np.asarray(self), indices, axis=dim))
    def clamp(self, min=None, max=None): return tensor(np.clip(np.asarray(self), min, max))
    def numel(self): return self.size
    def copy_(self, source): self[...] = source; return self
    @property
    def device(self): return "cpu"


class Torch:
    int64, float32 = np.int64, np.float32
    @staticmethod
    def arange(n, **kw): return tensor(np.arange(n,dtype=np.int64))
    @staticmethod
    def ones(shape, dtype=np.float32, **kw): return tensor(np.ones(shape,dtype=dtype))
    @staticmethod
    def zeros(shape, dtype=np.float32, **kw): return tensor(np.zeros(shape,dtype=dtype))
    @staticmethod
    def zeros_like(x): return tensor(np.zeros_like(np.asarray(x)))
    @staticmethod
    def ones_like(x): return tensor(np.ones_like(np.asarray(x)))
    @staticmethod
    def isfinite(x): return tensor(np.isfinite(x))
    @staticmethod
    def where(c,a,b): return tensor(np.where(c,a,b))
    @staticmethod
    def cat(xs, dim=0): return tensor(np.concatenate(xs,axis=dim))


def tensor_builder():
    source=ast.parse((ROOT/'tree_device.py').read_text(encoding='utf-8'))
    source.body = [node for node in source.body if isinstance(node, ast.FunctionDef)
                   and node.name in {"build_position_tree_tensor", "construct_tree"}]
    env={'torch':Torch}
    exec(compile(source,'<production tensor builder>','exec'),env)
    return env["construct_tree"]


def tensor(x): return np.asarray(x).view(T)


class Ptr:
    def __init__(self, data, offset=0): self.data, self.offset = data.reshape(-1), offset
    def __add__(self, offset): return Ptr(self.data, self.offset + offset)
    def __sub__(self, offset): return Ptr(self.data, self.offset - offset)


class TL:
    constexpr = None
    static_range = staticmethod(range)
    uint32 = np.uint32
    int1, int32, int64, float32 = np.bool_, np.int32, np.int64, np.float32
    pid = 0
    @staticmethod
    def arange(a, b): return tensor(np.arange(a, b))
    @staticmethod
    def full(shape, value, dtype): return tensor(np.full(shape, value, dtype=dtype))
    @staticmethod
    def where(c, a, b): return tensor(np.where(c, a, b))
    @staticmethod
    def minimum(a, b): return tensor(np.minimum(a, b))
    @staticmethod
    def max(x, axis): return tensor(np.max(np.asarray(x), axis=axis))
    @staticmethod
    def min(x, axis): return tensor(np.min(np.asarray(x), axis=axis))
    @staticmethod
    def sum(x, axis): return tensor(np.sum(x, axis=axis, dtype=x.dtype))
    @staticmethod
    def program_id(axis): return TL.pid
    @staticmethod
    def load(p, mask=True, other=0):
        idx, mask = np.broadcast_arrays(p.offset, mask)
        out = np.full(idx.shape, other, dtype=p.data.dtype)
        out[mask.astype(bool)] = p.data[idx[mask.astype(bool)].astype(np.int64)]
        return tensor(out)
    @staticmethod
    def store(p, value, mask=True):
        idx, value, mask = np.broadcast_arrays(p.offset, value, mask)
        p.data[idx[mask.astype(bool)].astype(np.int64)] = value[mask.astype(bool)]


def kernels():
    source = ast.parse((ROOT / "tree_device.py").read_text(encoding="utf-8"))
    source.body = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name.startswith("_")]
    for fn in source.body: fn.decorator_list = []
    env = {"tl": TL}
    exec(compile(source, "<production device kernels>", "exec"), env)
    return env


def reference():
    spec = importlib.util.spec_from_file_location("position_reference", ROOT / "tree_proposals.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.build_position_tree


class DeviceTreeTests(unittest.TestCase):
    def test_shared_frontier_and_parent_remap_kernels(self):
        funcs = kernels()
        rng = np.random.default_rng(73)
        batch, width, expanded_size, first = 4, 20, 620, 21
        # Match a noncontiguous view into the packed token/logit/normalizer tensor.
        packed = np.arange(batch * 7 * width * 3, dtype=np.float32).reshape(batch, 7, width, 3)
        expanded = rng.integers(-10, 1, (batch, expanded_size)).astype(np.float32)
        order_full = np.argsort(-expanded, axis=1, kind="stable")
        for capacity in (1, 7, 20, 31):
            with self.subTest(capacity=capacity):
                block = 1 << (capacity - 1).bit_length()
                scores = np.empty((batch, capacity), dtype=np.float32)
                tokens = np.empty((batch, capacity), dtype=np.int64)
                parents = np.empty_like(tokens)
                for row in range(batch):
                    TL.pid = row
                    funcs["_emit_shared_tree_frontier"](
                        Ptr(expanded), Ptr(order_full), Ptr(packed, 2 * width * 3),
                        Ptr(scores), Ptr(tokens), Ptr(parents), capacity, width, first,
                        expanded_size, expanded_size, 7 * width * 3, 3, block,
                    )
                restored = np.sort(order_full[:, :capacity], axis=1)
                np.testing.assert_array_equal(scores, np.take_along_axis(expanded, restored, axis=1))
                np.testing.assert_array_equal(tokens, np.take_along_axis(packed[:, 2, :, 0], restored % width, axis=1))
                np.testing.assert_array_equal(parents, first + restored // width)

                counts = np.asarray([0, 1, capacity // 2, capacity], dtype=np.int32)
                pool_parents = np.zeros_like(order_full)
                expected = np.zeros_like(parents)
                for row in range(batch):
                    chosen = order_full[row, :capacity]
                    # Include anchors, selected parents and parents outside the budget.
                    pool_parents[row, chosen[1:]] = chosen[:-1] + 1
                    inverse = {node + 1: rank for rank, node in enumerate(chosen[:counts[row]], 1)}
                    expected[row] = [inverse.get(parent, 0) for parent in pool_parents[row, chosen]]
                    TL.pid = row
                    funcs["_remap_shared_tree_parents"](
                        Ptr(order_full), Ptr(pool_parents), Ptr(counts), Ptr(parents),
                        capacity, expanded_size, expanded_size, block,
                    )
                np.testing.assert_array_equal(parents, expected)
        TL.pid = 0

    def test_catlass_speculator_initializes_for_depth_15(self):
        source = ast.parse((ROOT / "tree_speculator.py").read_text(encoding="utf-8"))
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef))
        cls.body = [node for node in cls.body if getattr(node, "name", None) == "__init__"]

        class Parent:
            def __init__(self, config, device):
                self.draft_model_config = NS(hf_config=NS(block_size=15))
                self.max_num_reqs = 4
                self.num_speculative_steps = 15

        ops = NS(DeviceTreeLayout=object, construct_tree=object(), build_position_tree_batch=object())
        torch = NS(empty=lambda size, **kwargs: np.empty(size),
                   ones=Torch.ones, arange=Torch.arange,
                   int64=np.int64, int32=np.int32)
        env = dict(AscendDominoSpeculator=Parent, torch=torch, init_logger=lambda _: None,
                   RequestTrees=dict)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<tree init>", "exec"), env)
        config = NS(additional_config={"native_tree_config": {"attention_backend": "catlass_a2"}},
                    parallel_config=NS(tensor_parallel_size=1))
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.tree_device": ops}):
            spec = env["AscendDominoTreeSpeculator"](config, "cpu")
        self.assertEqual(spec.num_query_per_req, 15)
        self.assertEqual(spec.candidate_width, 20)
        self.assertEqual(spec._tree_metadata.shape, (4, 15, 4))
        self.assertEqual(spec._anchor_idx.tolist(), [0, 15, 30, 45])

    def test_builder_matches_cpu_budgets_ties_and_replay(self):
        build = tensor_builder()
        rng = np.random.default_rng(24)
        for d, w in ((1, 20), (3, 3), (7, 20), (7, 1), (8, 20), (12, 20), (15, 20), (31, 1)):
            for tied in (False, True):
                values = np.zeros((d, w), dtype=np.float32) if tied else np.sort(rng.normal(size=(d, w)).astype(np.float32), axis=-1)[:, ::-1]
                norm = np.log(np.exp(values).sum(axis=-1)).astype(np.float32) + 1
                ids = np.arange(d*w).reshape(d,w) + 100
                packed = np.stack((ids, values, np.broadcast_to(norm[:,None], (d,w))),axis=-1).astype(np.float32)
                for budget in (2, min(8, d*w+1), min(32,d*w+1)):
                    n = budget - 1
                    meta = np.zeros((n,4), dtype=np.int64); tok = np.zeros(n,np.int32); status = np.zeros(1,np.int32)
                    for delta in (0, 1000):
                        changed = packed.copy(); changed[:,:,0] += delta
                        build(tensor(changed[None]), tensor(meta), tensor(tok), tensor(status))
                        expected = reference()(changed.tolist(),budget)
                        self.assertEqual(status.tolist(),[1])
                        self.assertEqual(tok.tolist(),[x['token_id'] for x in expected])
                        self.assertEqual(meta[:,1].tolist(),[x['parent_id']-1 for x in expected])
                        self.assertEqual(meta[:,2].tolist(),[x['depth'] for x in expected])
                        for i in range(n):
                            par = meta[i,1]
                            self.assertEqual(meta[i,3],(1 if par == -1 else meta[par,3]) | (1 << (i+1)))

    def test_builder_has_no_host_data_read_or_custom_jit(self):
        source=ast.parse((ROOT/'tree_device.py').read_text(encoding='utf-8'))
        build=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='build_position_tree_tensor')
        self.assertFalse(build.decorator_list)
        for call in (n for n in ast.walk(build) if isinstance(n,ast.Call)):
            if isinstance(call.func,ast.Attribute):
                self.assertNotIn(call.func.attr,('item','cpu','tolist','numpy','sort','argsort'))
        construct=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='construct_tree')
        self.assertIn('build_position_tree_tensor',ast.unparse(construct))
        self.assertNotIn('_build_position_tree[',ast.unparse(construct))

    def test_nonfinite_candidate_sets_status_without_invalid_access(self):
        fn=tensor_builder()
        packed=np.zeros((3,20,3),np.float32)
        packed[:,:,0]=np.arange(20)
        packed[:,:,2]=4.
        for invalid in (np.nan,np.inf,-np.inf):
            changed=packed.copy();changed[0,:,1]=invalid
            status=np.zeros(1,np.int32);meta=np.zeros((15,4),np.int64);tokens=np.zeros(15,np.int32)
            with np.errstate(invalid='ignore'):
                fn(tensor(changed[None]), tensor(meta), tensor(tokens), tensor(status))
            self.assertEqual(status.tolist(),[0])

    def test_mask_and_walk_all_paths_and_truncation(self):
        ks=kernels()
        # root -> A/B; A -> C, B -> D. Leaves choose a bonus token.
        original=np.array([[10,-1,1,3],[20,-1,1,5],[30,0,2,11],[40,1,2,21]],np.int64)
        for n in range(1,5):
            meta=original[:n].copy(); c=1 << n.bit_length()
            mask=np.ones((8,8),np.float32)
            ks['_tree_mask'](Ptr(meta),Ptr(mask),n,8,c)
            for i in range(n+1):
                bits=1 if i==0 else meta[i-1,3]
                self.assertEqual(mask[i,:n+1].tolist(),[float(not(bits & (1<<j))) for j in range(n+1)])
            for pred in ([99,30,40,88,77],[10,30,40,88,77],[20,30,40,88,77]):
                inputs=np.r_[7,meta[:,0]].astype(np.int32); predictions=np.array(pred[:n+1],np.int32)
                out=np.zeros(5,np.int32); path=np.zeros(n+1,np.int64); sampled=np.zeros(1,np.int32); rejected=sampled.copy();status=sampled.copy()
                ks['_walk_tree'](Ptr(meta),Ptr(inputs),Ptr(predictions),Ptr(out),Ptr(path),Ptr(sampled),Ptr(rejected),Ptr(status),n,5,8)
                terminal=0; accepted=[]; tokens=[]
                while True:
                    token=predictions[terminal];tokens.append(int(token))
                    children=[i+1 for i in range(n) if meta[i,1]+1==terminal and meta[i,0]==token]
                    if not children:break
                    terminal=children[0];accepted.append(terminal)
                self.assertEqual(out.tolist(),tokens+[-1]*(5-len(tokens)))
                self.assertEqual(path[:len(tokens)].tolist(),[0]+accepted)
                self.assertEqual(sampled.tolist(),[len(tokens)])
                self.assertEqual(rejected.tolist(),[n-len(accepted)])
                self.assertEqual(status.tolist(),[1])

    def test_b64_builder_masks_and_acceptance_through_bit63(self):
        depth, width = 15, 20
        values = -np.broadcast_to(np.arange(width, dtype=np.float32), (depth, width))
        ids = np.arange(depth * width, dtype=np.float32).reshape(depth, width) + 100
        packed = tensor(np.stack((ids, values, np.ones_like(values)), axis=-1)[None])
        meta = tensor(np.zeros((63, 4), dtype=np.int64))
        tokens = tensor(np.zeros(63, dtype=np.int32))
        status = tensor(np.zeros(1, dtype=np.int32))
        tensor_builder()(packed, meta, tokens, status)
        expected = reference()(packed[0].tolist(), 64)
        self.assertEqual(status.tolist(), [1])
        self.assertEqual(tokens.tolist(), [node["token_id"] for node in expected])
        self.assertLess(meta[-1, 3], 0)

        mask = np.ones((64, 68), dtype=np.float32)
        ops = kernels()
        ops["_wide_tree_mask"](Ptr(meta.view(np.int32)), Ptr(mask), 63, 68)
        for slot, (_, parent, _, _) in enumerate(meta, 1):
            visible = mask[parent + 1].copy()
            visible[slot] = 0
            np.testing.assert_array_equal(mask[slot], visible)
        self.assertEqual(mask[0, 0], 0)
        self.assertTrue(mask[0, 1:].all())

        path_to_leaf = [63]
        while path_to_leaf[-1] > 0:
            path_to_leaf.append(int(meta[path_to_leaf[-1] - 1, 1]) + 1)
        path_to_leaf.reverse()
        inputs = np.r_[3, tokens].astype(np.int32)
        predictions = np.full(64, 99, dtype=np.int32)
        predictions[path_to_leaf[:-1]] = inputs[path_to_leaf[1:]]
        outputs = np.empty(64, dtype=np.int32)
        path = np.empty(64, dtype=np.int64)
        sampled = np.empty(1, dtype=np.int32)
        rejected = np.empty_like(sampled)
        ops["_walk_tree"](Ptr(meta), Ptr(inputs), Ptr(predictions), Ptr(outputs),
                          Ptr(path), Ptr(sampled), Ptr(rejected), Ptr(status), 63, 64, 64)
        self.assertEqual(status.tolist(), [1])
        self.assertEqual(sampled.tolist(), [len(path_to_leaf)])
        self.assertEqual(path[:sampled[0]].tolist(), path_to_leaf)

    def test_visibility_preserves_bit31(self):
        meta=np.array([[i+1,i-1,i+1,(1<<(i+2))-1] for i in range(31)],np.int64)
        mask=np.ones((32,32),np.float32)
        kernels()['_tree_mask'](Ptr(meta),Ptr(mask),31,32,32)
        np.testing.assert_array_equal(mask,1-np.tri(32,dtype=np.float32))

    def test_commit_overlapping_slots_stride_and_identity(self):
        kernel=kernels()['_compact_kv']
        for path,length in [([0,2,4,3,4],3),([0,1,2,3,4],5),([0,4,2,3,4],2)]:
            for factor in (1,2):
                slots=np.array([127,128*factor,128*factor+1,128*factor+2,128*factor+3],np.int64)
                cache=np.arange((slots[-1]+1)*1024,dtype=np.float32).reshape(-1,1024)
                original=cache.copy();expected=cache.copy()
                values=cache.copy()*-2;expected_values=values.copy()
                expected[slots[:length]]=original[slots[np.array(path[:length])]]
                expected_values[slots[:length]]=values[slots[np.array(path[:length])]]
                for pid in range(8):
                    TL.pid=pid
                    kernel(Ptr(cache),Ptr(values),Ptr(slots),Ptr(np.array(path,np.int64)),Ptr(np.array([length],np.int32)),5,1024,8,128)
                np.testing.assert_array_equal(cache,expected)
                np.testing.assert_array_equal(values,expected_values)


class NPUReplayTests(unittest.TestCase):
    device = "cpu"
    budget = 16

    def test_gru_topk_tree_capture_replay_and_commit(self):
        if not self.device.startswith("npu"):
            self.skipTest("Use --device npu:0 on Ascend")
        import torch
        import torch_npu  # noqa: F401
        # Import kernels by file so tests do not require importing worker/model classes.
        spec = importlib.util.spec_from_file_location("npu_tree_kernels", ROOT / "tree_device.py")
        mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        gru_path = ROOT.parents[2] / "ops/triton/spec_decode/domino_gru.py"
        spec = importlib.util.spec_from_file_location("npu_tree_gru", gru_path)
        gru = importlib.util.module_from_spec(spec);spec.loader.exec_module(gru)
        d,w,n,g,v = 15,20,self.budget - 1,128,256
        dev=self.device
        torch.manual_seed(24)
        logits=torch.randn(d,v,device=dev)
        anchor=torch.tensor([2],device=dev)
        table=torch.randn(v,3*g,device=dev,dtype=torch.bfloat16)*.1
        state=torch.zeros(1,1,g,device=dev,dtype=torch.bfloat16)
        wh=torch.randn(g,3*g,device=dev,dtype=torch.bfloat16)*.01
        wo=torch.randn(g,v,device=dev,dtype=torch.bfloat16)*.01
        metadata=torch.empty(n,4,device=dev,dtype=torch.int64)
        tokens=torch.empty(n,device=dev,dtype=torch.int32)
        status=torch.empty(1,device=dev,dtype=torch.int32)
        def run():
            h=gru.domino_gru_cell_triton_gather(table,anchor,state[0]@wh,state)
            rows=[]
            for step in range(d):
                full=logits[step:step+1]+(h[0]@wo).float()
                values,ids=full.topk(w,dim=-1)
                norm=full.logsumexp(-1)[:,None].expand(-1,w)
                rows.append(torch.stack((ids.float(),values,norm),dim=-1))
                if step+1<d:
                    h=gru.domino_gru_cell_triton_gather(table,ids[:,0].contiguous(),h[0]@wh,h)
            packed=torch.stack(rows,dim=1)
            mod.construct_tree(packed,metadata,tokens,status)
            return packed
        with torch.inference_mode():
            print("NPU stage: eager GRU/TopK/native tensor builder", flush=True)
            for _ in range(3):run()
            torch.npu.synchronize()
            print("NPU stage: graph capture", flush=True)
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph):captured=run()
            address=metadata.data_ptr()
            print("NPU stage: replay with changed inputs", flush=True)
            for change in (1,2,3):
                logits.copy_(torch.randn_like(logits)*change);anchor.fill_(change)
                eager=run();expected_meta=metadata.clone();expected_tokens=tokens.clone()
                graph.replay();torch.npu.synchronize()
                self.assertEqual(metadata.data_ptr(),address)
                torch.testing.assert_close(metadata,expected_meta)
                torch.testing.assert_close(tokens,expected_tokens)
                self.assertEqual(status.cpu().tolist(),[1])
                ref=reference()(captured[0].cpu().tolist(),n+1)
                self.assertEqual(tokens.cpu().tolist(),[x['token_id'] for x in ref])
            # Real visibility, walk, and overlap-safe cache commit.
            print("NPU stage: mask and acceptance walk", flush=True)
            layout=mod.DeviceTreeLayout(metadata.clone())
            count = n + 1
            mask = torch.empty(count, count, device=dev)
            layout.fill_mask(mask)
            if count == 64:
                self.assertEqual(mask[63, 0].item(), 0)
                self.assertEqual(mask[63, 63].item(), 0)
                self.assertEqual(mask[0, 63].item(), 1)
            inputs=torch.cat((anchor,tokens.long()))
            predictions=torch.full((n+1,),999,device=dev,dtype=torch.int64)
            output,path,count,rejected,walk_status=mod.walk_tree(
                layout,inputs,predictions,n+1,return_status=True)
            self.assertEqual(walk_status.cpu().tolist(),[1])
            self.assertEqual(count.cpu().tolist(),[1])
            self.assertEqual(output[0,0].item(),999)
            print("NPU stage: overlapping KV commit", flush=True)
            cache=torch.randn(2,128,8,128,device=dev,dtype=torch.bfloat16)
            slots=torch.tensor([125,126,127,128,129],device=dev,dtype=torch.int64)
            path=torch.tensor([0,2,4,3,4],device=dev,dtype=torch.int64)
            length=torch.tensor([3],device=dev,dtype=torch.int32)
            expected=cache.clone();snap=cache.view(-1,1024).index_select(0,slots[path[:3]])
            expected.view(-1,1024).index_copy_(0,slots[:3],snap)
            mod._compact_kv[(8,)](cache,cache,slots,path,length,5,1024,8,128)
            torch.testing.assert_close(cache,expected)
            print("NPU stage: acceptance/commit graph replay", flush=True)
            from types import SimpleNamespace as NS
            from vllm_ascend.worker.v2.spec_decode.tree_commit_graph import TreeCommitGraph
            from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassTreeAttention
            catlass=object.__new__(CatlassTreeAttention)
            catlass.addresses_ready=True
            address=torch.arange(n+1,device=dev,dtype=torch.int64)
            catlass.address_buffers={1:(None,address)}
            key=torch.randn(2,128,8,128,device=dev,dtype=torch.bfloat16)
            value=torch.randn_like(key)
            h=torch.randn(n+1,128,device=dev,dtype=torch.bfloat16)
            original_h=h.clone();original_k=key.clone();original_v=value.clone()
            real_inputs=torch.cat((anchor,tokens.long()))
            original_ids=real_inputs.clone()
            runtime=NS(catlass=catlass,aux_hidden_states=[h],
                       attention_commits=[(0,(key,value),None)],
                       runner=NS(num_speculative_steps=n))
            commit=TreeCommitGraph()
            for leaf in (n-1,0,n-1):
                key.copy_(original_k);value.copy_(original_v);h.copy_(original_h);real_inputs.copy_(original_ids)
                meta=layout.metadata.cpu().tolist();node=leaf;accepted=[]
                while node>=0:accepted.append(node+1);node=meta[node][1]
                accepted.reverse()
                host_pred=[999]*(n+1);parent=0
                for child in accepted:host_pred[parent]=int(meta[child-1][0]);parent=child
                predictions.copy_(torch.tensor(host_pred,device=dev))
                result=commit.run(runtime,layout,real_inputs,predictions,h,0,n+1)
                torch.npu.synchronize()
                path=torch.tensor([0]+accepted,device=dev)
                count=len(accepted)+1
                self.assertEqual(result[1].cpu().tolist(),[count])
                torch.testing.assert_close(key.view(-1,1024)[:count],original_k.view(-1,1024).index_select(0,path))
                torch.testing.assert_close(value.view(-1,1024)[:count],original_v.view(-1,1024).index_select(0,path))
                torch.testing.assert_close(h[:count],original_h.index_select(0,path))
                torch.testing.assert_close(real_inputs[:count],original_ids.index_select(0,path))


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--budget',type=int,choices=(16,64),default=16)
    args,remaining=parser.parse_known_args()
    NPUReplayTests.device=args.device
    NPUReplayTests.budget=args.budget
    unittest.main(argv=[sys.argv[0],*remaining])
