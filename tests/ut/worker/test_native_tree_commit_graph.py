# SPDX-License-Identifier: Apache-2.0
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

ROOT=Path(__file__).resolve().parents[3]/"vllm_ascend/worker/v2/spec_decode"

class CommitBoundaryTests(unittest.TestCase):
    def test_deferred_errors_checked_after_native_sync_before_return(self):
        source=ast.parse((ROOT/'tree_commit_graph.py').read_text(encoding='utf-8'))
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='CheckedTreeOutput']
        env={'AsyncModelRunnerOutput':object,
             'torch':NS(profiler=NS(record_function=lambda _:nullcontext()))}
        exec(compile(source,'<checked output>','exec'),env)
        cls=env['CheckedTreeOutput']
        for flags in ([1,1,1],[0,1,1],[1,0,1],[1,1,0]):
            order=[]
            def native():order.append('synchronized');return 'result'
            def read():
                self.assertEqual(order,['synchronized']);order.append('checked');return flags
            wrapped=cls(NS(get_output=native),NS(tolist=read),object())
            if all(flags):self.assertEqual(wrapped.get_output(),'result')
            else:
                with self.assertRaisesRegex(RuntimeError,'Native tree validation failed'):wrapped.get_output()
            self.assertEqual(order,['synchronized','checked'])

    def test_graph_cache_tracks_pointer_shape_stride_dtype(self):
        source=ast.parse((ROOT/'tree_commit_graph.py').read_text(encoding='utf-8'))
        source.body=[n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='TreeCommitGraph']
        env={};exec(compile(source,'<commit cache>','exec'),env)
        sig=env['TreeCommitGraph'].signature
        def tensor(ptr=1,shape=(8,4),stride=(4,1),dtype='bf16'):
            return NS(data_ptr=lambda:ptr,shape=shape,stride=lambda:stride,dtype=dtype)
        original=sig(tensor())
        for value in (tensor(ptr=2),tensor(shape=(4,4)),tensor(stride=(8,1)),tensor(dtype='fp32')):
            self.assertNotEqual(original,sig(value))

if __name__=='__main__':unittest.main()
