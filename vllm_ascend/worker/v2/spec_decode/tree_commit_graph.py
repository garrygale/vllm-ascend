# SPDX-License-Identifier: Apache-2.0
"""One-entry commit graph cache and checks at the native output boundary."""
import torch
from vllm.v1.outputs import AsyncModelRunnerOutput


class CheckedTreeOutput(AsyncModelRunnerOutput):
    def __init__(self, native, checks_cpu, checks_device):
        self.native, self.checks_cpu, self.checks_device = native, checks_cpu, checks_device

    def get_output(self):
        with torch.profiler.record_function("native_tree::collect_native_output"):
            result = self.native.get_output()  # existing event also covers checks
        labels = ("target logits", "scheduled tree tokens", "draft tree scores")
        failed = [name for name, ok in zip(labels, self.checks_cpu.tolist()) if not ok]
        if failed:
            raise RuntimeError("Native tree validation failed: " + ", ".join(failed))
        return result


def bind_checks(runtime, output):
    runtime.shared_draft_transfer = None
    if output is None or not hasattr(output, "copy_event"):
        return output
    spec = runtime.runner.speculator
    if not getattr(spec, "_device_tree", False):
        return output
    device = spec._tree_status.device
    ready = torch.ones(1, device=device, dtype=torch.int32)
    target, walk = getattr(runtime, "pending_checks", (ready, ready))
    checks = torch.cat((target.reshape(1).to(torch.int32), walk.reshape(1).to(torch.int32), spec._tree_status[:spec.input_batch.num_reqs].bool().all().to(torch.int32).reshape(1)))
    counts = getattr(spec, "shared_draft_counts", None)
    if counts is not None:
        checks = torch.cat((checks, counts))
    host = torch.empty(checks.numel(), dtype=torch.int32, pin_memory=True)
    stream = runtime.runner.output_copy_stream
    with torch.npu.stream(stream):
        stream.wait_stream(runtime.runner.main_stream)
        host.copy_(checks, non_blocking=True)
        output.copy_event.record(stream)
    runtime.pending_checks = (ready, ready)
    if counts is not None:
        from vllm_ascend.worker.v2.spec_decode.tree_budget import SharedTreeDraftTransfer

        runtime.shared_draft_transfer = SharedTreeDraftTransfer(
            spec.input_batch.req_ids, host, spec.num_speculative_steps, output.copy_event
        )
    return CheckedTreeOutput(output, host, checks)


class TreeCommitGraph:
    def __init__(self):
        self.key = None
        self.graph = None

    @staticmethod
    def signature(tensor):
        return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)

    def run(self, runtime, tree, inputs, predictions, hidden, start, end):
        from vllm_ascend.worker.v2.spec_decode.tree_device import DeviceTreeLayout, walk_tree, compact_device_caches
        features = [hidden, *(runtime.aux_hidden_states or [])]
        caches = [cache for _, cache, _ in runtime.attention_commits]
        addresses = [buf[1] for buf in runtime.catlass.address_buffers.values()]
        tensors = [inputs, *features, *(t for cache in caches for t in cache), *addresses]
        key = (start, end, runtime.runner.num_speculative_steps, tuple(self.signature(t) for t in tensors))
        fresh = key != self.key
        if fresh:
            # One entry bounds graph memory when eager allocations or tail sizes change.
            self.graph = None
            self.meta = torch.empty_like(tree.metadata)
            self.pred = torch.empty_like(predictions)
            layout = DeviceTreeLayout(self.meta)
            def commit():
                outputs, path, sampled, rejected, status = walk_tree(
                    layout, inputs, self.pred, runtime.runner.num_speculative_steps + 1, return_status=True)
                compact_device_caches(runtime.catlass, caches, path, sampled)
                indices = path + start
                snapshots = [torch.index_select(feature, 0, indices) for feature in features]
                ids = torch.index_select(inputs, 0, path)
                for feature, snapshot in zip(features, snapshots):
                    feature[start:end].copy_(snapshot)
                inputs.copy_(ids)
                return outputs, sampled, rejected, status
            self.commit = commit
        self.meta.copy_(tree.metadata)
        if fresh:
            # Warmup/capture MUST NOT compact the real path twice. -1 cannot be
            # a vocabulary token, so the dummy walk is anchor-only/identity.
            self.pred.fill_(-1)
            self.commit()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph):
                self.result = self.commit()
            self.key = key
        self.pred.copy_(predictions)
        self.graph.replay()
        return self.result


class BatchTreeCommit:
    """One graph per batch size, replacing entries when captured storage changes."""
    def __init__(self):
        self.entries = {}

    def run(self, runtime, hidden, batch, predictions):
        from vllm_ascend.worker.v2.spec_decode.tree_device import walk_tree_batch, compact_batch_caches
        size = len(runtime.rows)
        count = runtime.rows[0][1] - runtime.rows[0][0]
        inputs = batch.input_ids[:size * count]
        features = [hidden, *(runtime.aux_hidden_states or [])]
        caches = [cache for row, cache, _ in runtime.attention_commits if row == 0]
        metadata = getattr(runtime, 'uniform_batch_metadata', None)
        if metadata is None:
            metadata = torch.stack([tree.metadata for _, _, _, tree in runtime.rows])
            addresses = {factor: torch.stack([
                runtime.catlass_rows[row].address_buffers[factor][1][:count] for row in range(size)])
                for factor in runtime.catlass_rows[0].address_buffers}
        else:
            addresses = {factor: slots[:size * count].view(size, count)
                         for factor, slots in runtime.batch_write_slots.items()}
        tensors = [inputs, *features, *(t for cache in caches for t in cache)]
        signature = (count, runtime.runner.num_speculative_steps, tuple(sorted(addresses)),
                     tuple(TreeCommitGraph.signature(t) for t in tensors))
        entry = self.entries.get(size) if runtime.graph_mode else None
        fresh = entry is None or entry['signature'] != signature
        if fresh:
            meta = torch.empty_like(metadata)
            pred = torch.empty_like(predictions)
            slots = {factor: torch.empty_like(value) for factor, value in addresses.items()}
            def commit():
                output, path, sampled, rejected, status = walk_tree_batch(
                    meta, inputs, pred, runtime.runner.num_speculative_steps + 1)
                compact_batch_caches(caches, slots, path, sampled)
                indices = (path + torch.arange(size, device=path.device)[:, None] * count).reshape(-1)
                snapshots = [torch.index_select(feature, 0, indices) for feature in features]
                ids = torch.index_select(inputs, 0, indices)
                for feature, snapshot in zip(features, snapshots):
                    feature[:size * count].copy_(snapshot)
                inputs.copy_(ids)
                return output, sampled, rejected, status
            entry = dict(signature=signature, meta=meta, pred=pred, slots=slots, commit=commit)
        entry['meta'].copy_(metadata)
        for factor, value in addresses.items():
            entry['slots'][factor].copy_(value)
        if runtime.graph_mode:
            if fresh:
                # Dummy no-accept walk leaves real inputs/features/KV unchanged.
                entry['pred'].fill_(-1)
                entry['commit']()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    entry['result'] = entry['commit']()
                entry['graph'] = graph
                self.entries[size] = entry
                runtime.logger.info('Native tree batch commit graph captured: requests=%d', size)
            entry['pred'].copy_(predictions)
            entry['graph'].replay()
            return entry['result']
        entry['pred'].copy_(predictions)
        return entry['commit']()
