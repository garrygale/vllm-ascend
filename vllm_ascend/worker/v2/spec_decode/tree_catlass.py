# SPDX-License-Identifier: Apache-2.0
"""Single-request eager/full-graph bridge to the supplied Catlass A2 tree kernel."""
import ctypes
from pathlib import Path
from types import MethodType

import torch


def _device_operator():
    # Loading device_op at module import enters ops/fused_moe before
    # DeviceOperator is defined. Commit-only users need no model operators.
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator


def qwen3_tree_fused_forward(self, positions, hidden_states):
    if not self._tree_runtime.active:
        return self._tree_original_forward(positions, hidden_states)
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = _device_operator().split_qkv_rmsnorm_rope(
        qkv, self.q_norm.weight, self.k_norm.weight,
        self.q_size, self.kv_size, self.head_dim,
        self.q_norm.variance_epsilon, None, None,
        self._tree_cos_sin_cache, positions)
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output


def enable_qwen3_tree_fusion(attn, runtime):
    # Instance-local adaptation: other models and draft modules are untouched.
    from vllm.model_executor.models.qwen3 import Qwen3Attention

    if type(attn) is not Qwen3Attention:
        raise ValueError("Tree QKV fusion requires the standard Qwen3Attention")
    rope = attn.rotary_emb
    if (not rope.is_neox_style or rope.rotary_dim != attn.head_dim
            or attn.q_norm.variance_epsilon != attn.k_norm.variance_epsilon):
        raise ValueError("Tree QKV fusion requires full NeoX RoPE and matching Q/K epsilon")
    attn.register_buffer("_tree_cos_sin_cache",
                         rope.cos_sin_cache.to(torch.bfloat16).contiguous(), persistent=False)
    attn._tree_original_forward = attn.forward
    attn._tree_runtime = runtime
    attn.forward = MethodType(qwen3_tree_fused_forward, attn)


class CatlassTreeAttention:
    MAX_TREE = 32
    MASK_STRIDE = 1024

    def __init__(self, library, device, graph_mode=False, max_model_len=0, max_queries=32):
        if not library or not Path(library).is_file():
            raise ValueError("Set native_tree_config.catlass_library to the built libtree_attn_a2.so")
        self.graph_mode = graph_mode
        if graph_mode:
            from vllm_ascend import envs
            if envs.TASK_QUEUE_ENABLE != "0":
                raise ValueError("Catlass FULL_DECODE_ONLY requires TASK_QUEUE_ENABLE=0 before starting Python")
        self.device = torch.device(device)
        self.lib = ctypes.CDLL(str(Path(library).resolve()))
        ptr, u32, i64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64
        self.lib.tree_a2_abi.restype = ctypes.c_uint32
        if self.lib.tree_a2_abi() != 1:
            raise RuntimeError("Unsupported tree A2 library ABI")
        self.lib.tree_a2_cores.restype = u32
        self.lib.tree_a2_tiling_size.restype = ctypes.c_size_t
        self.lib.tree_a2_workspace_size.argtypes = [u32]
        self.lib.tree_a2_workspace_size.restype = ctypes.c_size_t
        wide = max_queries > self.MAX_TREE
        if not 1 <= max_queries <= 64:
            raise ValueError("Catlass single-request capacity must be in [1,64]")
        try:
            self._tiling = self.lib.tree_a2_tiling_wide if wide else self.lib.tree_a2_tiling
            self._launch = self.lib.tree_a2_launch_wide if wide else self.lib.tree_a2_launch
        except AttributeError as exc:
            raise RuntimeError(
                "Catlass B64 requires the widened library. Rebuild with scripts/build_tree_attn_a2.sh."
            ) from exc
        self.max_queries = max_queries
        self._tiling.argtypes = [ptr, u32, i64, i64, u32]
        self._tiling.restype = ctypes.c_int
        self._launch.argtypes = [ptr] * 12 + [u32]
        self._launch.restype = ctypes.c_int
        self.cores = self.lib.tree_a2_cores()
        if not 1 <= self.cores <= 64:
            raise RuntimeError("Invalid A2 core count")
        self.workspace = torch.empty(self.lib.tree_a2_workspace_size(self.cores),
                                     dtype=torch.uint8, device=device)
        size = self.lib.tree_a2_tiling_size()
        self.tiling_cpu = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.tiling = torch.empty(size, dtype=torch.uint8, device=device)
        self.q_len = torch.empty(1, dtype=torch.int64, device=device)
        self.kv_len = torch.empty_like(self.q_len)
        self.mask = torch.zeros((self.MASK_STRIDE, self.MASK_STRIDE),
                                dtype=torch.bfloat16, device=device)
        # Match the fixed statistics stride of the selected C entry point,
        # including when a wide graph serves a truncated tree.
        statistic_rows = 64 if wide else self.MAX_TREE
        self.statistics = torch.empty((2, statistic_rows, 32), dtype=torch.float32, device=device)
        self.out = torch.empty((max_queries, 32, 128), dtype=torch.bfloat16, device=device)
        self.address_buffers = None
        self.addresses_ready = False
        self.prepared = False
        if graph_mode:
            self.table = torch.zeros((max_model_len + 127) // 128,
                                     dtype=torch.int32, device=device)

    def prepare(self, tree, prefix_len, block_table, row_offsets=None):
        self.addresses_ready = False
        count = len(tree.parents) + 1
        if not 1 <= count <= self.max_queries or prefix_len < 1:
            raise ValueError(f"Catlass tree requires 1..{self.max_queries} queries and a nonempty history")
        total = prefix_len + count
        blocks = (total + 127) // 128
        if block_table.dtype != torch.int32 or not block_table.is_contiguous():
            raise ValueError("Catlass block table must be contiguous int32")
        if block_table.device != self.device or block_table.numel() < blocks:
            raise ValueError("Catlass block table has wrong device or insufficient entries")
        # Update metadata before model forward/capture/replay.
        if row_offsets is not None:
            from vllm_ascend.worker.v2.spec_decode.tree_device import fill_ragged_tree_masks

            fill_ragged_tree_masks(tree.metadata, row_offsets, self.mask.unsqueeze(0), self.MAX_TREE)
        elif getattr(tree, "device_tree", False):
            tree.fill_mask(self.mask)
        else:
            visible = torch.tensor(tree.visible(), device=self.device, dtype=torch.bool)
            self.mask[:count, :count].copy_(~visible)
        self.q_len.fill_(count)
        self.kv_len.fill_(total)
        if getattr(self, "graph_mode", False):
            if blocks > self.table.numel():
                raise ValueError("Catlass graph block table capacity exceeded")
            self.table[:blocks].copy_(block_table[:blocks])
        else:
            self.table = block_table
        self.count, self.total = count, total
        rc = self._tiling(self.tiling_cpu.data_ptr(), self.cores, count, total, blocks)
        if rc:
            raise RuntimeError(f"Catlass tiling failed: {rc}")
        self.tiling.copy_(self.tiling_cpu)
        self.prepared = True

    @staticmethod
    def _page_stride_multiplier(cache):
        shape, strides = tuple(cache.shape), tuple(cache.stride())
        page_elements = 128 * 8 * 128
        if len(shape) != 4 or shape[1:] != (128, 8, 128):
            raise ValueError(f"Catlass requires KV=[blocks,128,8,128], got {shape}")
        # v0.30 can interleave K/V pages in a shared backing allocation.
        # Within each page the kernel still requires dense [token,head,dim].
        if (strides[1:] != (8 * 128, 128, 1)
                or strides[0] < page_elements or strides[0] % page_elements):
            raise ValueError(f"Unsupported Catlass KV page layout: shape={shape}, stride={strides}")
        multiplier = strides[0] // page_elements
        if (shape[0] - 1) * multiplier > 2**31 - 1:
            raise ValueError("Catlass physical block IDs exceed int32")
        return multiplier

    def prepare_addresses(self, caches, slots):
        """Translate once per step/layout, outside all per-layer graphs.

        Buffers have fixed addresses across replay; commit still uses logical
        slots. Metadata preparation runs on the same stream as model forward.
        """
        if self.address_buffers is None:
            self.address_buffers = {}
        factors = set()
        for k, v in caches:
            factor = self._page_stride_multiplier(k)
            if tuple(k.shape) != tuple(v.shape) or factor != self._page_stride_multiplier(v):
                raise ValueError("Catlass K/V cache layouts must match")
            factors.add(factor)
        for factor in factors:
            if factor not in self.address_buffers:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("Tree address buffers must be initialized before capture")
                self.address_buffers[factor] = (
                    torch.empty_like(self.table),
                    torch.empty(self.max_queries, dtype=slots.dtype, device=slots.device))
            table_out, slots_out = self.address_buffers[factor]
            if table_out.numel() != self.table.numel():
                raise ValueError("Tree block table capacity changed after initialization")
            torch.mul(self.table, factor, out=table_out)
            if factor == 1:
                slots_out[:slots.shape[0]].copy_(slots)
            else:
                slots_out[:slots.shape[0]].copy_(slots + (slots // 128) * ((factor - 1) * 128))
        self.addresses_ready = True

    def _physical_block_table(self, key_cache, value_cache):
        multiplier = self._page_stride_multiplier(key_cache)
        if (tuple(key_cache.shape) != tuple(value_cache.shape)
                or multiplier != self._page_stride_multiplier(value_cache)):
            raise ValueError("Catlass K/V must share block count and page stride")
        if getattr(self, "address_buffers", None) is not None:
            if not self.addresses_ready:
                raise RuntimeError("Tree physical addresses were not refreshed this step")
            return self.address_buffers[multiplier][0]
        # Standalone reference/diagnostic calls may omit prepare_addresses.
        # data_ptr() already includes each view's K/V storage offset.
        # Only translate the private kernel table; native slots/commit stay
        # logical. This small tensor operation is recorded during graph capture.
        return self.table if multiplier == 1 else self.table * multiplier

    def write_cache(self, key, value, key_cache, value_cache, slots, physical_slots=None):
        """Write both KV planes without advanced indexing or a cache copy.

        Dense physical-page views include the inter-page gaps. Mapped slots
        skip those gaps, so interleaved K/V and unrelated pages stay intact.
        as_strided preserves each plane's original storage offset.
        """
        factor = self._page_stride_multiplier(key_cache)
        if (tuple(key_cache.shape) != tuple(value_cache.shape)
                or factor != self._page_stride_multiplier(value_cache)):
            raise ValueError("Catlass K/V cache layouts must match")
        block, heads, dim = key_cache.shape[1:]
        supplied_slots = physical_slots is not None
        if physical_slots is None:
            physical_slots = slots
        if not supplied_slots and getattr(self, "address_buffers", None) is not None:
            if not self.addresses_ready:
                raise RuntimeError("Tree physical addresses were not refreshed this step")
            physical_slots = self.address_buffers[factor][1][:slots.shape[0]]
        elif not supplied_slots and factor != 1:
            physical_slots = slots + (slots // block) * ((factor - 1) * block)
        # Avoid a contiguous() on the full logical cache: it would copy the
        # entire allocation and subsequent writes would miss native storage.
        blocks = (key_cache.shape[0] - 1) * factor + 1
        shape = (blocks, block, heads, dim)
        stride = (block * heads * dim, heads * dim, dim, 1)
        k_view = key_cache.as_strided(shape, stride)
        v_view = value_cache.as_strided(shape, stride)
        _device_operator().reshape_and_cache(
            key=key, value=value, key_cache=k_view, value_cache=v_view,
            slot_mapping=physical_slots)

    def compact_caches(self, caches, path):
        """Commit one accepted path, snapshotting both planes before writes."""
        path = tuple(path)
        if path == tuple(range(len(path))):
            return  # Includes anchor-only rejection; native KV is already valid.
        if not self.addresses_ready or self.address_buffers is None:
            raise RuntimeError("Tree commit requires this step's physical addresses")
        indices = torch.tensor(path, device=self.device, dtype=torch.long)
        source_slots = {}
        for key_cache, value_cache in caches:
            factor = self._page_stride_multiplier(key_cache)
            if tuple(key_cache.shape) != tuple(value_cache.shape) or factor != self._page_stride_multiplier(value_cache):
                raise ValueError("Catlass K/V cache layouts must match")
            if factor not in source_slots:
                source_slots[factor] = torch.index_select(self.address_buffers[factor][1], 0, indices)
            sources = source_slots[factor]
            destinations = self.address_buffers[factor][1][:len(path)]
            blocks = (key_cache.shape[0] - 1) * factor + 1
            shape = (blocks, 128, 8, 128)
            stride = (128 * 8 * 128, 8 * 128, 128, 1)
            k_view = key_cache.as_strided(shape, stride)
            v_view = value_cache.as_strided(shape, stride)
            # These dense physical views retain the original storage offsets.
            # index_select creates independent snapshots, so no clone or
            # advanced-index assignment is required, even with overlap.
            keys = torch.index_select(k_view.view(-1, 8, 128), 0, sources)
            values = torch.index_select(v_view.view(-1, 8, 128), 0, sources)
            _device_operator().reshape_and_cache(
                key=keys, value=values, key_cache=k_view, value_cache=v_view,
                slot_mapping=destinations)

    def __call__(self, query, key_cache, value_cache, scale):
        if not self.prepared:
            raise RuntimeError("Catlass tree metadata was not prepared")
        if torch.npu.is_current_stream_capturing() and not self.graph_mode:
            raise RuntimeError("Catlass tree bridge currently requires eager execution")
        if tuple(query.shape) != (self.count, 32, 128):
            raise ValueError("Catlass tree currently requires Q=[T,32,128]")
        physical_table = self._physical_block_table(key_cache, value_cache)
        for value in (query, key_cache, value_cache):
            if value.device != self.device or value.dtype != torch.bfloat16:
                raise ValueError("Catlass tree requires BF16 tensors on the worker device")
        if abs(float(scale) - 128 ** -0.5) > 1e-7:
            raise ValueError("Unsupported Catlass attention scale")
        query = query.contiguous()
        stream = torch.npu.current_stream(self.device)
        # ACL launch bypasses torch_npu's host task queue. Drain prior queued
        # writes before submission; remove only with a queue-aware custom op.
        if not self.graph_mode:
            stream.synchronize()
        rc = self._launch(
            ctypes.c_void_p(stream.npu_stream), query.data_ptr(),
            key_cache.data_ptr(), value_cache.data_ptr(), self.mask.data_ptr(),
            physical_table.data_ptr(), self.out.data_ptr(), self.q_len.data_ptr(),
            self.kv_len.data_ptr(), self.workspace.data_ptr(), self.tiling.data_ptr(),
            self.statistics.data_ptr(), self.cores)
        if rc:
            raise RuntimeError(f"Catlass tree launch failed: ACL error {rc}")
        # Raw-pointer launch: keep allocator storage alive on this stream.
        for value in (query, key_cache, value_cache, physical_table):
            value.record_stream(stream)
        return self.out[:self.count]


class CatlassBatchTreeAttention(CatlassTreeAttention):
    """One FAInferBf16 launch, packed Q/O and independent per-request tree masks."""
    def __init__(self, library, device, max_requests, max_model_len, graph_mode=False):
        super().__init__(library, device, graph_mode=graph_mode, max_model_len=max_model_len)
        if not hasattr(self.lib, 'tree_a2_batch_abi'):
            raise RuntimeError('Catlass batch ABI missing: rebuild with scripts/build_tree_attn_a2.sh')
        self.lib.tree_a2_batch_abi.restype = ctypes.c_uint32
        if self.lib.tree_a2_batch_abi() != 1:
            raise RuntimeError('Unsupported Catlass batch ABI')
        ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
        self.lib.tree_a2_batch_tiling.argtypes = [ptr, u32, u32, ptr, ptr, u32]
        self.lib.tree_a2_batch_tiling.restype = ctypes.c_int
        self.lib.tree_a2_launch_batch.argtypes = [ptr] * 12 + [u32, u32]
        self.lib.tree_a2_launch_batch.restype = ctypes.c_int
        self.max_requests = max_requests
        self.max_blocks = (max_model_len + 127) // 128
        self.statistic_rows = max_requests * self.MAX_TREE
        self.mask = torch.zeros((max_requests, self.MASK_STRIDE, self.MASK_STRIDE), device=device, dtype=torch.bfloat16)
        self.out = torch.empty((self.statistic_rows, 32, 128), device=device, dtype=torch.bfloat16)
        self.statistics = torch.empty((2, self.statistic_rows, 32), device=device, dtype=torch.float32)
        self.q_len = torch.empty(max_requests, device=device, dtype=torch.int64)
        self.kv_len = torch.empty_like(self.q_len)
        self.q_cpu = torch.empty(max_requests, dtype=torch.int64, pin_memory=True)
        self.kv_cpu = torch.empty_like(self.q_cpu, pin_memory=True)
        self.table = torch.empty(max_requests * self.max_blocks, device=device, dtype=torch.int32)
        self.batch_tables = {}

    def prepare_batch(self, rows, tables, caches, uniform_metadata=None, ragged_metadata=None):
        if not 1 <= len(rows) <= self.max_requests:
            raise ValueError('Catlass batch exceeds configured capacity')
        lengths, totals = [], []
        expected_start = 0
        for start, end, base, tree in rows:
            count = end - start
            if start != expected_start or count != len(tree.parents) + 1 or not 1 <= count <= 32 or base < 1:
                raise ValueError('Catlass batch requires packed trees, 1..32 queries and nonempty history')
            expected_start = end
            lengths.append(count); totals.append(base + count)
        blocks = (max(totals) + 127) // 128
        if blocks > self.max_blocks:
            raise ValueError('Catlass batch exceeds block-table capacity')
        batch = len(rows)
        self.q_cpu[:batch].copy_(torch.tensor(lengths, dtype=torch.int64))
        self.kv_cpu[:batch].copy_(torch.tensor(totals, dtype=torch.int64))
        self.q_len[:batch].copy_(self.q_cpu[:batch], non_blocking=True)
        self.kv_len[:batch].copy_(self.kv_cpu[:batch], non_blocking=True)
        table = self.table[:batch * blocks].view(batch, blocks)
        if isinstance(tables, torch.Tensor):
            if (tables.device != self.device or tables.dtype != torch.int32
                    or tables.shape[0] < batch or tables.shape[1] < blocks):
                raise ValueError('Invalid Catlass batch block table')
            # Only pages below each request's actual KV length are read.
            table.copy_(tables[:batch, :blocks])
        else:
            for row, source in enumerate(tables):
                used = (totals[row] + 127) // 128
                if source.device != self.device or source.dtype != torch.int32 or source.numel() < used:
                    raise ValueError('Invalid per-request Catlass block table')
                table[row].zero_()
                table[row, :used].copy_(source[:used])
        if ragged_metadata is not None:
            from vllm_ascend.worker.v2.spec_decode.tree_device import fill_ragged_tree_masks

            nodes, offsets = ragged_metadata
            fill_ragged_tree_masks(nodes, offsets, self.mask, self.MAX_TREE)
        elif uniform_metadata is not None:
            from vllm_ascend.worker.v2.spec_decode.tree_device import fill_uniform_tree_masks

            fill_uniform_tree_masks(uniform_metadata, self.mask)
        else:
            for row, (_, _, _, tree) in enumerate(rows):
                if getattr(tree, 'device_tree', False):
                    tree.fill_mask(self.mask[row])
                else:
                    visible = torch.tensor(tree.visible(), device=self.device, dtype=torch.bool)
                    self.mask[row, :lengths[row], :lengths[row]].copy_(~visible)
        factors = set()
        for key, value in caches:
            factor = self._page_stride_multiplier(key)
            if tuple(key.shape) != tuple(value.shape) or factor != self._page_stride_multiplier(value):
                raise ValueError('Catlass K/V cache layouts must match')
            factors.add(factor)
        for factor in factors:
            if factor not in self.batch_tables:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError('Batch table storage must be allocated before capture')
                self.batch_tables[factor] = torch.empty_like(self.table)
            torch.mul(self.table[:batch * blocks], factor, out=self.batch_tables[factor][:batch * blocks])
        self._prepare_batch_tiling(lengths, totals, blocks, factors)
        self.count, self.batch_size = sum(lengths), batch
        self.prepared = True

    def _prepare_batch_tiling(self, lengths, totals, blocks, factors):
        rc = self.lib.tree_a2_batch_tiling(self.tiling_cpu.data_ptr(), self.cores, len(lengths),
                                          self.q_cpu.data_ptr(), self.kv_cpu.data_ptr(), blocks)
        if rc:
            raise RuntimeError(f'Catlass batch tiling failed: {rc}')
        self.tiling.copy_(self.tiling_cpu)

    def __call__(self, query, key_cache, value_cache, scale):
        if not self.prepared or tuple(query.shape) != (self.count, 32, 128):
            raise ValueError('Catlass batch requires prepared packed Q=[sum(T),32,128]')
        if torch.npu.is_current_stream_capturing() and not self.graph_mode:
            raise RuntimeError('Batch capture requires graph_mode')
        factor = self._page_stride_multiplier(key_cache)
        if factor != self._page_stride_multiplier(value_cache):
            raise ValueError('Catlass K/V stride mismatch')
        table = self.batch_tables[factor]
        for tensor in (query, key_cache, value_cache):
            if tensor.device != self.device or tensor.dtype != torch.bfloat16:
                raise ValueError('Catlass batch requires BF16 on the worker device')
        if abs(float(scale) - 128 ** -.5) > 1e-7:
            raise ValueError('Unsupported Catlass attention scale')
        query = query.contiguous()
        stream = torch.npu.current_stream(self.device)
        if not self.graph_mode:
            stream.synchronize()
        self._launch_packed(stream, query, key_cache, value_cache, factor)
        for tensor in (query, key_cache, value_cache, table):
            tensor.record_stream(stream)
        return self.out[:self.count]

    def _launch_packed(self, stream, query, key_cache, value_cache, factor):
        table = self.batch_tables[factor]
        rc = self.lib.tree_a2_launch_batch(
            ctypes.c_void_p(stream.npu_stream), query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
            self.mask.data_ptr(), table.data_ptr(), self.out.data_ptr(), self.q_len.data_ptr(), self.kv_len.data_ptr(),
            self.workspace.data_ptr(), self.tiling.data_ptr(), self.statistics.data_ptr(), self.cores, self.statistic_rows)
        if rc:
            raise RuntimeError(f'Catlass batch launch failed: {rc}')


class CatlassSplitKVAttention(CatlassBatchTreeAttention):
    """Two half-core FA launches joined by the original BF16 FACombine2."""

    def __init__(self, library, device, max_requests, max_model_len, graph_mode=False):
        super().__init__(library, device, max_requests, max_model_len, graph_mode)
        from vllm_ascend import envs
        if envs.TASK_QUEUE_ENABLE != "0":
            raise ValueError("Catlass Split-KV requires TASK_QUEUE_ENABLE=0")
        ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
        if not hasattr(self.lib, "tree_a2_combine2") or not hasattr(self.lib, "tree_a2_slice_tiling"):
            raise RuntimeError("Rebuild the Catlass bridge with scripts/build_tree_attn_a2.sh for Split-KV")
        self.lib.tree_a2_slice_tiling.argtypes = [ptr, u32, u32, ptr, ptr, u32, u32]
        self.lib.tree_a2_slice_tiling.restype = ctypes.c_int
        self.lib.tree_a2_combine2.argtypes = [ptr] * 6 + [u32, u32]
        self.lib.tree_a2_combine2.restype = ctypes.c_int
        self.slice_cores = self.cores // 2
        if not self.slice_cores:
            raise ValueError("Split-KV requires at least two AIC cores")
        size = self.lib.tree_a2_workspace_size(self.slice_cores)
        self.work = (self.workspace[:size], self.workspace[size:2 * size])
        self.aux_stream = torch.npu.Stream(device=self.device)
        self.partial = [torch.empty_like(self.out) for _ in range(2)]
        self.stats = [self.statistics, torch.empty_like(self.statistics)]
        self.slice_len = [self.kv_len, torch.empty_like(self.kv_len)]
        self.slice_tiling = [self.tiling, torch.empty_like(self.tiling)]
        self.slice_tables = {}

    def _prepare_batch_tiling(self, lengths, totals, blocks, factors):
        batch = len(lengths)
        # A common cut makes both tables compact across requests. Leave at
        # least one history token before each tree in the masked tail.
        pages = min(min(totals) // 256, min((kv - q - 1) // 128 for kv, q in zip(totals, lengths)))
        cut = pages * 128
        # The dummy capture has one history token. When no page can be split,
        # both slices see the identical masked sequence. Their weighted mean
        # is the same attention, and replay keeps the same launch topology.
        parts = ([cut] * batch if cut else totals, [kv - cut for kv in totals])
        for part, kvlens in enumerate(parts):
            begin = pages if part else 0
            width = (max(kvlens) + 127) // 128
            cpu = torch.tensor(kvlens, dtype=torch.int64)
            self.slice_len[part][:batch].copy_(cpu)
            rc = self.lib.tree_a2_slice_tiling(
                self.tiling_cpu.data_ptr(), self.slice_cores, batch, self.q_cpu.data_ptr(),
                cpu.data_ptr(), width, int(part == 1 or not cut))
            if rc:
                raise RuntimeError(f"Catlass split {part} tiling failed: {rc}")
            self.slice_tiling[part].copy_(self.tiling_cpu)
            for factor in factors:
                key = (part, factor)
                if key not in self.slice_tables:
                    self.slice_tables[key] = torch.empty_like(self.table)
                source = self.batch_tables[factor][:batch * blocks].view(batch, blocks)
                self.slice_tables[key][:batch * width].view(batch, width).copy_(source[:, begin:begin + width])

    def _launch_packed(self, stream, query, key_cache, value_cache, factor):
        # Fork after Q and KV writes. Join before combining and reusing the
        # persistent partial-output buffers in the following layer.
        self.aux_stream.wait_stream(stream)
        for part, active in enumerate((stream, self.aux_stream)):
            rc = self.lib.tree_a2_launch_batch(
                ctypes.c_void_p(active.npu_stream), query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
                self.mask.data_ptr(), self.slice_tables[part, factor].data_ptr(), self.partial[part].data_ptr(),
                self.q_len.data_ptr(), self.slice_len[part].data_ptr(), self.work[part].data_ptr(),
                self.slice_tiling[part].data_ptr(), self.stats[part].data_ptr(), self.slice_cores, self.statistic_rows)
            if rc:
                raise RuntimeError(f"Catlass split {part} launch failed: {rc}")
        stream.wait_stream(self.aux_stream)
        rc = self.lib.tree_a2_combine2(
            ctypes.c_void_p(stream.npu_stream), self.partial[0].data_ptr(), self.partial[1].data_ptr(),
            self.stats[0].data_ptr(), self.stats[1].data_ptr(), self.out.data_ptr(), self.count, self.statistic_rows)
        if rc:
            raise RuntimeError(f"Catlass FACombine2 launch failed: {rc}")


class CatlassSingleSplitKVAttention(CatlassSplitKVAttention):
    """Use the same split launches with the runner's single-row KV commit path."""

    def __init__(self, library, device, graph_mode=False, max_model_len=0):
        super().__init__(library, device, 1, max_model_len, graph_mode)
        self.mask = self.mask[0]

    def prepare_addresses(self, caches, slots):
        super().prepare_addresses(caches, slots)
        self.batch_tables = {factor: buffers[0] for factor, buffers in self.address_buffers.items()}
        self.q_cpu.fill_(self.count)
        self._prepare_batch_tiling([self.count], [self.total], (self.total + 127) // 128, self.batch_tables)
