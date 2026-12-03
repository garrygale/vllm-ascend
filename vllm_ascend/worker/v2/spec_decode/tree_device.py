# SPDX-License-Identifier: Apache-2.0
"""Fixed-budget NPU tree construction, visibility, verification and commit.

The frontier is a lazy Cartesian-tree priority queue, not a 20-path GRU beam.
All kernels have fixed launch shapes; topology and acceptance stay on device.
"""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _emit_shared_tree_frontier(
    Expanded, Order, LevelIds, Scores, Ids, Parents,
    KEEP: tl.constexpr, WIDTH: tl.constexpr, FIRST: tl.constexpr,
    EXPANDED_ROW: tl.constexpr, ORDER_ROW: tl.constexpr,
    IDS_ROW: tl.constexpr, IDS_COL: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    active = lanes < KEEP
    chosen = tl.load(Order + row * ORDER_ROW + lanes, active, other=0).to(tl.int32)
    # Selected expansion indices are unique. Counting smaller indices gives
    # the lexicographic output position without sorting the chosen integers.
    smaller = (chosen[None, :] < chosen[:, None]) & active[None, :]
    rank = tl.sum(smaller.to(tl.int32), axis=1)
    score = tl.load(Expanded + row * EXPANDED_ROW + chosen, active, other=0)
    token = tl.load(LevelIds + row * IDS_ROW + (chosen % WIDTH) * IDS_COL, active, other=0)
    dest = row * KEEP + rank
    tl.store(Scores + dest, score, active)
    tl.store(Ids + dest, token.to(tl.int64), active)
    tl.store(Parents + dest, (FIRST + chosen // WIDTH).to(tl.int64), active)


def emit_shared_tree_frontier(expanded, order, level_ids, first):
    batch, keep = order.shape
    scores = expanded.new_empty((batch, keep))
    ids = torch.empty((batch, keep), device=expanded.device, dtype=torch.int64)
    parents = torch.empty_like(ids)
    _emit_shared_tree_frontier[(batch,)](
        expanded, order, level_ids, scores, ids, parents,
        keep, level_ids.shape[1], first, expanded.stride(0), order.stride(0),
        level_ids.stride(0), level_ids.stride(1), triton.next_power_of_2(keep),
    )
    return scores, ids, parents


@triton.jit
def _remap_shared_tree_parents(
    Order, PoolParents, Counts, Parents,
    CAPACITY: tl.constexpr, ORDER_ROW: tl.constexpr, POOL_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    active = lanes < CAPACITY
    chosen = tl.load(Order + row * ORDER_ROW + lanes, active, other=0).to(tl.int32)
    pool_parent = tl.load(PoolParents + row * POOL_ROW + chosen, active, other=0).to(tl.int32)
    count = tl.load(Counts + row)
    # Pool and compact IDs are one-based. Zero represents the anchor or an
    # absent parent, matching the zero-filled inverse table used by the fallback.
    match = (pool_parent[:, None] == chosen[None, :] + 1) & (lanes[None, :] < count)
    parent = tl.max(tl.where(match, lanes[None, :] + 1, 0), axis=1)
    tl.store(Parents + row * CAPACITY + lanes, parent.to(tl.int64), active)


def remap_shared_tree_parents(order, pool_parents, counts):
    batch, capacity = order.shape
    parents = torch.empty((batch, capacity), device=order.device, dtype=torch.int64)
    _remap_shared_tree_parents[(batch,)](
        order, pool_parents, counts, parents, capacity, order.stride(0),
        pool_parents.stride(0), triton.next_power_of_2(capacity),
    )
    return parents


def build_position_tree_tensor(packed, metadata, tokens, status):
    """Fixed-shape, capture-safe device priority queue using native torch ops.

    No dynamic-output operators, sorting, tensor-to-Python conversion, or custom
    builder JIT. Lexicographic ties compare explicit rank columns, avoiding
    integer path-code overflow and float key approximations.
    """
    _, depth_count, width, _ = packed.shape
    budget = metadata.shape[0]
    capacity = budget + 1
    flat = packed.reshape(-1, packed.shape[-1])
    device = packed.device
    lanes = torch.arange(capacity, device=device)
    columns = torch.arange(depth_count, device=device)
    values = flat[:, 1]
    if packed.shape[-1] == 3:  # Legacy (token, logit, normalizer) input.
        values = values - flat[:, 2]
    valid = torch.isfinite(packed).all() & torch.isfinite(values).all() & (values <= 1e-5).all()
    values = torch.where(torch.isfinite(values), values.clamp(max=0.), 0.)
    scores = torch.where(lanes == 0, values[:1], -float("inf"))
    depths = torch.ones(capacity, device=device, dtype=torch.int64)
    ranks = torch.zeros_like(depths)
    parents = torch.zeros_like(depths)
    parent_scores = torch.zeros(capacity, device=device, dtype=torch.float32)
    ancestors = torch.ones_like(depths)
    rank_paths = torch.zeros((capacity, depth_count), device=device, dtype=torch.float32)
    for step in range(budget):
        eligible = scores == scores.max()
        # FP32 represents depth/rank exactly; no int64 reduction is required.
        best_depth = torch.where(eligible, depths.float(), float("inf")).min()
        eligible = eligible & (depths == best_depth)
        for column in range(depth_count):
            key = rank_paths[:, column]
            best_rank = torch.where(eligible, key, float("inf")).min()
            eligible = eligible & (key == best_rank)
        winner = eligible.float().argmax().reshape(1)
        hit = lanes == winner
        score = scores.index_select(0, winner)
        depth = depths.index_select(0, winner)
        rank = ranks.index_select(0, winner)
        parent = parents.index_select(0, winner)
        parent_score = parent_scores.index_select(0, winner)
        path = rank_paths.index_select(0, winner)
        # The metadata stores all mask bits in a signed int64. Bit 63 is
        # passed as its signed value so PyTorch can represent the scalar.
        node_bit = -(1 << 63) if step == 62 else 1 << (step + 1)
        bits = ancestors.index_select(0, winner) | node_bit
        token = flat[:, 0].index_select(0, (depth - 1) * width + rank)
        valid = valid & torch.isfinite(score).all()
        metadata[step].copy_(torch.cat((token.long(), parent - 1, depth, bits)))
        tokens.reshape(-1)[step:step+1].copy_(token)
        sibling_ok = rank + 1 < width
        sibling_edge = values.index_select(0, ((depth - 1) * width + rank + 1).clamp(max=values.numel()-1))
        sibling_path = path + (columns == depth - 1).float()
        scores = torch.where(hit, torch.where(sibling_ok, parent_score + sibling_edge, -float("inf")), scores)
        ranks = torch.where(hit, rank + 1, ranks)
        rank_paths = torch.where(hit[:, None], sibling_path, rank_paths)
        child_ok = depth < depth_count
        child_edge = values.index_select(0, (depth * width).clamp(max=values.numel()-1))
        child = lanes == step + 1
        scores = torch.where(child, torch.where(child_ok, score + child_edge, -float("inf")), scores)
        depths = torch.where(child, depth + 1, depths)
        ranks = torch.where(child, 0, ranks)
        parents = torch.where(child, step + 1, parents)
        parent_scores = torch.where(child, score, parent_scores)
        rank_paths = torch.where(child[:, None], path, rank_paths)
        ancestors = torch.where(child, bits, ancestors)
    status.copy_(valid.to(status.dtype).reshape(1))


def build_position_tree_batch(packed, metadata, tokens, status):
    """Independent fixed-budget queues vectorized over requests (no CPU reads)."""
    batch, depth_count, width, _ = packed.shape
    budget = metadata.shape[1]
    capacity = budget + 1
    device = packed.device
    lanes = torch.arange(capacity, device=device)[None, :]
    # Every chunk is an exact FP32 integer. Leftmost ranks have the largest
    # weights, so minimizing chunks in order preserves lexicographic ties.
    radix = max(width, 2)
    digits = 1
    while radix ** (digits + 1) <= 2 ** 24:
        digits += 1
    chunks = (depth_count + digits - 1) // digits
    rank_weights = torch.zeros((depth_count, chunks), device=device, dtype=torch.float32)
    for position in range(depth_count):
        rank_weights[position:position + 1, position // digits].fill_(radix ** (digits - 1 - position % digits))
    flat = packed.reshape(batch, -1, packed.shape[-1])
    values = flat[:, :, 1]
    if packed.shape[-1] == 3:
        values = values - flat[:, :, 2]
    valid = torch.isfinite(packed).reshape(batch, -1).all(dim=1)
    valid = valid & torch.isfinite(values).all(dim=1) & (values <= 1e-5).all(dim=1)
    values = torch.where(torch.isfinite(values), values.clamp(max=0.), 0.)
    scores = torch.where(lanes == 0, values[:, :1], -float('inf'))
    depths = torch.ones((batch, capacity), device=device, dtype=torch.int64)
    ranks = torch.zeros_like(depths); parents = torch.zeros_like(depths)
    parent_scores = torch.zeros_like(scores); ancestors = torch.ones_like(depths)
    rank_paths = torch.zeros((batch, capacity, chunks), device=device, dtype=torch.float32)
    for step in range(budget):
        eligible = scores == scores.amax(dim=1, keepdim=True)
        best_depth = torch.where(eligible, depths.float(), float('inf')).amin(dim=1, keepdim=True)
        eligible = eligible & (depths == best_depth)
        for column in range(chunks):
            key = rank_paths[:, :, column]
            best_rank = torch.where(eligible, key, float('inf')).amin(dim=1, keepdim=True)
            eligible = eligible & (key == best_rank)
        winner = eligible.float().argmax(dim=1, keepdim=True)
        hit = lanes == winner
        score = scores.gather(1, winner); depth = depths.gather(1, winner)
        rank = ranks.gather(1, winner); parent = parents.gather(1, winner)
        parent_score = parent_scores.gather(1, winner)
        path = rank_paths.gather(1, winner[:, :, None].expand(-1, -1, chunks))
        bits = ancestors.gather(1, winner) | (1 << (step + 1))
        token = flat[:, :, 0].gather(1, (depth - 1) * width + rank)
        valid = valid & torch.isfinite(score[:, 0])
        metadata[:, step].copy_(torch.cat((token.long(), parent - 1, depth, bits), dim=1))
        tokens[:, step:step+1].copy_(token)
        sibling_ok = rank + 1 < width
        sibling_edge = values.gather(1, ((depth - 1) * width + rank + 1).clamp(max=depth_count*width-1))
        weights = rank_weights.index_select(0, (depth.reshape(-1) - 1).clamp(max=depth_count - 1))
        # Exhausted sibling lanes cannot win except on invalid proposals. Keep
        # their keys in the exact encoding range even in that case.
        sibling_path = path + weights[:, None, :] * sibling_ok[:, :, None]
        scores = torch.where(hit, torch.where(sibling_ok, parent_score + sibling_edge, -float('inf')), scores)
        ranks = torch.where(hit, rank + 1, ranks)
        rank_paths = torch.where(hit[:, :, None], sibling_path, rank_paths)
        child_edge = values.gather(1, (depth * width).clamp(max=depth_count*width-1))
        child = lanes == step + 1
        scores = torch.where(child, torch.where(depth < depth_count, score + child_edge, -float('inf')), scores)
        depths = torch.where(child, depth + 1, depths); ranks = torch.where(child, 0, ranks)
        parents = torch.where(child, step + 1, parents)
        parent_scores = torch.where(child, score, parent_scores)
        rank_paths = torch.where(child[:, :, None], path, rank_paths)
        ancestors = torch.where(child, bits, ancestors)
    status.copy_(valid.to(status.dtype))


@triton.jit
def _tree_mask(Meta, Mask, MAX_N: tl.constexpr, STRIDE: tl.constexpr, C: tl.constexpr,
               BATCHED: tl.constexpr = False, Offsets=None):
    N = MAX_N
    if BATCHED:
        row = tl.program_id(0)
        Mask += row * STRIDE * STRIDE
        if Offsets is not None:
            start = tl.load(Offsets + row)
            end = tl.load(Offsets + row + 1)
            Meta += (start - row) * 4
            N = end - start - 1
        else:
            Meta += row * N * 4
    q = tl.arange(0, C)
    k = tl.arange(0, C)
    bits = tl.load(Meta + (q - 1) * 4 + 3, (q > 0) & (q <= N), 1).to(tl.uint32)
    blocked = (bits[:, None] & (tl.full((), 1, tl.uint32) << k[None, :])) == 0
    tl.store(Mask + q[:, None] * STRIDE + k[None, :], blocked,
             (q[:, None] <= N) & (k[None, :] <= N))


@triton.jit
def _wide_tree_mask(MetaWords, Mask, N: tl.constexpr, STRIDE: tl.constexpr):
    q = tl.arange(0, 64)
    k = tl.arange(0, 64)
    live = (q > 0) & (q <= N)
    words = MetaWords + (q - 1) * 8 + 6
    low = tl.load(words, live, 1).to(tl.uint32)
    high = tl.load(words + 1, live, 0).to(tl.uint32)
    bits = tl.where(k[None, :] < 32, low[:, None], high[:, None])
    blocked = (bits & (tl.full((), 1, tl.uint32) << (k[None, :] % 32))) == 0
    tl.store(Mask + q[:, None] * STRIDE + k[None, :], blocked,
             (q[:, None] <= N) & (k[None, :] <= N))


@triton.jit
def _walk_tree(Meta, Input, Prediction, Output, Path, Sampled, Rejected, Status,
               MAX_N: tl.constexpr, OUT: tl.constexpr, C: tl.constexpr,
               BATCHED: tl.constexpr = False, Offsets=None):
    N = MAX_N
    start = 0
    if BATCHED:
        request = tl.program_id(0)
        offset = request * (MAX_N + 1)
        if Offsets is not None:
            start = tl.load(Offsets + request)
            end = tl.load(Offsets + request + 1)
            N = end - start - 1
            offset = start
            Meta += (start - request) * 4
        else:
            Meta += request * MAX_N * 4
        Input += offset
        Prediction += offset
        Output += request * OUT
        Path += offset
        Sampled += request
        Rejected += request
        Status += request
    lane = tl.arange(0, C)
    parents = tl.load(Meta + lane * 4 + 1, lane < N, -2).to(tl.int32) + 1
    expected = tl.load(Meta + lane * 4, lane < N, -1)
    actual = tl.load(Input + lane + 1, lane < N, -1)
    valid = tl.min(tl.where(lane < N, expected == actual, True).to(tl.int32), 0)
    tl.store(Status, valid)
    tl.store(Output + lane, -1, lane < OUT)
    tl.store(Path + lane, start + lane, lane <= N)
    terminal = tl.full((), 0, tl.int32)
    accepted = tl.full((), 0, tl.int32)
    active = tl.full((), True, tl.int1)
    for step in tl.static_range(MAX_N + 1):
        token = tl.load(Prediction + terminal)
        child = tl.min(tl.where((lane < N) & (parents == terminal) & (actual == token), lane + 1, N + 1), 0)
        tl.store(Output + step, token, active)
        follows = active & (child <= N)
        tl.store(Path + step + 1, start + child, follows)
        accepted += follows.to(tl.int32)
        terminal = tl.where(follows, child, terminal)
        active = follows
    tl.store(Sampled, accepted + 1)
    tl.store(Rejected, N - accepted)


@triton.jit
def _compact_kv(Key, Value, Slots, Path, Length, N: tl.constexpr, H: tl.constexpr,
                 C: tl.constexpr, F: tl.constexpr, BATCHED: tl.constexpr = False,
                 Offsets=None):
    start = 0
    if BATCHED:
        request = tl.program_id(1)
        if Offsets is not None:
            start = tl.load(Offsets + request)
            Path += start
        else:
            Slots += request * N
            Path += request * N
        Length += request
    # Each program owns a disjoint feature slice and snapshots ALL source rows
    # before any destination write. Overlapping source/destination slots are safe.
    row = tl.arange(0, C)
    feat = tl.program_id(0) * F + tl.arange(0, F)
    length = tl.load(Length)
    read_mask = row < N
    if Offsets is not None:
        read_mask = row < length
    path = tl.load(Path + row, read_mask, 0)
    moved = tl.sum(((row < length) & (path != start + row)).to(tl.int32), 0) > 0
    if moved:
        src = tl.load(Slots + path, row < length, 0)
        dst = tl.load(Slots + start + row, row < length, 0)
        mask = (row[:, None] < length) & (feat[None, :] < H)
        keys = tl.load(Key + src[:, None] * H + feat[None, :], mask, 0)
        values = tl.load(Value + src[:, None] * H + feat[None, :], mask, 0)
        tl.store(Key + dst[:, None] * H + feat[None, :], keys, mask)
        tl.store(Value + dst[:, None] * H + feat[None, :], values, mask)


class DeviceTreeLayout:
    device_tree = True

    def __init__(self, metadata):
        self.metadata = metadata
        self.parents = metadata[:, 1]
        self.depths = metadata[:, 2]
        self.tokens = metadata[:, 0]

    def truncate(self, count):
        if not 0 <= count <= len(self.parents):
            raise ValueError("Scheduled tree count exceeds device proposal")
        return DeviceTreeLayout(self.metadata[:count])

    def fill_mask(self, mask):
        n = len(self.parents)
        if n < 32:
            _tree_mask[(1,)](self.metadata, mask, n, mask.stride(0), triton.next_power_of_2(n + 1))
        else:
            # Read the int64 mask as two uint32 words on little-endian A2.
            _wide_tree_mask[(1,)](self.metadata.view(torch.int32), mask, n, mask.stride(0))


def construct_tree(packed, metadata, tokens, status):
    if packed.shape[0] != 1:
        raise ValueError("Device tree pipeline requires one request")
    build_position_tree_tensor(packed, metadata, tokens, status)


def walk_tree(tree, inputs, predictions, output_width, return_status=False):
    n = len(tree.parents)
    output = torch.empty((1, output_width), device=inputs.device, dtype=torch.int32)
    path = torch.empty(n + 1, device=inputs.device, dtype=torch.int64)
    sampled = torch.empty(1, device=inputs.device, dtype=torch.int32)
    rejected = torch.empty_like(sampled)
    status = torch.empty_like(sampled)
    _walk_tree[(1,)](tree.metadata, inputs, predictions, output, path, sampled, rejected, status,
                    n, output_width, triton.next_power_of_2(max(n + 1, output_width)))
    if return_status:
        return output, path, sampled, rejected, status
    torch._assert_async(status.bool().all(), "Scheduled tokens do not match device tree")
    return output, path, sampled, rejected


def compact_device_caches(catlass, caches, path, length):
    if not catlass.addresses_ready:
        raise RuntimeError("Device commit requires current physical slot addresses")
    n = path.numel()
    for key, value in caches:
        factor = catlass._page_stride_multiplier(key)
        if factor != catlass._page_stride_multiplier(value):
            raise ValueError("K/V stride mismatch")
        slots = catlass.address_buffers[factor][1]
        _compact_kv[(8,)](key, value, slots, path, length, n, 1024,
                          triton.next_power_of_2(n), 128)

def walk_tree_batch(metadata, inputs, predictions, output_width):
    batch, n, _ = metadata.shape
    output = torch.empty((batch, output_width), device=inputs.device, dtype=torch.int32)
    path = torch.empty((batch, n + 1), device=inputs.device, dtype=torch.int64)
    sampled = torch.empty(batch, device=inputs.device, dtype=torch.int32)
    rejected = torch.empty_like(sampled); status = torch.empty_like(sampled)
    _walk_tree[(batch,)](metadata, inputs, predictions, output, path, sampled, rejected, status,
                         n, output_width, triton.next_power_of_2(max(n + 1, output_width)), True)
    return output, path, sampled, rejected, status


def compact_batch_caches(caches, addresses, path, lengths):
    from vllm_ascend.worker.v2.spec_decode.tree_catlass import CatlassTreeAttention
    batch, count = path.shape
    for key, value in caches:
        factor = CatlassTreeAttention._page_stride_multiplier(key)
        if factor != CatlassTreeAttention._page_stride_multiplier(value):
            raise ValueError('K/V stride mismatch')
        _compact_kv[(8, batch)](key, value, addresses[factor], path, lengths,
                               count, 1024, triton.next_power_of_2(count), 128, True)


def fill_uniform_tree_masks(metadata, masks):
    batch, nodes, _ = metadata.shape
    _tree_mask[(batch,)](metadata, masks, nodes, masks.stride(1),
                         triton.next_power_of_2(nodes + 1), True)


def fill_ragged_tree_masks(nodes, offsets, masks, query_capacity):
    # Specialize at the configured capacity. The device offsets determine
    # exactly which mask cells are valid for each request.
    batch = offsets.numel() - 1
    _tree_mask[(batch,)](nodes, masks, query_capacity - 1, masks.stride(1),
                         triton.next_power_of_2(query_capacity), True, offsets)


def walk_ragged_trees(nodes, offsets, inputs, predictions, width):
    batch = offsets.numel() - 1
    output = torch.empty((batch, width), device=inputs.device, dtype=torch.int32)
    path = torch.empty(inputs.numel(), device=inputs.device, dtype=torch.int64)
    sampled = torch.empty(batch, device=inputs.device, dtype=torch.int32)
    rejected = torch.empty_like(sampled)
    status = torch.empty_like(sampled)
    _walk_tree[(batch,)](
        nodes, inputs, predictions, output, path, sampled, rejected, status,
        width - 1, width, triton.next_power_of_2(width), True, offsets,
    )
    return output, path, sampled, rejected, status


def compact_ragged_caches(caches, catlass, addresses, path, lengths, offsets, query_capacity):
    batch = offsets.numel() - 1
    for key, value in caches:
        factor = catlass._page_stride_multiplier(key)
        if factor != catlass._page_stride_multiplier(value):
            raise ValueError("K/V stride mismatch")
        _compact_kv[(8, batch)](
            key, value, addresses[factor], path, lengths, query_capacity, 1024,
            triton.next_power_of_2(query_capacity), 128, True, offsets,
        )
