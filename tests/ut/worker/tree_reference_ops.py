# SPDX-License-Identifier: Apache-2.0
"""Eager tree primitives. No vLLM imports, paged-cache writes or global patches."""

import torch
import torch.nn.functional as F

L2_NORM_EPS = 1e-6
ATTENTION_QUERY_CHUNK_SIZE = 128


class TreeLayout:
    """One causal prefix followed by a parent-before-child draft tree."""

    def __init__(self, prefix_length, nodes, device):
        if prefix_length < 1:
            raise ValueError("Need a nonempty prefix")
        self.prefix_length = prefix_length
        self.parents = list(range(-1, prefix_length - 1))
        self.depths = []
        edges = set()
        for i, node in enumerate(nodes):
            parent = node["parent_id"]
            if node["id"] != i or (parent != -1 if i == 0 else not 0 <= parent < i):
                raise ValueError("Invalid tree parent order/root")
            depth = 0 if i == 0 else self.depths[parent] + 1
            if node.get("depth", depth) != depth:
                raise ValueError("Invalid tree depth")
            edge = (parent, node["token_id"])
            if edge in edges or type(node["token_id"]) is not int or node["token_id"] < 0:
                raise ValueError("Invalid or duplicate sibling token")
            edges.add(edge)
            self.depths.append(depth)
            self.parents.append(prefix_length - 1 if i == 0 else prefix_length + parent)
        self.size = len(self.parents)
        self.positions = torch.tensor(
            list(range(prefix_length)) + [prefix_length + d for d in self.depths],
            dtype=torch.long, device=device,
        )
        # Construct on the host, then transfer once (no device scalar reads).
        visibility = []
        for i in range(len(nodes)):
            path, current = [], prefix_length + i
            while current >= prefix_length:
                path.append(current)
                current = self.parents[current]
            visibility.append([True] * prefix_length + [prefix_length + j in path for j in range(len(nodes))])
        self.tree_mask = torch.tensor(visibility, dtype=torch.bool, device=device)
        self.levels = []
        for depth in range(max(self.depths, default=-1) + 1):
            ids = [prefix_length + i for i, d in enumerate(self.depths) if d == depth]
            self.levels.append((
                torch.tensor(ids, dtype=torch.long, device=device),
                torch.tensor([self.parents[i] for i in ids], dtype=torch.long, device=device),
            ))

    def mask(self, start, end):
        rows = torch.arange(start, end, device=self.positions.device)
        cols = torch.arange(self.size, device=self.positions.device)
        visible = cols.unsqueeze(0) <= rows.unsqueeze(1)
        tree_start = max(start, self.prefix_length)
        if end > tree_start:
            visible[tree_start - start:] = self.tree_mask[tree_start - self.prefix_length:end - self.prefix_length]
        return visible


def tree_attention(q, k, v, layout, scale, query_chunk_size=ATTENTION_QUERY_CHUNK_SIZE):
    """GQA attention with bounded temporary memory and exact ancestor visibility.

    Inputs are [tokens, heads, head_dim]. Chunking only splits query rows.
    """
    if q.shape[0] != layout.size or k.shape[0] != layout.size or v.shape[0] != layout.size:
        raise ValueError("Attention token count differs from tree layout")
    if q.shape[1] % k.shape[1] or k.shape[1] != v.shape[1] or query_chunk_size < 1:
        raise ValueError("Invalid GQA heads/query chunk size")
    repeat = q.shape[1] // k.shape[1]
    keys = k.repeat_interleave(repeat, dim=1).transpose(0, 1).float()
    values = v.repeat_interleave(repeat, dim=1).transpose(0, 1).float()
    output = []
    for start in range(0, layout.size, query_chunk_size):
        end = min(start + query_chunk_size, layout.size)
        scores = torch.matmul(q[start:end].transpose(0, 1).float(), keys.transpose(-1, -2)) * scale
        scores.masked_fill_(~layout.mask(start, end).unsqueeze(0), float("-inf"))
        output.append(torch.matmul(scores.softmax(-1), values).transpose(0, 1).to(q.dtype))
    return torch.cat(output)


def tree_conv1d(x, weight, bias, layout):
    """Depthwise causal convolution; siblings never occupy history slots."""
    weight = weight.reshape(weight.shape[0], -1)
    width = weight.shape[1]
    if x.shape != (layout.size, weight.shape[0]):
        raise ValueError("Convolution shape differs from layout/weight")
    history = []
    for node in range(layout.size):
        row, current = [], node
        for _ in range(width):
            row.append(current + 1)  # zero is the padding row
            current = layout.parents[current] if current >= 0 else -1
        history.append(row[::-1])
    indices = torch.tensor(history, dtype=torch.long, device=x.device)
    padded = torch.cat([torch.zeros_like(x[:1]), x])
    # FP32 accumulation followed by SiLU matches causal_conv1d's convention.
    conv = (padded[indices].float() * weight.t().float()).sum(dim=1)
    if bias is not None:
        conv = conv + bias.float()
    return F.silu(conv).to(x.dtype)


def tree_delta_rule(q, k, v, g, beta, layout, prefix_kernel=None):
    """Gated delta rule in [heads, K, V] state layout.

    Process the prefix once. Each tree depth gathers its parents' states,
    updates an independent copy, and publishes states only for its own nodes.
    The optional NPU chunk kernel handles the long causal prefix efficiently.
    """
    if q.shape != k.shape or q.shape[0] != layout.size or v.shape[0] != layout.size:
        raise ValueError("GDN shape differs from layout")
    if v.shape[1] % q.shape[1]:
        raise ValueError("GDN value heads must be a multiple of key heads")
    dtype = q.dtype
    q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + L2_NORM_EPS)).to(dtype)
    k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + L2_NORM_EPS)).to(dtype)
    repeats = v.shape[1] // q.shape[1]
    q = q.repeat_interleave(repeats, dim=1)
    k = k.repeat_interleave(repeats, dim=1)
    prefix = layout.prefix_length
    # Keep states only for the prefix tail and tree nodes, not every prefix token.
    states = torch.zeros((layout.size - prefix + 1, v.shape[1], k.shape[-1], v.shape[-1]),
                         dtype=torch.float32, device=q.device)
    out = torch.empty_like(v)
    scale = k.shape[-1] ** -0.5

    def step(ids, parent_state):
        state = parent_state * g[ids].float().exp()[..., None, None]
        key = k[ids].float()
        delta = (v[ids].float() - (key.unsqueeze(-1) * state).sum(-2)) * beta[ids].float().unsqueeze(-1)
        state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
        value = ((q[ids].float() * scale).unsqueeze(-1) * state).sum(-2)
        return value.to(v.dtype), state

    if prefix_kernel is not None:
        values, state = prefix_kernel(
            q=q[:prefix].unsqueeze(0).contiguous(), k=k[:prefix].unsqueeze(0).contiguous(),
            v=v[:prefix].unsqueeze(0).contiguous(), g=g[:prefix].unsqueeze(0).contiguous(),
            beta=beta[:prefix].unsqueeze(0).contiguous(), scale=scale,
            # The Ascend binding uses initial_state.options() for its final
            # state. The first slot is the zero FP32 state for this prefix.
            initial_state=states[:1], output_final_state=True, use_qk_l2norm_in_kernel=False,
        )
        out[:prefix] = values[0]
        states[0] = state[0]
    else:
        state = states[:1].clone()
        for i in range(prefix):
            value, state = step(slice(i, i + 1), state)
            out[i:i + 1] = value
        states[0] = state[0]
    for ids, parents in layout.levels:
        value, state = step(ids, states[parents - prefix + 1])
        states[ids - prefix + 1] = state
        out[ids] = value
    return out
