# SPDX-License-Identifier: Apache-2.0
"""Eager incremental tree operations using native paged caches.

These kernels are deliberately a tensor reference implementation. They do not
re-evaluate historical target layers. Cache gather/commit use two-dimensional
block/offset indexing, preserving padded hybrid-cache block strides.
"""

import torch
import torch.nn.functional as F


def read_slots(cache, slots):
    block_size = cache.shape[1]
    return cache[slots // block_size, slots % block_size]


def write_slots(cache, slots, values):
    block_size = cache.shape[1]
    cache[slots // block_size, slots % block_size] = values


def compact_slots(cache, physical_slots, query_path):
    # Gather first: overlapping A,B,C -> A,C moves must not overwrite sources.
    values = read_slots(cache, physical_slots[query_path]).clone()
    write_slots(cache, physical_slots[:len(query_path)], values)


def incremental_attention(q, k, v, history_k, history_v, visible, scale):
    keys = torch.cat((history_k, k), dim=0)
    values = torch.cat((history_v, v), dim=0)
    repeats = q.shape[1] // keys.shape[1]
    keys = keys.repeat_interleave(repeats, dim=1)
    values = values.repeat_interleave(repeats, dim=1)
    history_mask = torch.ones((q.shape[0], history_k.shape[0]),
                              device=q.device, dtype=torch.bool)
    mask = torch.cat((history_mask, visible), dim=1)
    return F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        keys.transpose(0, 1).unsqueeze(0),
        values.transpose(0, 1).unsqueeze(0),
        attn_mask=mask, scale=scale,
    )[0].transpose(0, 1)


def incremental_gdn(mixed, b, a, layer, parents, conv_history, initial_state, keep_all=True):
    """Return outputs and post-token states; recurrent layout is [H,K,V]."""
    weight = layer.conv1d.weight[:, 0, :].float()
    history_width = weight.shape[-1] - 1
    histories, states, values = [], [], []
    kh = layer.num_k_heads // layer.tp_size
    vh = layer.num_v_heads // layer.tp_size
    kd, vd = layer.head_k_dim, layer.head_v_dim
    for row, parent in enumerate(parents):
        history = conv_history if parent == -1 else histories[parent if keep_all else -1]
        state = initial_state if parent == -1 else states[parent if keep_all else -1]
        window = torch.cat((history, mixed[row:row + 1]), dim=0)
        convolved = (window.float() * weight.T).sum(0)
        if layer.conv1d.bias is not None:
            convolved = convolved + layer.conv1d.bias.float()
        convolved = F.silu(convolved).to(mixed.dtype)
        q, k, v = convolved.split((kh * kd, kh * kd, vh * vd))
        q, k, v = q.reshape(kh, kd), k.reshape(kh, kd), v.reshape(vh, vd)
        q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(mixed.dtype)
        k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(mixed.dtype)
        q = q.repeat_interleave(vh // kh, dim=0).float()
        k = k.repeat_interleave(vh // kh, dim=0).float()
        g = -layer.A_log.float().exp() * F.softplus(a[row].float() + layer.dt_bias.float())
        beta = b[row].float().sigmoid().to(mixed.dtype).float()
        state = state.float() * g.exp()[:, None, None]
        delta = (v.float() - (k[..., None] * state).sum(-2)) * beta[:, None]
        state = state + k[..., None] * delta[:, None, :]
        values.append(((q * kd ** -0.5)[..., None] * state).sum(-2).to(mixed.dtype))
        if not keep_all:
            histories.clear()
            states.clear()
        histories.append(window[-history_width:].clone())
        states.append(state)
    return torch.stack(values), histories, states
