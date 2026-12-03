# SPDX-License-Identifier: Apache-2.0
"""Share verifier slots using draft prefix reach probabilities."""

import torch

from vllm.v1.outputs import DraftTokenIds


def allocate_shared_tree_budget(scores, eligible, budget, budget_per_request=None):
    """Return draft node counts, excluding the anchor of each eligible row.

    Each score is the log reach probability of a node. The input rows are
    ancestor-closed prefixes sorted by nonincreasing score. Maximizing the
    sum of reach probabilities reduces to selecting the highest scores
    across rows. At the cutoff, row-major ties keep each row prefix closed.
    """
    batch, capacity = scores.shape
    flat = scores.reshape(-1)
    candidates = eligible[:, None].expand(-1, capacity).reshape(-1) & torch.isfinite(flat)
    ranked = torch.where(candidates, flat, -float("inf"))
    max_drafts = min(budget, batch * capacity)
    num_eligible = eligible.sum()
    total_budget = budget if budget_per_request is None else num_eligible * budget_per_request
    # Keep the topk width constant across draft graph replays. The on-device
    # eligible count selects the cutoff and excludes padded/prefilling rows.
    requested = (total_budget - num_eligible).clamp(min=0, max=max_drafts)
    best = ranked.topk(max_drafts, sorted=True).values
    cutoff = best.gather(0, (requested - 1).clamp(min=0).reshape(1))
    above = candidates & (ranked > cutoff)
    boundary = candidates & (ranked == cutoff)
    remaining = requested - above.sum()
    tied = boundary & (boundary.to(torch.int32).cumsum(0, dtype=torch.int32) <= remaining)
    return (above | tied).reshape(batch, capacity).sum(dim=1, dtype=torch.int32)


def build_shared_position_trees(
    packed, metadata, tokens, status, counts, eligible, budget, budget_per_request=None,
    *, use_fused_ops=False,
):
    """Rank bounded depth frontiers, then materialize the selected prefixes.

    For any depth, a prefix outside that depth's top capacity cannot win
    against the retained prefixes. Its children cannot improve that rank:
    every prefix at that depth has the same next-position distribution.
    Retaining the best capacity per depth is therefore exact for the frozen
    Domino distributions. Stable ranking preserves depth and lexicographic ties.
    """
    if use_fused_ops:
        from vllm_ascend.worker.v2.spec_decode.tree_device import (
            emit_shared_tree_frontier,
            remap_shared_tree_parents,
        )

    batch, depth_count, width, _ = packed.shape
    capacity = metadata.shape[1]
    device = packed.device
    edges = packed[..., 1]
    if packed.shape[-1] == 3:  # Legacy input from replay tools.
        edges = edges - packed[..., 2]
    valid = torch.isfinite(packed).reshape(batch, -1).all(dim=1)
    valid = valid & torch.isfinite(edges).reshape(batch, -1).all(dim=1)
    valid = valid & (edges <= 1e-5).reshape(batch, -1).all(dim=1)
    edges = torch.where(torch.isfinite(edges), edges.clamp(max=0.0), 0.0)

    scores = torch.zeros((batch, 1), device=device, dtype=torch.float32)
    first = 0
    next_index = 1  # pool slot zero represents the anchor
    score_levels, id_levels, parent_levels, depth_levels = [], [], [], []
    for depth in range(depth_count):
        expanded = (scores[:, :, None] + edges[:, depth, None, :]).reshape(batch, -1)
        keep = min(capacity, expanded.shape[1])
        level_ids = packed[:, depth, :, 0]
        pruned = keep < expanded.shape[1]
        if pruned:
            # Rank by score, break ties by lexicographic expansion order,
            # then restore lexicographic order before the next expansion.
            order = torch.argsort(expanded, dim=1, descending=True, stable=True)[:, :keep]
        else:
            order = torch.arange(keep, device=device)[None, :].expand(batch, -1)
        if use_fused_ops and pruned:
            scores, ids, parents = emit_shared_tree_frontier(expanded, order, level_ids, first)
        else:
            if pruned:
                order = torch.sort(order.to(torch.int32), dim=1).values.long()
            scores = expanded.gather(1, order)
            ids = level_ids.gather(1, order % width).long()
            parents = first + order // width
        score_levels.append(scores)
        id_levels.append(ids)
        parent_levels.append(parents)
        depth_levels.append(torch.full_like(parents, depth + 1))
        first = next_index
        next_index += keep

    pool_scores = torch.cat(score_levels, dim=1)
    order = torch.argsort(pool_scores, dim=1, descending=True, stable=True)[:, :capacity]
    counts.copy_(allocate_shared_tree_budget(
        pool_scores.gather(1, order), eligible, budget, budget_per_request
    ))
    rank = torch.arange(1, capacity + 1, device=device)[None, :].expand(batch, -1)
    selected = rank <= counts[:, None]
    pool_parents = torch.cat(parent_levels, dim=1)
    if use_fused_ops:
        parent = remap_shared_tree_parents(order, pool_parents, counts)
    else:
        inverse = torch.zeros((batch, next_index), device=device, dtype=torch.int64)
        inverse.scatter_(1, order + 1, torch.where(selected, rank, 0))
        parent = inverse.gather(1, pool_parents.gather(1, order))
    depth = torch.cat(depth_levels, dim=1).gather(1, order)
    ids = torch.cat(id_levels, dim=1).gather(1, order)
    root = torch.zeros_like(parent[:, :1])
    parent_links = torch.cat((root, parent), dim=1)
    bits = (torch.ones_like(rank) << rank) | 1
    bits = torch.cat((torch.ones_like(root), bits), dim=1)
    # Pointer jumping doubles the covered parent distance each iteration.
    for _ in range((depth_count - 1).bit_length()):
        bits = bits | bits.gather(1, parent_links)
        parent_links = parent_links.gather(1, parent_links)

    tokens.copy_(torch.where(selected, ids, -1))
    metadata.copy_(torch.stack((tokens.long(), parent - 1, depth, bits[:, 1:]), dim=-1))
    status.copy_((valid | ~eligible).to(status.dtype))


class SharedTreeDraftTransfer:
    """Keep pageable copies out of the hot path; reuse the native output event."""

    def __init__(self, req_ids, host_checks, width, event):
        self.req_ids = list(req_ids)
        self.host_checks = host_checks
        self.width = width
        self.event = event

    def get_draft_token_ids(self):
        # In sync mode the native output has already waited on this event.
        # Waiting here is also safe if the executor reads the result earlier.
        self.event.synchronize()
        counts = self.host_checks[3:].tolist()
        if len(counts) != len(self.req_ids) or any(not 0 <= count <= self.width for count in counts):
            raise RuntimeError("Invalid shared tree draft counts")
        # Native V2 Tree reads real token IDs and topology from worker storage.
        # The scheduler uses these placeholder lists only to carry their lengths.
        return DraftTokenIds(self.req_ids, [[-1] * count for count in counts])
