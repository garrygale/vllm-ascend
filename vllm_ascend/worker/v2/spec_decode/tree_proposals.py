# SPDX-License-Identifier: Apache-2.0
"""Shared, dependency-free tree pruning for the worker and experiment driver."""

import heapq
import math
from collections import Counter


def prune_tree(tree, budget):
    """Select highest product-score nodes from the per-depth retained candidate pool.

    Budget includes anchor. All scores use original full-vocabulary normalizers;
    probability mass is never renormalized after either pruning operation.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer including anchor")
    width = tree["width"]
    nodes = [{"id": 0, "parent_id": -1, "token_id": tree["anchor_token_id"],
              "depth": 0, "score": 0.0, "source_id": 0}]
    by_id = {0: nodes[0]}
    for level in tree["levels"]:
        for node_id, flat, stored_score in zip(
            level["node_ids"], level["selected_candidate_indices"], level["selected_path_logprobs"], strict=True,
        ):
            parent_slot, child_slot = divmod(flat, width)
            parent = by_id[level["parent_node_ids"][parent_slot]]
            token = level["candidate_token_ids"][parent_slot][child_slot]
            score = (parent["score"] + level["candidate_logits"][parent_slot][child_slot]
                     - level["parent_logsumexp"][parent_slot])
            if (not math.isfinite(score) or score > parent["score"] + 1e-5
                    or not math.isclose(score, stored_score, abs_tol=1e-5, rel_tol=1e-5)):
                raise ValueError("Invalid full-vocabulary cumulative log probability")
            if node_id in by_id or level["depth"] != parent["depth"] + 1:
                raise ValueError("Invalid tree IDs or depth")
            node = {"id": node_id, "parent_id": parent["id"], "token_id": token,
                    "depth": level["depth"], "score": min(score, parent["score"]), "source_id": node_id}
            by_id[node_id] = node
            nodes.append(node)
    selected = [nodes[0]] + sorted(nodes[1:], key=lambda n: (-n["score"], n["depth"], n["id"]))[:budget - 1]
    selected.sort(key=lambda n: (n["depth"], n["id"]))
    mapping = {n["id"]: i for i, n in enumerate(selected)}
    result = []
    for i, node in enumerate(selected):
        parent = mapping[node["parent_id"]] if i else -1
        result.append({**node, "id": i, "parent_id": parent})
    return {
        "budget": budget, "budget_includes_anchor": True, "candidate_node_count": len(nodes),
        "selected_count": len(result), "selected_draft_count": len(result) - 1,
        "saturated": budget > len(nodes), "nodes": result,
        "nodes_by_depth": dict(sorted(Counter(n["depth"] for n in result).items())),
        "rule": f"product_on_retained_tree{width}", "true_target_optimality_claimed": False,
    }


# prune_candidates: Copyright (c) 2025 sgl-project, MIT.
# See TREE_PROPOSALS_LICENSE.
def prune_candidates(parent_scores, token_ids, logits, logsumexp, width=8):
    """Select flattened proposals using full-vocabulary cumulative log-p.

    Ties within the candidate set use parent slot, then token ID.
    """
    candidates = []
    for parent, (ids, values, normalizer) in enumerate(zip(token_ids, logits, logsumexp)):
        for child, (token, value) in enumerate(zip(ids, values)):
            score = parent_scores[parent] + value - normalizer
            if not math.isfinite(score):
                raise ValueError("Non-finite tree proposal score")
            candidates.append((score, parent, token, parent * width + child))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected = candidates[:width]
    return [item[3] for item in selected], [item[0] for item in selected]



def build_position_tree(levels, budget):
    """Budgeted Cartesian tree from frozen greedy-chain position distributions.

    Lazy siblings avoid materializing width**depth paths. Scores are sums of
    candidate log probabilities; ties prefer depth then candidate-rank path.
    Returns draft nodes only, with parent 0 denoting the anchor.
    """
    if type(budget) is not int or budget < 2 or not levels:
        raise ValueError("Invalid position-tree budget or levels")
    rows = []
    for level in levels:
        if not level:
            raise ValueError("Empty position candidate row")
        row = []
        for candidate in level:
            if len(candidate) == 2:
                token, score = candidate
            else:
                token, value, normalizer = candidate
                score = value - normalizer
            if (not math.isfinite(score) or score > 1e-5 or
                    not math.isfinite(token) or token < 0 or int(token) != token):
                raise ValueError("Invalid position candidate")
            row.append((int(token), min(score, 0.0)))
        if any(a[1] < b[1] for a, b in zip(row, row[1:])):
            raise ValueError("Position candidates must be score sorted")
        if len({t for t, _ in row}) != len(row):
            raise ValueError("Duplicate position candidates")
        rows.append(row)
    heap = []
    def push(path, parent_score):
        score = parent_score + rows[len(path) - 1][path[-1]][1]
        heapq.heappush(heap, (-score, len(path), path, parent_score))
    push((0,), 0.0)
    indices = {(): 0}
    nodes = []
    while heap and len(nodes) < budget - 1:
        negative, depth, path, parent_score = heapq.heappop(heap)
        score = -negative
        indices[path] = len(nodes) + 1
        nodes.append(dict(parent_id=indices[path[:-1]], depth=depth,
                          token_id=rows[depth - 1][path[-1]][0], score=score))
        if path[-1] + 1 < len(rows[depth - 1]):
            push(path[:-1] + (path[-1] + 1,), parent_score)
        if depth < len(rows):
            push(path + (0,), score)
    if len(nodes) != budget - 1:
        raise ValueError("Position candidate tree cannot fill verification budget")
    return nodes
