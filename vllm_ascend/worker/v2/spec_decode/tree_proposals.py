# SPDX-License-Identifier: Apache-2.0
"""Reference position tree built from frozen Domino candidates."""

import heapq
import math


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
