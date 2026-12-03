# SPDX-License-Identifier: Apache-2.0
"""CPU topology contract; node -1 is the already sampled input anchor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NativeTreeLayout:
    parents: tuple[int, ...]
    depths: tuple[int, ...]

    def __post_init__(self):
        if len(self.parents) != len(self.depths):
            raise ValueError("Tree parents/depths length mismatch")
        for node, (parent, depth) in enumerate(zip(self.parents, self.depths)):
            if parent < -1 or parent >= node:
                raise ValueError("Tree must be ancestor-closed and topologically ordered")
            expected = 1 if parent == -1 else self.depths[parent] + 1
            if depth != expected:
                raise ValueError("Tree depth does not match parent")

    @classmethod
    def breadth_first(cls, nodes, branch):
        if type(nodes) is not int or nodes < 1:
            raise ValueError("Native tree needs at least one draft node")
        if type(branch) is not int or branch < 1:
            raise ValueError("tree branch must be a positive integer")
        parents, depths = [], []
        for node in range(nodes):
            parent = node // branch - 1
            parents.append(parent)
            depths.append(1 if parent == -1 else depths[parent] + 1)
        return cls(tuple(parents), tuple(depths))

    def truncate(self, count):
        if not 0 <= count <= len(self.parents):
            raise ValueError("Scheduled tree count exceeds proposal")
        return type(self)(self.parents[:count], self.depths[:count])

    def path(self, node):
        """Return query-row indices: anchor=0, draft node i=i+1."""
        if not -1 <= node < len(self.parents):
            raise ValueError("Invalid terminal node")
        result = []
        while node != -1:
            result.append(node + 1)
            node = self.parents[node]
        return (0, *reversed(result))

    def query_parents(self):
        return (-1, *(parent + 1 for parent in self.parents))

    def visible(self):
        size = len(self.parents) + 1
        return tuple(tuple(j in self.path(i - 1) for j in range(size))
                     for i in range(size))

    def walk(self, tokens, predictions):
        """Follow target-selected tokens, whether sampled or greedy."""
        if len(tokens) != len(self.parents) or len(predictions) != len(tokens) + 1:
            raise ValueError("Tree token/logit count mismatch")
        terminal, accepted = -1, []
        while True:
            next_token = predictions[terminal + 1]
            child = next((i for i, p in enumerate(self.parents)
                          if p == terminal and tokens[i] == next_token), None)
            if child is None:
                return tuple(accepted), next_token, terminal
            accepted.append(child)
            terminal = child


    def greedy_walk(self, tokens, predictions):
        return self.walk(tokens, predictions)


class RequestTrees:
    """Worker-local sidecar keyed by request identity, independent of batch order."""

    def __init__(self):
        self._slots = {}
        self._trees = {}
        self._tokens = {}

    def publish(self, slot, req_id, layout, token_ids=None):
        if token_ids is not None and len(token_ids) != len(layout.parents):
            raise ValueError("Tree proposal token/topology count mismatch")
        self.remove(slot)
        self._slots[slot] = req_id
        self._trees[req_id] = layout
        self._tokens[req_id] = tuple(token_ids) if token_ids is not None else None

    def publish_device(self, slot, req_id, layout):
        self.remove(slot)
        self._slots[slot] = req_id
        self._trees[req_id] = layout
        self._tokens[req_id] = layout.tokens

    def remove(self, slot):
        req_id = self._slots.pop(slot, None)
        if req_id is not None:
            self._trees.pop(req_id, None)
            self._tokens.pop(req_id, None)

    def get(self, req_id, count):
        if not count:
            return NativeTreeLayout((), ())
        if req_id not in self._trees:
            raise ValueError(f"Missing native tree topology for request {req_id}")
        return self._trees[req_id].truncate(count)

    def snapshot(self, req_id, count):
        """Bind immutable topology/tokens before the next proposal overwrites them."""
        layout = self.get(req_id, count)
        if getattr(layout, "device_tree", False):
            # Proposal capture buffers are reused; bind an immutable device copy
            # before the next proposal can overwrite the topology.
            layout = type(layout)(layout.metadata.clone())
            return layout, layout.tokens
        tokens = self._tokens.get(req_id)
        return layout, tokens[:count] if tokens is not None and count else None
