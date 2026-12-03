# SPDX-License-Identifier: Apache-2.0
"""Keep the eager tree control plane identical across tensor-parallel ranks."""


class TreeTPControl:
    def __init__(self, group):
        self.group = group

    @property
    def is_driver(self):
        return self.group.rank_in_group == 0

    def run(self, function):
        # Only TP rank zero draws random tokens or constructs/prunes the tree.
        # Followers still execute all target forwards and logits collectives.
        value = None
        if self.is_driver:
            try:
                value = (True, function())
            except Exception as exc:
                # Release followers waiting at this control-plane collective.
                value = (False, f"{type(exc).__name__}: {exc}")
        ok, payload = self.group.broadcast_object(value, src=0)
        if not ok:
            raise RuntimeError(f"Tree TP driver failed: {payload}")
        return payload
