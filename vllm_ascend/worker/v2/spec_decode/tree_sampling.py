# SPDX-License-Identifier: Apache-2.0
"""Target-distribution sampling for flattened tree verification rows."""

import torch


def sample_tree_predictions(sampler, logits, batch, rows):
    """Sample once per parent, using native request seeds and logical positions.

    Siblings may share a random position: only one parent at each depth is
    reachable, and reaching it depends on draws at earlier positions. Off-path
    samples do not advance RNG state. No draft-probability acceptance test is
    needed: every emitted token is sampled from its actual target prefix.
    """
    local_positions = []
    for row, (_, _, _, tree) in enumerate(rows):
        count = int(batch.cu_num_logits_np[row + 1] - batch.cu_num_logits_np[row])
        depths = (0, *tree.depths) if tree.parents else (0,)
        if count != len(depths):
            raise ValueError("Tree sampling logits/topology count mismatch")
        local_positions.extend(depths)
    if logits.shape[0] != len(local_positions):
        raise ValueError("Tree sampling batch/logits count mismatch")
    sampled, _ = sampler.sample(
        logits,
        batch.expanded_idx_mapping,
        batch.idx_mapping,
        batch.idx_mapping_np,
        batch.positions[batch.logits_indices],
        batch.input_ids[batch.logits_indices],
        torch.tensor(local_positions, device=logits.device, dtype=torch.int32),
        return_logprobs=False,
    )
    return sampled.cpu().tolist()
