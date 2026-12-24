"""Time-aware filtered full-entity ranking and query-stratum evaluation."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch


@torch.no_grad()
def compute_filtered_ranks(
    logits: torch.Tensor,
    triples: np.ndarray,
    same_time_filter: Dict[Tuple[int, int], List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1-based raw and time-aware filtered ranks over all candidate entities."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, N], got {logits.shape}")
    scores = logits.float()
    targets = torch.as_tensor(triples[:, 2], dtype=torch.long, device=scores.device)
    target_scores = scores.gather(1, targets[:, None])

    greater_raw = (scores > target_scores).sum(dim=1).float()
    equal_raw = (scores == target_scores).sum(dim=1).float() - 1.0
    raw_ranks = (1.0 + greater_raw + 0.5 * equal_raw.clamp_min(0.0)).cpu().numpy()

    masked = scores.clone()
    for i, (s, r, o) in enumerate(triples.tolist()):
        other_true = same_time_filter.get((s, r), [])
        if len(other_true) > 1:
            idx = [t_o for t_o in other_true if t_o != o]
            if idx:
                masked[i, idx] = -float("inf")

    greater_filt = (masked > target_scores).sum(dim=1).float()
    equal_filt = (masked == target_scores).sum(dim=1).float() - 1.0
    filt_ranks = (1.0 + greater_filt + 0.5 * equal_filt.clamp_min(0.0)).cpu().numpy()
    return raw_ranks, filt_ranks


def rank_summary(ranks: np.ndarray) -> Dict[str, float]:
    """Compute MRR and Hits@1/3/10 from 1-based ranks."""
    if len(ranks) == 0:
        return {"count": 0, "mrr": 0.0, "hits1": 0.0, "hits3": 0.0, "hits10": 0.0}
    r = np.asarray(ranks, dtype=np.float64)
    return {
        "count": int(len(r)),
        "mrr": float(np.mean(1.0 / r)),
        "hits1": float(np.mean(r <= 1.0)),
        "hits3": float(np.mean(r <= 3.0)),
        "hits10": float(np.mean(r <= 10.0)),
    }


def full_diagnostic_report(
    filtered_ranks: np.ndarray,
    raw_ranks: np.ndarray,
    tags: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Report overall, directional, novelty, and training-frequency stratum metrics."""
    rs = tags["reasoning_stratum"]
    fs = tags["train_freq_stratum"]
    d = tags["direction"]

    return {
        "overall": rank_summary(filtered_ranks),
        "raw_overall": rank_summary(raw_ranks),
        "by_direction": {
            "forward": rank_summary(filtered_ranks[d == 0]),
            "inverse": rank_summary(filtered_ranks[d == 1]),
        },
        "by_reasoning_difficulty": {
            "exact_sro": rank_summary(filtered_ranks[rs == 0]),
            "pair_only": rank_summary(filtered_ranks[rs == 1]),
            "novel_pair": rank_summary(filtered_ranks[rs == 2]),
        },
        "by_train_frequency": {
            "emerging": rank_summary(filtered_ranks[fs == 0]),
            "few_shot_1_to_5": rank_summary(filtered_ranks[fs == 1]),
            "frequent_gt_5": rank_summary(filtered_ranks[fs == 2]),
        },
    }
