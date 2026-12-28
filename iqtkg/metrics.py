from __future__ import annotations

import numpy as np


def _array(values):
    return values.detach().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)


def _exclusions(triples, answers, n):
    groups, rows, cols = {}, [], []
    for i, (s, r, o) in enumerate(triples.tolist()):
        key = (s, r)
        if key not in groups:
            groups[key] = set(answers.get(key, ()))
        for candidate in groups[key]:
            if candidate != o:
                rows.append(i)
                cols.append(candidate)
    cols = np.asarray(cols, dtype=np.int64)
    if np.any((cols < 0) | (cols >= n)):
        raise ValueError("Out-of-range answer ID in time-local filter")
    return np.asarray(rows, dtype=np.int64), cols


def compute_filtered_ranks(logits, triples, same_time_filter) -> tuple[np.ndarray, np.ndarray]:
    triples = _array(triples)
    if logits.ndim != 2 or triples.shape != (len(logits), 3) or triples.dtype.kind not in "iu":
        raise ValueError("Expected [B,N] scores and [B,3] integer triples")
    batch, n = logits.shape
    if n == 0 or np.any((triples[:, 2] < 0) | (triples[:, 2] >= n)):
        raise ValueError("Invalid ranking target")
    tensor_input = hasattr(logits, "detach")
    if tensor_input:
        import torch
        logits = logits.detach()

    ranks = np.empty((2, batch), dtype=np.float64)
    step = max(1, 4_000_000 // n)
    for first in range(0, batch, step):
        block = slice(first, first + step)
        scores = logits[block]
        targets = triples[block, 2].astype(np.int64, copy=False)
        rows, cols = _exclusions(triples[block], same_time_filter, n)
        if tensor_input:
            if not torch.isfinite(scores).all().item():
                raise ValueError("Non-finite ranking logits")
            targets, rows, cols = (
                torch.as_tensor(index, device=scores.device) for index in (targets, rows, cols)
            )
            truth = scores.gather(1, targets[:, None])
        else:
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite ranking logits")
            truth = scores[np.arange(len(scores)), targets][:, None]
        better, tied = scores > truth, scores == truth
        ranks[0, block] = _array(0.5 + better.sum(1) + 0.5 * tied.sum(1))
        if len(rows):
            better[rows, cols] = False
            tied[rows, cols] = False
            ranks[1, block] = _array(0.5 + better.sum(1) + 0.5 * tied.sum(1))
        else:
            ranks[1, block] = ranks[0, block]
    return ranks[0], ranks[1]


def rank_summary(ranks) -> dict:
    r = np.asarray(_array(ranks), dtype=np.float64)
    if r.ndim != 1 or not np.isfinite(r).all() or np.any(r < 1):
        raise ValueError("Expected a vector of finite ranks >= 1")
    return {
        "count": int(len(r)),
        "mrr": float(np.mean(1.0 / r)) if len(r) else None,
        **{f"hits{k}": float(np.mean(r <= k)) if len(r) else None for k in (1, 3, 10)},
    }


def full_diagnostic_report(filtered_ranks, raw_ranks, tags) -> dict:
    f, raw = _array(filtered_ranks), _array(raw_ranks)
    if f.shape != raw.shape or any(_array(x).shape != f.shape for x in tags.values()):
        raise ValueError("Ranking arrays and tag vectors must align by query")
    rs, fs, d = (_array(tags[k]) for k in ("reasoning_stratum", "train_freq_stratum", "direction"))

    def split(values, labels):
        return {name: rank_summary(f[values == i]) for i, name in enumerate(labels)}

    report = {
        "overall": rank_summary(f),
        "raw_overall": rank_summary(raw),
        "by_direction": split(d, ("forward", "inverse")),
        "by_reasoning_difficulty": split(rs, ("exact_sro", "pair_only", "novel_pair")),
        "by_train_frequency": split(fs, ("emerging", "few_shot_1_to_5", "frequent_gt_5")),
    }
    if "holdout" in tags:
        held = _array(tags["holdout"]).astype(bool)
        isolated = _array(tags["isolated_by_holdout"]).astype(bool)
        if np.any((held | isolated) & (fs != 0)):
            raise ValueError("Queries involving removed training entities must be emerging")
        report["held_out"] = rank_summary(f[held])
        report["emerging_without_holdout"] = rank_summary(f[(fs == 0) & ~held])
        report["isolated_by_holdout"] = rank_summary(f[isolated])
    if "support" in tags:
        k = _array(tags["support"])
        report["by_support"] = {str(j): rank_summary(f[k == j]) for j in range(4)}
        report["by_support"]["4+"] = rank_summary(f[k >= 4])
        u = _array(tags["unseen_subject"]).astype(bool)
        v = _array(tags["unseen_target"]).astype(bool)
        left, right = (_array(tags[key]) for key in ("subject_support", "target_support"))
        if any(x.dtype.kind not in "iu" or (x < 0).any() for x in (left, right)):
            raise ValueError("Endpoint support must be a nonnegative fact count")
        subject = u & (~v | (left < right))
        target = v & (~u | (right < left))
        tied = u & v & (left == right)
        expected = np.where(subject | tied, left, np.where(target, right, -1))
        if not np.array_equal(k, expected) or np.any((fs == 0) != (u | v)):
            raise ValueError("Unseen endpoints, support and frequency labels disagree")

        def stratify(masks):
            return {
                str(j): {label: rank_summary(f[mask & (k == j)]) for label, mask in masks.items()}
                for j in (0, 1)
            }

        report["by_unseen_position"] = stratify(dict(subject=subject, target=target, tied=tied))
        report["by_unseen_identity"] = stratify(dict(
            subject_inclusive=u, target_inclusive=v, both=u & v,
            subject_only=u & ~v, target_only=v & ~u))
    return report
