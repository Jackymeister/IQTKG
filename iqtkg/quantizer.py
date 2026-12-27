from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
import torch


TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def tokenize_entity_names(entity_names: List[str]) -> Dict[str, object]:
    vocab: Dict[str, int] = {}

    def get_wid(token: str) -> int:
        wid = vocab.get(token)
        if wid is None:
            wid = len(vocab)
            vocab[token] = wid
        return wid

    ent_idx: List[int] = []
    word_idx: List[int] = []

    for eid, raw_name in enumerate(entity_names):
        seen_tokens = set()
        parts = [p for p in TOKEN_SPLIT_RE.split(raw_name.strip().lower()) if len(p) >= 2]
        for tok in parts:
            seen_tokens.add(tok)
            if len(tok) >= 4:
                seen_tokens.add(f"pre:{tok[:4]}")
                seen_tokens.add(f"suf:{tok[-4:]}")
        if not seen_tokens and raw_name.strip():
            seen_tokens.add(raw_name.strip().lower())
        for tok in sorted(seen_tokens):
            ent_idx.append(eid)
            word_idx.append(get_wid(tok))

    return {
        "num_words": len(vocab),
        "ent_idx": np.asarray(ent_idx, dtype=np.int64),
        "word_idx": np.asarray(word_idx, dtype=np.int64),
    }


def _row_l2_norm(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > eps, mat / np.maximum(norms, eps), 0.0)


def balanced_kmeans(
    x: np.ndarray,
    k: int,
    seed: int,
    iters: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    k = min(k, n)
    if k <= 1:
        return np.zeros(n, dtype=np.int64), x.mean(axis=0, keepdims=True)

    rng = np.random.default_rng(seed)
    fit_x = (x + rng.normal(scale=1e-7, size=x.shape)).astype(np.float32)

    centers = np.zeros((k, d), dtype=np.float32)
    centers[0] = fit_x[int(rng.integers(0, n))]
    x_norm2 = (fit_x * fit_x).sum(axis=1)
    min_dist_sq = np.maximum(0.0, x_norm2 + float((centers[0] ** 2).sum()) - 2.0 * (fit_x @ centers[0]))
    for c in range(1, k):
        total = float(min_dist_sq.sum())
        if total > 1e-12:
            probs = min_dist_sq / total
            probs /= probs.sum()
            idx = int(rng.choice(n, p=probs))
        else:
            idx = c % n
        centers[c] = fit_x[idx]
        dist_sq = np.maximum(0.0, x_norm2 + float((centers[c] ** 2).sum()) - 2.0 * (fit_x @ centers[c]))
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    for _ in range(8):
        c_norm2 = (centers * centers).sum(axis=1)
        dists = x_norm2[:, None] + c_norm2[None, :] - 2.0 * (fit_x @ centers.T)
        assign = dists.argmin(axis=1)
        counts = np.bincount(assign, minlength=k).astype(np.float32)
        sums = np.zeros((k, d), dtype=np.float32)
        np.add.at(sums, assign, fit_x)
        nonempty = counts > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty, None]

    capacities = np.full(k, n // k, dtype=np.int64)
    capacities[: n % k] += 1
    prev_labels = None
    for _ in range(iters):
        c_norm2 = (centers * centers).sum(axis=1)
        dists = x_norm2[:, None] + c_norm2[None, :] - 2.0 * (fit_x @ centers.T)
        part2 = np.partition(dists, 1, axis=1)
        regret = part2[:, 1] - part2[:, 0]
        row_order = np.argsort(-regret, kind="stable")
        labels = np.full(n, -1, dtype=np.int64)
        rem = capacities.copy()
        for r in row_order.tolist():
            avail = np.flatnonzero(rem > 0)
            best_c = int(avail[dists[r, avail].argmin()])
            labels[r] = best_c
            rem[best_c] -= 1
        sums = np.zeros((k, d), dtype=np.float32)
        np.add.at(sums, labels, fit_x)
        centers = sums / capacities[:, None].astype(np.float32)
        if prev_labels is not None and np.array_equal(labels, prev_labels):
            break
        prev_labels = labels.copy()

    return labels, centers.astype(np.float64)


def _lexical_pool_and_smooth(
    profiles: np.ndarray,
    train_freq: np.ndarray,
    ent_word_mat: csr_matrix,
    smoothing: float,
) -> np.ndarray:
    seen_mask = (train_freq > 0).astype(np.float64)
    train_mean = (
        profiles[train_freq > 0].mean(axis=0, keepdims=True)
        if np.any(train_freq > 0)
        else np.zeros((1, profiles.shape[1]), dtype=np.float64)
    )

    if ent_word_mat.shape[1] == 0:
        lex_est = np.repeat(train_mean, profiles.shape[0], axis=0)
    else:
        seen_ew = diags(seen_mask) @ ent_word_mat
        word_counts = np.asarray(seen_ew.sum(axis=0)).reshape(-1)
        has_word = word_counts > 0
        word_sums = seen_ew.T @ profiles
        word_means = np.zeros_like(word_sums)
        word_means[has_word] = word_sums[has_word] / word_counts[has_word, None]

        matched_counts = np.asarray(ent_word_mat @ has_word.astype(np.float64)).reshape(-1)
        lex_sum = ent_word_mat @ word_means
        lex_est = np.where(
            matched_counts[:, None] > 0,
            lex_sum / np.maximum(matched_counts[:, None], 1.0),
            train_mean,
        )

    return _row_l2_norm(train_freq[:, None] * profiles + float(smoothing) * lex_est)


def build_semantic_codes(
    entity_names: List[str],
    num_relations: int,
    train_quads: np.ndarray,
    k1: int = 48,
    k2: int = 48,
    smoothing: float = 5.0,
    residual_weight: float = 0.3,
    comm_dim: int = 64,
    seed: int = 2026,
) -> Dict[str, object]:
    n_ent = len(entity_names)
    lex = tokenize_entity_names(entity_names)
    n_words = int(lex["num_words"])

    role_counts = np.zeros((n_ent, 2 * num_relations), dtype=np.float64)
    np.add.at(role_counts, (train_quads[:, 0], train_quads[:, 1]), 1.0)
    np.add.at(role_counts, (train_quads[:, 2], train_quads[:, 1] + num_relations), 1.0)
    train_freq = role_counts.sum(axis=1)
    x_role = _row_l2_norm(np.log1p(role_counts))

    src = np.concatenate([train_quads[:, 0], train_quads[:, 2]])
    dst = np.concatenate([train_quads[:, 2], train_quads[:, 0]])
    wt = np.ones(len(src), dtype=np.float32)
    adj = coo_matrix((wt, (src, dst)), shape=(n_ent, n_ent)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).squeeze(-1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    norm_adj = (diags(inv_sqrt) @ adj @ diags(inv_sqrt)).tocoo()

    sp_tensor = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack([norm_adj.row, norm_adj.col]), dtype=torch.long),
        torch.as_tensor(norm_adj.data, dtype=torch.float32),
        size=(n_ent, n_ent),
    ).coalesce()
    torch.manual_seed(seed)
    q_rank = min(int(comm_dim), max(4, n_ent - 2))
    u_svd, s_svd, _ = torch.svd_lowrank(sp_tensor, q=q_rank, niter=6)
    x_comm = _row_l2_norm((u_svd * s_svd.sqrt()[None, :]).numpy().astype(np.float64))
    x_comm[train_freq == 0] = 0.0

    ent_word_mat = csr_matrix(
        (np.ones(len(lex["ent_idx"]), dtype=np.float64), (lex["ent_idx"], lex["word_idx"])),
        shape=(n_ent, n_words),
    )
    hat_role = _lexical_pool_and_smooth(x_role, train_freq, ent_word_mat, smoothing=smoothing)
    hat_comm = _lexical_pool_and_smooth(x_comm, train_freq, ent_word_mat, smoothing=smoothing)

    k1_val = int(k1)
    c1, c1_centers = balanced_kmeans(hat_role, k1_val, seed=seed)

    role_residual = _row_l2_norm(hat_role - c1_centers[c1])
    comm_input = _row_l2_norm(np.concatenate([hat_comm, float(residual_weight) * role_residual], axis=1))
    k2_val = int(k2)
    c2, _ = balanced_kmeans(comm_input, k2_val, seed=seed + 1)

    return {
        "k1": int(k1_val),
        "k2": int(k2_val),
        "c1": torch.as_tensor(c1, dtype=torch.long),
        "c2": torch.as_tensor(c2, dtype=torch.long),
        "train_freq": torch.as_tensor(train_freq, dtype=torch.float32),
        "lex_ent_idx": torch.as_tensor(lex["ent_idx"], dtype=torch.long),
        "lex_word_idx": torch.as_tensor(lex["word_idx"], dtype=torch.long),
        "num_words": int(n_words),
    }
