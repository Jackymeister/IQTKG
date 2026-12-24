"""Semantic quantization of historical interaction patterns into role and community codes.

Fits exclusively on training quadruples and entity names with zero validation/test access.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
import torch


TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def parse_entity_lexical_graph(entity_names: List[str]) -> Dict[str, object]:
    """Parse entity names into a typed entity-token bipartite graph and affiliation links."""
    name_to_eid = {name.strip(): eid for eid, name in enumerate(entity_names)}
    lower_to_eid = {name.strip().lower(): eid for eid, name in enumerate(entity_names)}
    vocab: Dict[str, int] = {}

    def get_wid(token: str) -> int:
        if token not in vocab:
            vocab[token] = len(vocab)
        return vocab[token]

    ent_idx: List[int] = []
    word_idx: List[int] = []
    edge_type: List[int] = []

    role_ent_idx: List[int] = []
    role_word_idx: List[int] = []
    aff_ent_idx: List[int] = []
    aff_word_idx: List[int] = []
    aff_entity_edges: List[Tuple[int, int]] = []

    for eid, raw_name in enumerate(entity_names):
        s = raw_name.strip()
        if "(" in s and ")" in s and s.find("(") < s.rfind(")"):
            b = s.find("(")
            e = s.rfind(")")
            w_role = s[:b].strip().strip("_")
            w_aff = s[b + 1 : e].strip()
            if w_role:
                wid_r = get_wid(f"ROLE::{w_role.lower()}")
                ent_idx.append(eid); word_idx.append(wid_r); edge_type.append(0)
                role_ent_idx.append(eid); role_word_idx.append(wid_r)
                for sub in TOKEN_SPLIT_RE.split(w_role.lower()):
                    if len(sub) >= 2:
                        wid_sub = get_wid(f"SUB::{sub}")
                        ent_idx.append(eid); word_idx.append(wid_sub); edge_type.append(3)
                        role_ent_idx.append(eid); role_word_idx.append(wid_sub)
            if w_aff:
                wid_a = get_wid(f"AFF::{w_aff.lower()}")
                ent_idx.append(eid); word_idx.append(wid_a); edge_type.append(1)
                aff_ent_idx.append(eid); aff_word_idx.append(wid_a)
                for sub in TOKEN_SPLIT_RE.split(w_aff.lower()):
                    if len(sub) >= 2:
                        wid_sub = get_wid(f"SUB::{sub}")
                        ent_idx.append(eid); word_idx.append(wid_sub); edge_type.append(3)
                        aff_ent_idx.append(eid); aff_word_idx.append(wid_sub)
                target_eid = name_to_eid.get(w_aff, lower_to_eid.get(w_aff.lower()))
                if target_eid is not None and target_eid != eid:
                    aff_entity_edges.append((eid, target_eid))
        else:
            wid_exact = get_wid(f"EXACT::{s.lower()}")
            ent_idx.append(eid); word_idx.append(wid_exact); edge_type.append(2)
            aff_ent_idx.append(eid); aff_word_idx.append(wid_exact)
            for sub in TOKEN_SPLIT_RE.split(s.lower()):
                if len(sub) >= 2:
                    wid_sub = get_wid(f"SUB::{sub}")
                    ent_idx.append(eid); word_idx.append(wid_sub); edge_type.append(3)
                    role_ent_idx.append(eid); role_word_idx.append(wid_sub)
                    aff_ent_idx.append(eid); aff_word_idx.append(wid_sub)
                    if len(sub) >= 4:
                        for ng in (sub[:4], sub[-4:]):
                            wid_ng = get_wid(f"NG::{ng}")
                            role_ent_idx.append(eid); role_word_idx.append(wid_ng)
                            aff_ent_idx.append(eid); aff_word_idx.append(wid_ng)

    return {
        "num_words": len(vocab),
        "ent_idx": np.asarray(ent_idx, dtype=np.int64),
        "word_idx": np.asarray(word_idx, dtype=np.int64),
        "edge_type": np.asarray(edge_type, dtype=np.int64),
        "role_ent_idx": np.asarray(role_ent_idx, dtype=np.int64),
        "role_word_idx": np.asarray(role_word_idx, dtype=np.int64),
        "aff_ent_idx": np.asarray(aff_ent_idx, dtype=np.int64),
        "aff_word_idx": np.asarray(aff_word_idx, dtype=np.int64),
        "aff_entity_edges": np.asarray(aff_entity_edges, dtype=np.int64)
        if aff_entity_edges
        else np.zeros((0, 2), dtype=np.int64),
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
    """Deterministic KMeans++ initialization with regret-ordered balanced capacity assignment."""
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


def compute_spectral_k(
    x: np.ndarray,
    k_min: int = 12,
    k_max: int = 96,
    energy_ratio: float = 0.80,
) -> int:
    """Automatic codebook size heuristic via spectral effective rank."""
    xc = np.asarray(x, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) if xc.shape[0] >= xc.shape[1] else (xc @ xc.T)
    eigvals = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    total = float(eigvals.sum())
    if total <= 1e-12:
        return k_min
    p = eigvals / total
    p_pos = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    d_en = int(np.searchsorted(np.cumsum(p), energy_ratio) + 1)
    raw_k = math.sqrt(max(erank, 1.0) * max(float(d_en), 1.0))
    return max(k_min, min(k_max, int(4 * round(raw_k / 4.0))))


def build_semantic_codes(
    entity_names: List[str],
    num_relations: int,
    train_quads: np.ndarray,
    k1: Optional[int] = None,
    k2: Optional[int] = None,
    tau: float = 5.0,
    beta: float = 0.35,
    spec_dim: int = 64,
    seed: int = 2026,
) -> Dict[str, object]:
    """Construct role (c1) and community (c2) semantic codes strictly from training facts."""
    n_ent = len(entity_names)
    lex = parse_entity_lexical_graph(entity_names)
    n_words = int(lex["num_words"])

    # 1. Directed relation-role profile from training quadruples
    roles = np.zeros((n_ent, 2 * num_relations), dtype=np.float64)
    np.add.at(roles, (train_quads[:, 0], train_quads[:, 1]), 1.0)
    np.add.at(roles, (train_quads[:, 2], train_quads[:, 1] + num_relations), 1.0)
    ent_freq = roles.sum(axis=1)

    log_roles = np.log1p(roles)
    doc_freq = (roles > 0).sum(axis=0)
    idf = np.log((1.0 + (ent_freq > 0).sum()) / (1.0 + doc_freq)) + 1.0
    role_tfidf = _row_l2_norm(log_roles * idf[None, :])

    # 2. Co-occurrence spectral community profile
    src = np.concatenate([train_quads[:, 0], train_quads[:, 2]])
    dst = np.concatenate([train_quads[:, 2], train_quads[:, 0]])
    wt = np.ones(len(src), dtype=np.float32)
    aff_edges = lex["aff_entity_edges"]
    if len(aff_edges) > 0:
        src = np.concatenate([src, aff_edges[:, 0], aff_edges[:, 1]])
        dst = np.concatenate([dst, aff_edges[:, 1], aff_edges[:, 0]])
        wt = np.concatenate([wt, np.full(2 * len(aff_edges), 2.0, dtype=np.float32)])

    adj = coo_matrix((wt, (src, dst)), shape=(n_ent, n_ent)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).squeeze(-1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    coo = (diags(inv_sqrt) @ adj @ diags(inv_sqrt)).tocoo()
    sp_tensor = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long),
        torch.as_tensor(coo.data, dtype=torch.float32),
        size=(n_ent, n_ent),
    ).coalesce()
    torch.manual_seed(seed)
    u_svd, s_svd, _ = torch.svd_lowrank(sp_tensor, q=min(spec_dim, max(4, n_ent - 2)), niter=6)
    comm_raw = _row_l2_norm((u_svd * s_svd.sqrt()[None, :]).numpy().astype(np.float64))

    # 3. Lexical profile transfer for sparse and emerging entities (Eq. 1)
    ew_all = csr_matrix((np.ones(len(lex["ent_idx"])), (lex["ent_idx"], lex["word_idx"])), shape=(n_ent, n_words))
    ew_role = csr_matrix((np.ones(len(lex["role_ent_idx"])), (lex["role_ent_idx"], lex["role_word_idx"])), shape=(n_ent, n_words))
    ew_aff = csr_matrix((np.ones(len(lex["aff_ent_idx"])), (lex["aff_ent_idx"], lex["aff_word_idx"])), shape=(n_ent, n_words))

    def lexical_transfer(feat: np.ndarray, primary_bi: csr_matrix) -> np.ndarray:
        obs_w = np.log1p(ent_freq)[:, None]
        cur = feat.copy()
        cur_w = obs_w.copy()
        for mat in (primary_bi, ew_all):
            w_mean = (mat.T @ (cur * cur_w)) / ((mat.T @ cur_w) + 1e-8)
            e_lex = _row_l2_norm((mat @ w_mean) / (np.asarray(mat.sum(axis=1)) + 1e-8))
            alpha = (ent_freq / (ent_freq + tau))[:, None]
            has_obs = (np.linalg.norm(cur, axis=1, keepdims=True) > 1e-8).astype(np.float64)
            cur = _row_l2_norm(alpha * has_obs * cur + (1.0 - alpha * has_obs) * e_lex)
            cur_w = np.maximum(cur_w, (np.linalg.norm(cur, axis=1, keepdims=True) > 1e-8).astype(np.float64) * 0.5)
        return cur

    hat_role = lexical_transfer(role_tfidf, ew_role)
    hat_comm = lexical_transfer(comm_raw, ew_aff)

    rng = np.random.default_rng(seed + 99)
    seen_nz_r = np.linalg.norm(hat_role, axis=1) >= 1e-8
    empty_r = ~seen_nz_r
    if empty_r.any() and seen_nz_r.any():
        prior_r = _row_l2_norm(hat_role[seen_nz_r].mean(axis=0, keepdims=True))[0]
        samp = hat_role[rng.choice(np.flatnonzero(seen_nz_r), size=int(empty_r.sum()), replace=True)]
        hat_role[empty_r] = _row_l2_norm(0.7 * samp + 0.3 * prior_r[None] + np.abs(rng.normal(scale=0.02, size=samp.shape)))

    seen_nz_c = np.linalg.norm(hat_comm, axis=1) >= 1e-8
    empty_c = ~seen_nz_c
    if empty_c.any() and seen_nz_c.any():
        samp_c = hat_comm[rng.choice(np.flatnonzero(seen_nz_c), size=int(empty_c.sum()), replace=True)]
        hat_comm[empty_c] = _row_l2_norm(samp_c + rng.normal(scale=0.05, size=samp_c.shape))

    # 4. Two-stage balanced k-means quantization
    k1_val = int(k1) if k1 is not None else compute_spectral_k(hat_role)
    c1, c1_centers = balanced_kmeans(hat_role, k1_val, seed=seed)

    role_res = _row_l2_norm(hat_role - c1_centers[c1])
    comm_input = _row_l2_norm(np.concatenate([hat_comm, float(beta) * role_res], axis=1))
    k2_val = int(k2) if k2 is not None else compute_spectral_k(comm_input)
    c2, _ = balanced_kmeans(comm_input, k2_val, seed=seed + 101)

    return {
        "k1": int(k1_val),
        "k2": int(k2_val),
        "c1": torch.as_tensor(c1, dtype=torch.long),
        "c2": torch.as_tensor(c2, dtype=torch.long),
        "train_freq": torch.as_tensor(ent_freq, dtype=torch.float32),
        "lex_ent_idx": torch.as_tensor(lex["ent_idx"], dtype=torch.long),
        "lex_word_idx": torch.as_tensor(lex["word_idx"], dtype=torch.long),
        "lex_edge_type": torch.as_tensor(lex["edge_type"], dtype=torch.long),
        "num_words": int(n_words),
    }
