from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial.distance import cdist


def _normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def _tokens(name):
    text = unicodedata.normalize("NFKC", name).casefold()
    words = set(re.findall(r"[^\W_]+", text))
    pieces = {part for w in words if len(w) >= 4 for part in (w[:4], w[-4:])}
    return sorted({"w:" + w for w in words} | {"g:" + p for p in pieces})


def _incidence(names, vocab):
    rows, cols = [], []
    for i, name in enumerate(names):
        for tok in _tokens(name):
            if tok in vocab:
                rows.append(i)
                cols.append(vocab[tok])
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names), len(vocab)))


def _estimate(source, profiles, target=None):
    own = target is None
    dst = source if own else target
    degree = np.diff(source.indptr)[:, None] if own else 0
    count = dst @ np.asarray(source.sum(axis=0)).T - degree
    estimate = np.empty((dst.shape[0], profiles.shape[1]), dtype=np.float64)
    for j in range(0, profiles.shape[1], 64):
        x = profiles[:, j:j + 64]
        totals = dst @ (source.T @ x)
        if own:
            totals -= degree * x
        estimate[:, j:j + 64] = totals / np.maximum(count, 1)
    estimate[count[:, 0] == 0] = profiles.mean(axis=0)
    return estimate


def _cooccurrence(s, o, n, spec_dim, seed):
    adj = csr_matrix((np.ones(len(s)), (s, o)), shape=(n, n))
    adj = adj + adj.T
    norm = diags(1.0 / np.sqrt(np.asarray(adj.sum(axis=1)).ravel()))
    adj = norm @ adj @ norm
    rank = min(n, spec_dim)
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(adj @ rng.standard_normal((n, rank)))
    for _ in range(6):
        q, _ = np.linalg.qr(adj.T @ q)
        q, _ = np.linalg.qr(adj @ q)
    u, values, _ = np.linalg.svd((adj.T @ q).T, full_matrices=False)
    return _normalize((q @ u) * np.sqrt(values)[None, :])


def _centers(x, labels, k):
    membership = csr_matrix((np.ones(len(x)), (labels, np.arange(len(x)))),
                            shape=(k, len(x)))
    count = np.bincount(labels, minlength=k)
    return (membership @ x) / np.maximum(count[:, None], 1), count


def balanced_kmeans(x, k, seed, iters=8):
    n = len(x)
    if not 1 <= k <= n or iters < 1:
        raise ValueError("Require 1 <= K <= number of training entities and iters >= 1")
    if k == 1:
        return np.zeros(n, dtype=np.int64), x.mean(axis=0, keepdims=True)

    rng = np.random.default_rng(seed)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    centers[0] = x[rng.integers(n)]
    nearest = np.full(n, np.inf)
    for i in range(1, k):
        dist = cdist(x, centers[i-1:i], metric="sqeuclidean")[:, 0]
        nearest = np.minimum(nearest, dist)
        total = nearest.sum()
        centers[i] = x[rng.choice(n, p=nearest / total) if total > 0 else i]

    for _ in range(8):
        labels = cdist(x, centers, metric="sqeuclidean").argmin(axis=1)
        new, count = _centers(x, labels, k)
        new[count == 0] = centers[count == 0]
        if np.array_equal(new, centers):
            break
        centers = new

    capacity = np.full(k, n // k, dtype=np.int64)
    capacity[:n % k] += 1
    previous = None
    for _ in range(iters):
        dists = cdist(x, centers, metric="sqeuclidean")
        best = np.partition(dists, 1, axis=1)[:, :2]
        order = np.argsort(best[:, 0] - best[:, 1], kind="stable")
        labels = np.empty(n, dtype=np.int64)
        left = capacity.copy()
        for i in order:
            c = dists[i].argmin()
            labels[i] = c
            left[c] -= 1
            if left[c] == 0:
                dists[:, c] = np.inf
        centers, _ = _centers(x, labels, k)
        if previous is not None and np.array_equal(previous, labels):
            break
        previous = labels
    return labels, centers


def _fit_book(x, k, seed, random_codes):
    if random_codes:
        labels = np.random.default_rng(seed).permutation(len(x)) % k
        return labels, _centers(x, labels, k)[0]
    return balanced_kmeans(x, k, seed)


def _community_input(community, role, role_centers, labels, beta):
    if beta == 0:
        return _normalize(community)
    residual = _normalize(role - role_centers[labels])
    return _normalize(np.concatenate([community, beta * residual], axis=1))


def _random_ids(names, seed, k):
    def draw(name):
        value = f"{seed}:{name}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "big") % k

    return np.fromiter(map(draw, names), dtype=np.int64, count=len(names))


def _transform(fit, names):
    if not names:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    first, second = fit["role_centers"], fit["community_centers"]
    if fit["random_codes"]:
        return (_random_ids(names, fit["seed"], len(first)),
                _random_ids(names, fit["seed"] + 101, len(second)))
    vocab, profiles = fit["vocabulary"], fit["profiles"]
    if fit["tau"] > 0:
        source = _incidence(fit["source_names"], vocab)
        smooth = fit["tau"] * _estimate(source, profiles, _incidence(names, vocab))
    else:
        smooth = np.zeros((len(names), profiles.shape[1]))
    d = fit["role_dim"]
    role, community = _normalize(smooth[:, :d]), _normalize(smooth[:, d:])
    c1 = cdist(role, first, metric="sqeuclidean").argmin(axis=1)
    y = _community_input(community, role, first, c1, fit["beta"])
    c2 = cdist(y, second, metric="sqeuclidean").argmin(axis=1)
    return c1, c2


def _pack(fit, names, freq, c1, c2):
    lex = _incidence(names, fit["vocabulary"]).tocoo()
    return {
        "k1": len(fit["role_centers"]), "k2": len(fit["community_centers"]),
        "c1": c1.astype(np.int64), "c2": c2.astype(np.int64),
        "train_freq": freq.astype(np.float32),
        "lex_ent_idx": lex.row.astype(np.int64), "lex_word_idx": lex.col.astype(np.int64),
        "num_words": max(1, len(fit["vocabulary"])), "fit": fit,
    }


def build_semantic_codes(
    entity_names, num_relations, train_quads, k1=None, k2=None,
    tau=5.0, beta=0.35, spec_dim=64, seed=2026, use_names=True, random_codes=False,
):
    names = tuple(entity_names)
    quads = np.asarray(train_quads)
    if quads.ndim != 2 or quads.shape[1] != 4 or not len(quads):
        raise ValueError("Expected non-empty forward training quadruples (s, r, o, t)")
    if quads.dtype.kind not in "iu" or num_relations < 1 or spec_dim < 1:
        raise ValueError("Require integer quadruples and positive relation/embedding dimensions")
    if not np.isfinite([tau, beta]).all() or tau < 0 or beta < 0:
        raise ValueError("tau and beta must be finite and non-negative")
    if not use_names:
        tau = 0.0
    n = len(names)
    s, r, o = quads[:, :3].astype(np.int64, copy=False).T
    if min(s.min(), r.min(), o.min()) < 0 or max(s.max(), o.max()) >= n or r.max() >= num_relations:
        raise ValueError("Training IDs out of range. Supply forward relations only")
    freq = np.bincount(s, minlength=n) + np.bincount(o[s != o], minlength=n)
    seen, unseen = np.flatnonzero(freq), np.flatnonzero(freq == 0)
    m = len(seen)
    k1, k2 = (min(64, m) if k is None else k for k in (k1, k2))
    if not all(isinstance(k, (int, np.integer)) and 1 <= k <= m for k in (k1, k2)):
        raise ValueError(f"Choose --k1 and --k2 in [1, {m}] for this training split")

    lookup = np.full(n, -1, dtype=np.int64)
    lookup[seen] = np.arange(m)
    s, o = lookup[s], lookup[o]
    role_dim = 2 * num_relations
    role = np.zeros((m, role_dim), dtype=np.float64)
    np.add.at(role, (s, r), 1)
    np.add.at(role, (o, r + num_relations), 1)
    role /= role.sum(axis=1, keepdims=True)
    community = _cooccurrence(s, o, m, spec_dim, seed)
    profiles = np.concatenate([role, community], axis=1)
    source_names = tuple(names[i] for i in seen)
    tokens = sorted({tok for name in source_names for tok in _tokens(name)})
    vocab = {tok: index for index, tok in enumerate(tokens)}

    smooth = freq[seen, None] * profiles
    if tau > 0:
        smooth += tau * _estimate(_incidence(source_names, vocab), profiles)
    role = _normalize(smooth[:, :role_dim])
    community = _normalize(smooth[:, role_dim:])
    first, first_centers = _fit_book(role, k1, seed, random_codes)
    y = _community_input(community, role, first_centers, first, beta)
    second, second_centers = _fit_book(y, k2, seed + 101, random_codes)

    fit = dict(source_names=source_names, vocabulary=vocab, profiles=profiles,
               role_dim=role_dim, role_centers=first_centers, community_centers=second_centers,
               tau=float(tau), beta=float(beta), seed=int(seed), random_codes=bool(random_codes))
    c1, c2 = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    c1[seen], c2[seen] = first, second
    c1[unseen], c2[unseen] = _transform(fit, tuple(names[i] for i in unseen))
    return _pack(fit, names, freq, c1, c2)


def transfer_semantic_codes(source_pack, entity_names):
    names = tuple(entity_names)
    fit = source_pack["fit"]
    c1, c2 = _transform(fit, names)
    return _pack(fit, names, np.zeros(len(names)), c1, c2)
