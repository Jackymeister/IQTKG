from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _metadata(value, *, unpack=False):
    if isinstance(value, dict):
        if unpack and set(value) == {"__numpy_array__"}:
            return value["__numpy_array__"].cpu().numpy()
        return {k: _metadata(v, unpack=unpack) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_metadata(v, unpack=unpack) for v in value)
    if isinstance(value, np.ndarray):
        return {"__numpy_array__": torch.from_numpy(np.ascontiguousarray(value))}
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(_metadata(payload), tmp)
    tmp.replace(path)


def load_checkpoint(path, map_location="cpu"):
    return _metadata(torch.load(path, map_location=map_location, weights_only=True), unpack=True)


def dataset_digest(dataset):
    digest = hashlib.sha256()
    for names in (dataset.entity_names, dataset.relation_names):
        digest.update(json.dumps(list(names), ensure_ascii=False).encode("utf-8"))
    for split in (dataset.train_snapshots, dataset.valid_snapshots, dataset.test_snapshots):
        digest.update(np.asarray([len(split)], dtype="<i8").tobytes())
        for snap in split:
            digest.update(np.asarray([snap.timestamp, len(snap.directed_triples)], dtype="<i8").tobytes())
            digest.update(np.asarray(snap.directed_triples, dtype="<i8").tobytes())
    return digest.hexdigest()


def group_by_uncertainty(u, depth, ranks):
    cuts = np.asarray([.2, .4, .6, .8], dtype=u.dtype)
    index = np.searchsorted(cuts, u, side="right")
    result = {}
    for i, label in enumerate(("[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]")):
        mask = index == i
        n = int(mask.sum())
        result[label] = {
            "count": n,
            "mean_depth": float(depth[mask].mean()) if n else None,
            "mrr": {k: float((1.0 / r[mask].astype(np.float64)).mean()) if n else None
                    for k, r in ranks.items()},
        }
    return result


def permute_depths(fixed_ranks, depths, seed, repetitions=1000):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(depths))
    total = np.zeros(2, dtype=np.float64)
    for _ in range(repetitions):
        chosen = fixed_ranks[rng.permutation(depths), idx].astype(np.float64)
        total += [(1.0 / chosen).mean(), (chosen <= 1).mean()]
    return dict(repetitions=repetitions, mrr=float(total[0] / repetitions),
                hits1=float(total[1] / repetitions))
