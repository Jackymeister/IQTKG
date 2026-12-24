"""Deterministic seeding and checkpoint/JSON I/O utilities."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def seed_everything(seed: int = 2026) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Any) -> None:
    """Atomically write a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_checkpoint(path: Path, state_dict: Dict[str, torch.Tensor]) -> None:
    """Atomically save a pure tensor state dictionary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_tensors = {k: v.detach().cpu() for k, v in state_dict.items()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(clean_tensors, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    """Load a pure tensor state dictionary."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def average_state_dicts(paths: List[Path], map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    """Compute elementwise average across saved state dictionaries (validation-selected SWA)."""
    sds = [load_checkpoint(p, map_location=map_location) for p in paths]
    avg: Dict[str, torch.Tensor] = {}
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = v0.float().clone()
            for sd in sds[1:]:
                acc.add_(sd[k].float())
            acc.div_(float(len(sds)))
            avg[k] = acc.to(v0.dtype)
        else:
            avg[k] = v0.clone()
    return avg
