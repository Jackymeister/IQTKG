"""Chronological TKG dataset loader enforcing strictly causal (< t) evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class TimestampSnapshot:
    timestamp: int
    forward_triples: np.ndarray   # [M, 3] (s, r, o)
    directed_triples: np.ndarray  # [2M, 3] forward (s, r, o) + inverse (o, r + R, s)


class CausalTKGDataset:
    """Loads chronological train/valid/test TKG splits and verifies timestamp ordering."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).resolve()
        for fn in ("entity2id.txt", "relation2id.txt", "train.txt", "valid.txt", "test.txt"):
            fpath = self.data_dir / fn
            if not fpath.exists():
                raise FileNotFoundError(f"Missing required TKG file: {fpath}")

        self.entity_names = self._load_mapping(self.data_dir / "entity2id.txt")
        self.relation_names = self._load_mapping(self.data_dir / "relation2id.txt")
        self.num_entities = len(self.entity_names)
        self.num_relations = len(self.relation_names)
        self.num_directed_relations = 2 * self.num_relations

        raw_train = self._load_quads(self.data_dir / "train.txt")
        raw_valid = self._load_quads(self.data_dir / "valid.txt")
        raw_test = self._load_quads(self.data_dir / "test.txt")

        all_times = np.unique(np.concatenate([raw_train[:, 3], raw_valid[:, 3], raw_test[:, 3]]))
        if not np.all(np.diff(all_times) > 0):
            all_times = np.sort(all_times)
        time_to_idx = {int(t): i for i, t in enumerate(all_times.tolist())}
        self.raw_timestamps = all_times

        raw_train[:, 3] = np.vectorize(time_to_idx.__getitem__)(raw_train[:, 3])
        raw_valid[:, 3] = np.vectorize(time_to_idx.__getitem__)(raw_valid[:, 3])
        raw_test[:, 3] = np.vectorize(time_to_idx.__getitem__)(raw_test[:, 3])

        if raw_train[:, 3].max() >= raw_valid[:, 3].min():
            raise RuntimeError("Non-chronological train/valid split boundary detected.")
        if raw_valid[:, 3].max() >= raw_test[:, 3].min():
            raise RuntimeError("Non-chronological valid/test split boundary detected.")

        self.train_quads = raw_train
        self.valid_quads = raw_valid
        self.test_quads = raw_test

        self.train_entity_freq = np.zeros(self.num_entities, dtype=np.int64)
        np.add.at(self.train_entity_freq, self.train_quads[:, 0], 1)
        np.add.at(self.train_entity_freq, self.train_quads[:, 2], 1)

        self.train_snapshots = self._build_snapshots(self.train_quads)
        self.valid_snapshots = self._build_snapshots(self.valid_quads)
        self.test_snapshots = self._build_snapshots(self.test_quads)

        self.same_time_filters: Dict[int, Dict[Tuple[int, int], List[int]]] = {}
        for snap_list in (self.train_snapshots, self.valid_snapshots, self.test_snapshots):
            for snap in snap_list:
                filt: Dict[Tuple[int, int], List[int]] = {}
                for s, r, o in snap.directed_triples.tolist():
                    filt.setdefault((s, r), []).append(o)
                self.same_time_filters[snap.timestamp] = filt

        self.valid_tags = self._compute_query_tags(self.train_snapshots, self.valid_snapshots)
        self.test_tags = self._compute_query_tags(
            self.train_snapshots + self.valid_snapshots, self.test_snapshots
        )

    @staticmethod
    def _load_mapping(path: Path) -> List[str]:
        items: List[Tuple[int, str]] = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    parts = line.split()
                name, idx_str = parts[0], parts[1]
                items.append((int(idx_str), name))
        items.sort(key=lambda x: x[0])
        if [i for i, _ in items] != list(range(len(items))):
            raise ValueError(f"IDs in {path} are not contiguous 0..N-1")
        return [name for _, name in items]

    @staticmethod
    def _load_quads(path: Path) -> np.ndarray:
        rows = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
        arr = np.asarray(rows, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Malformed quadruple file: {path}")
        return arr

    def _make_directed(self, triples: np.ndarray) -> np.ndarray:
        inv = np.column_stack([triples[:, 2], triples[:, 1] + self.num_relations, triples[:, 0]])
        return np.concatenate([triples, inv], axis=0)

    def _build_snapshots(self, quads: np.ndarray) -> List[TimestampSnapshot]:
        snapshots: List[TimestampSnapshot] = []
        for t in np.unique(quads[:, 3]):
            fwd = quads[quads[:, 3] == t][:, :3]
            snapshots.append(
                TimestampSnapshot(
                    timestamp=int(t),
                    forward_triples=fwd,
                    directed_triples=self._make_directed(fwd),
                )
            )
        return snapshots

    def _compute_query_tags(
        self,
        prior_snapshots: List[TimestampSnapshot],
        eval_snapshots: List[TimestampSnapshot],
    ) -> Dict[str, np.ndarray]:
        """Compute strictly causal pre-t novelty and training-frequency tags."""
        seen_sro = set()
        seen_so = set()
        for snap in prior_snapshots:
            for s, r, o in snap.directed_triples.tolist():
                seen_sro.add((s, r, o))
                seen_so.add((s, o))

        rel_strata: List[int] = []
        train_freq_strata: List[int] = []
        timestamps: List[int] = []
        directions: List[int] = []

        for snap in eval_snapshots:
            m = len(snap.forward_triples)
            for idx, (s, r, o) in enumerate(snap.directed_triples.tolist()):
                if (s, r, o) in seen_sro:
                    rel_strata.append(0)
                elif (s, o) in seen_so:
                    rel_strata.append(1)
                else:
                    rel_strata.append(2)

                min_tr = min(int(self.train_entity_freq[s]), int(self.train_entity_freq[o]))
                if min_tr == 0:
                    train_freq_strata.append(0)
                elif min_tr <= 5:
                    train_freq_strata.append(1)
                else:
                    train_freq_strata.append(2)

                timestamps.append(snap.timestamp)
                directions.append(0 if idx < m else 1)

            for s, r, o in snap.directed_triples.tolist():
                seen_sro.add((s, r, o))
                seen_so.add((s, o))

        return {
            "reasoning_stratum": np.asarray(rel_strata, dtype=np.int64),
            "train_freq_stratum": np.asarray(train_freq_strata, dtype=np.int64),
            "timestamp": np.asarray(timestamps, dtype=np.int64),
            "direction": np.asarray(directions, dtype=np.int64),
        }
