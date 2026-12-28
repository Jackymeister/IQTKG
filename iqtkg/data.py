from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TimestampSnapshot:
    timestamp: int
    forward_triples: np.ndarray
    directed_triples: np.ndarray


class _TimeFilters(Mapping):

    def __init__(self, snapshots):
        self._snapshots = {snap.timestamp: snap for snap in snapshots}
        self._latest = (None, None)

    def __len__(self):
        return len(self._snapshots)

    def __iter__(self):
        return iter(self._snapshots)

    def __getitem__(self, timestamp):
        if self._latest[0] == timestamp and timestamp is not None:
            return self._latest[1]
        answers = {}
        for s, r, o in self._snapshots[timestamp].directed_triples.tolist():
            answers.setdefault((s, r), set()).add(o)
        lookup = {key: sorted(targets) for key, targets in answers.items()}
        self._latest = (timestamp, lookup)
        return lookup


def _observe(counts, triples):
    s, _, o = triples.T
    np.add.at(counts, s, 1)
    np.add.at(counts, o[o != s], 1)


class CausalTKGDataset:

    def __init__(self, data_dir: str | Path, resplit=False, holdout_ids=None,
                 holdout_ratio=None, holdout_seed=None):
        self.data_dir = Path(data_dir).resolve()
        self.entity_names = self._load_mapping(self.data_dir / "entity2id.txt")
        self.relation_names = self._load_mapping(self.data_dir / "relation2id.txt")
        self.num_entities = len(self.entity_names)
        self.num_relations = len(self.relation_names)
        self.num_directed_relations = 2 * self.num_relations
        train, valid, test = (
            self._load_quads(self.data_dir / f"{part}.txt")
            for part in ("train", "valid", "test")
        )
        if train[-1, 3] >= valid[0, 3] or valid[-1, 3] >= test[0, 3]:
            raise ValueError("Expected strictly disjoint chronological train/valid/test periods")
        if resplit:
            all_rows = np.concatenate((train, valid, test))
            starts = np.unique(all_rows[:, 3], return_index=True)[1]
            left, right = len(starts) // 2, 7 * len(starts) // 10
            train, valid, test = np.split(all_rows, [starts[left], starts[right]])

        train_seen = np.zeros(self.num_entities, dtype=bool)
        train_seen[train[:, 0]] = True
        train_seen[train[:, 2]] = True
        self.holdout_mask = np.zeros(self.num_entities, dtype=bool)
        if holdout_ratio is not None or holdout_seed is not None:
            if holdout_ids is not None:
                raise ValueError("Specify explicit holdout IDs or a sampled holdout, not both")
            if holdout_ratio is None or not 0 < holdout_ratio < 1:
                raise ValueError("A holdout ratio in (0, 1) is required")
            if (not isinstance(holdout_seed, (int, np.integer))
                    or isinstance(holdout_seed, bool) or holdout_seed < 0):
                raise ValueError("A nonnegative integer holdout seed is required")
            seen = np.flatnonzero(train_seen)
            size = int(Decimal(str(holdout_ratio)) * len(seen))
            if not size:
                raise ValueError("Holdout ratio selects no training entities")
            holdout_ids = np.random.default_rng(holdout_seed).permutation(seen)[:size]
        if holdout_ids is not None:
            ids = np.asarray(list(holdout_ids))
            if ids.size:
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or
                        np.any(ids < 0) or np.any(ids >= self.num_entities)):
                    raise ValueError("holdout_ids must be valid entity IDs")
                if not train_seen[ids].all():
                    raise ValueError("Holdout IDs must occur in the training split")
                self.holdout_mask[ids] = True
                keep = ~(self.holdout_mask[train[:, 0]] | self.holdout_mask[train[:, 2]])
                train = train[keep]
                if not len(train):
                    raise ValueError("Entity holdout removed all training facts")

        self.raw_timestamps = np.unique(np.concatenate([part[:, 3] for part in (train, valid, test)]))
        for part in (train, valid, test):
            part[:, 3] = np.searchsorted(self.raw_timestamps, part[:, 3])
        self.train_quads, self.valid_quads, self.test_quads = train, valid, test
        self.train_entity_freq = np.zeros(self.num_entities, dtype=np.int64)
        _observe(self.train_entity_freq, train[:, :3])
        self.isolated_by_holdout = train_seen & ~self.holdout_mask & (self.train_entity_freq == 0)

        self.train_snapshots = self._build_snapshots(train)
        self.valid_snapshots = self._build_snapshots(valid)
        self.test_snapshots = self._build_snapshots(test)
        self.same_time_filters = _TimeFilters(
            self.train_snapshots + self.valid_snapshots + self.test_snapshots
        )
        self.valid_tags, self.test_tags = self._compute_query_tags()

    @staticmethod
    def _load_mapping(path: Path) -> list[str]:
        items = []
        expected = None
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                parts = line.strip().rsplit(maxsplit=1)
                if not parts:
                    continue
                if not items and expected is None and len(parts) == 1 and parts[0].isdigit():
                    expected = int(parts[0])
                    continue
                if len(parts) != 2 or not parts[1].isdigit():
                    raise ValueError(f"{path}:{number} expected a name followed by an integer ID")
                items.append((int(parts[1]), parts[0]))
        if expected is not None and expected != len(items):
            raise ValueError(f"Header count mismatch in {path}")
        items.sort()
        if not items or any(i != idx for i, (idx, _) in enumerate(items)):
            raise ValueError(f"IDs in {path} must span 0..N-1 exactly once")
        return [name for _, name in items]

    def _load_quads(self, path: Path) -> np.ndarray:
        def values():
            expected, count = None, 0
            with path.open(encoding="utf-8-sig") as handle:
                for number, line in enumerate(handle, 1):
                    parts = line.split()
                    if not parts:
                        continue
                    if count == 0 and expected is None and len(parts) == 1 and parts[0].isdigit():
                        expected = int(parts[0])
                        continue
                    if len(parts) not in (4, 5):
                        raise ValueError(f"{path}:{number} expected s r o t [placeholder]")
                    try:
                        s, r, o, t = map(int, parts[:4])
                    except ValueError as exc:
                        raise ValueError(f"{path}:{number} expected integer s r o t") from exc
                    if not (0 <= s < self.num_entities and 0 <= o < self.num_entities
                            and 0 <= r < self.num_relations):
                        raise ValueError(f"{path}:{number} invalid entity or relation ID")
                    count += 1
                    yield from (s, r, o, t)
            if expected is not None and expected != count:
                raise ValueError(f"Header count mismatch in {path}")

        rows = np.fromiter(values(), dtype=np.int64).reshape(-1, 4)
        if not len(rows):
            raise ValueError(f"Empty split in {path}")
        if np.any(rows[1:, 3] < rows[:-1, 3]):
            rows = rows[np.argsort(rows[:, 3], kind="stable")]
        return rows

    def _make_directed(self, triples: np.ndarray) -> np.ndarray:
        inv = np.column_stack([triples[:, 2], triples[:, 1] + self.num_relations, triples[:, 0]])
        return np.concatenate([triples, inv], axis=0)

    def _build_snapshots(self, quads: np.ndarray) -> list[TimestampSnapshot]:
        cuts = np.flatnonzero(quads[1:, 3] != quads[:-1, 3]) + 1
        snapshots = []
        for block in np.split(quads, cuts):
            fwd = block[:, :3]
            snapshots.append(TimestampSnapshot(int(block[0, 3]), fwd, self._make_directed(fwd)))
        return snapshots

    def _compute_query_tags(self, transfer=False):
        n, r = self.num_entities, self.num_relations
        freq = np.zeros_like(self.train_entity_freq) if transfer else self.train_entity_freq
        observed = np.zeros_like(freq)
        seen_exact, seen_pair = set(), set()
        splits = []
        for split in (self.train_snapshots, self.valid_snapshots, self.test_snapshots):
            columns = {}
            for snap in split:
                s, rel, o = snap.forward_triples.T
                exact = ((s * r + rel) * n + o).tolist()
                pairs = (np.minimum(s, o) * n + np.maximum(s, o)).tolist()
                if split is not self.train_snapshots:
                    reasoning = np.fromiter(
                        (0 if a in seen_exact else 1 if b in seen_pair else 2
                         for a, b in zip(exact, pairs)), dtype=np.int8, count=len(s)
                    )
                    sub, _, target = snap.directed_triples.T
                    u, v = freq[sub] == 0, freq[target] == 0
                    threshold = np.minimum(freq[sub], freq[target])
                    left, right = observed[sub], observed[target]
                    support = np.where(u & v, np.minimum(left, right),
                                       np.where(u, left, np.where(v, right, -1)))
                    tags = {
                        "reasoning_stratum": np.tile(reasoning, 2),
                        "train_freq_stratum": np.searchsorted([0, 5], threshold).astype(np.int8),
                        "timestamp": np.full(len(sub), snap.timestamp, dtype=np.int64),
                        "direction": np.repeat(np.array([0, 1], dtype=np.int8), len(s)),
                        "support": support,
                        "subject_support": left,
                        "target_support": right,
                        "unseen_subject": u,
                        "unseen_target": v,
                        "holdout": self.holdout_mask[sub] | self.holdout_mask[target],
                        "isolated_by_holdout": self.isolated_by_holdout[sub] | self.isolated_by_holdout[target],
                    }
                    for key, arr in tags.items():
                        columns.setdefault(key, []).append(arr)
                seen_exact.update(exact)
                seen_pair.update(pairs)
                _observe(observed, snap.forward_triples)
            if columns:
                splits.append({name: np.concatenate(parts) for name, parts in columns.items()})
        return tuple(splits)

    def transfer_test_tags(self):
        return self._compute_query_tags(transfer=True)[1]
