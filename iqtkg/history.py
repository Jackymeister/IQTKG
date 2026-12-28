from __future__ import annotations

from collections import defaultdict, deque
import math

import numpy as np
import torch


class CausalHistoryTracker:

    def __init__(self, num_entities, num_directed_relations, device="cpu",
                 local_window=7, loop_window=7, decay_fast=0.20, decay_slow=0.012):
        self.n_ent, self.n_rel = int(num_entities), int(num_directed_relations)
        self.device = torch.device(device)
        if min(local_window, loop_window, self.n_ent, self.n_rel) <= 0:
            raise ValueError("Nonpositive vocabulary size or history window")
        self.local_window, self.loop_window = int(local_window), int(loop_window)
        self.decay_fast, self.decay_slow = decay_fast, decay_slow
        self.reset()

    def reset(self):
        self.last_observed_time = None
        self.recent_snapshots = deque(maxlen=max(self.local_window, self.loop_window))
        self.ent_obs_count = torch.zeros(self.n_ent, device=self.device)
        self._triples, self._pairs = defaultdict(dict), defaultdict(dict)
        self._trans = np.zeros((self.n_rel, self.n_rel), dtype=np.float64)
        self._transition_prob = None

    def assert_strict_causality(self, query_time):
        if self.last_observed_time is not None and int(query_time) <= self.last_observed_time:
            raise RuntimeError(f"Expected t > {self.last_observed_time}, got {query_time}")

    def get_local_snapshots(self, query_time):
        self.assert_strict_causality(query_time)
        return list(self.recent_snapshots)[-self.local_window:]

    def get_loop_window_edges(self, query_time):
        self.assert_strict_causality(query_time)
        recent = list(self.recent_snapshots)[-self.loop_window:]
        if not recent:
            return tuple(torch.empty(0, device=self.device, dtype=torch.long) for _ in range(4))
        src, rel, dst = torch.cat([a for _, a in recent]).unbind(1)
        age = torch.cat([a.new_full((len(a),), int(query_time) - t) for t, a in recent])
        return src, rel, dst, age

    def _increment(self, previous, t, count):
        if previous is None:
            return (count, float(count), float(count), t)
        raw, fast, slow, last = previous[:4]
        return (raw + count, fast * math.exp(-self.decay_fast * (t-last)) + count,
                slow * math.exp(-self.decay_slow * (t-last)) + count, t)

    @torch.no_grad()
    def observe_triples(self, timestamp, directed_triples):
        t = int(timestamp)
        self.assert_strict_causality(t)
        if torch.is_tensor(directed_triples):
            directed_triples = directed_triples.detach().cpu().numpy()
        a = np.asarray(directed_triples)
        if a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind not in "iu":
            raise ValueError("Expected integral directed triples [M,3]")
        if (a < 0).any() or (a >= [self.n_ent, self.n_rel, self.n_ent]).any():
            raise ValueError("Triple ID outside vocabulary")
        a = a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]
        grouped = defaultdict(list)
        for s, r, o in a.tolist():
            row = self._triples[s, r]
            row[o] = self._increment(row.get(o), t, 1)
            grouped[s, o].append(r)
        for (s, o), rels in grouped.items():
            prev = self._pairs[s].get(o)
            current = tuple(sorted(set(rels)))
            if prev is not None:
                last = prev[4]
                mass = 1.0 / (len(last) * len(current))
                for i in last:
                    for j in current:
                        self._trans[i, j] += mass
            self._pairs[s][o] = (*self._increment(prev, t, len(rels)), current)
        self._transition_prob = None
        triples = torch.tensor(a, device=self.device, dtype=torch.long)
        src, rel, dst = triples.unbind(1)
        count_src = src[(src != dst) | (rel < self.n_rel // 2)]
        self.ent_obs_count.index_add_(0, count_src, self.ent_obs_count.new_ones(len(count_src)))
        self.recent_snapshots.append((t, triples))
        self.last_observed_time = t

    @torch.no_grad()
    def get_query_recurrence_features(self, query_time, q_sub, q_rel):
        self.assert_strict_causality(query_time)
        if self._transition_prob is None:
            smoothed = self._trans + 0.05
            self._transition_prob = smoothed / smoothed.sum(axis=1, keepdims=True)
        prob = self._transition_prob
        b = len(q_sub)
        out = torch.zeros((5, b, self.n_ent), device=self.device)
        raw, fast, slow, pair, compat = out.unbind(0)
        subjects = q_sub.detach().cpu().tolist()
        relations = q_rel.detach().cpu().tolist()
        sr_rows, pair_rows = [], []
        for i, (s, r) in enumerate(zip(subjects, relations)):
            for o, (n, f, l, last) in self._triples.get((s, r), {}).items():
                sr_rows.append((i, o, n, f, l, int(query_time) - last - 1))
            for o, (_, f, l, last, prev) in self._pairs.get(s, {}).items():
                p = sum(prob[j, r] for j in prev) / len(prev)
                pair_rows.append((i, o, p, f, l, int(query_time) - last - 1))
        for rows, is_pair in ((sr_rows, False), (pair_rows, True)):
            if not rows:
                continue
            a = torch.as_tensor(np.asarray(rows, dtype=np.float32), device=self.device)
            i, o = a[:, 0].long(), a[:, 1].long()
            f = a[:, 3] * torch.exp(-self.decay_fast * a[:, 5])
            l = a[:, 4] * torch.exp(-self.decay_slow * a[:, 5])
            if is_pair:
                pair[i, o] = f
                compat[i, o] = torch.log1p(25 * a[:, 2]) * torch.log1p(l)
            else:
                raw[i, o], fast[i, o], slow[i, o] = a[:, 2], f, l
        return dict(c_sro_raw=raw, c_sro_fast=fast, c_sro_slow=slow, c_so_fast=pair,
                    pair_rel_compat=compat, ent_obs_count=self.ent_obs_count.clone())
