from __future__ import annotations

from collections import deque
import math
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch


class CausalHistoryTracker:
    def __init__(
        self,
        num_entities: int,
        num_directed_relations: int,
        device: torch.device,
        window: int = 7,
    ) -> None:
        self.n_ent = int(num_entities)
        self.n_rel = int(num_directed_relations)
        self.device = device
        self.window = int(window)
        self._decay_rate = 0.1
        self.reset()

    def reset(self) -> None:
        self.last_observed_time: int = -1
        self.recent_snapshots: Deque[Tuple[int, torch.Tensor]] = deque(maxlen=self.window)
        self.use_dense_so: bool = self.n_ent <= 10000
        if self.use_dense_so:
            self.so_recency = torch.zeros((self.n_ent, self.n_ent), dtype=torch.float32, device=self.device)
        else:
            self.so_recency = None
            self._so_map: Dict[int, Dict[int, List[float]]] = {}

        self._last_time: int = -1
        self._sr_map: Dict[Tuple[int, int], Dict[int, List[float]]] = {}
        self.ent_obs_count = torch.zeros(self.n_ent, dtype=torch.float32, device=self.device)

    def assert_strict_causality(self, query_time: int) -> None:
        if self.last_observed_time >= query_time:
            raise RuntimeError(
                f"Causality violation: tracker observed timestamp {self.last_observed_time} >= query_time {query_time}."
            )

    def get_local_snapshots(self, query_time: int) -> List[Tuple[int, torch.Tensor]]:
        self.assert_strict_causality(query_time)
        snaps = list(self.recent_snapshots)[-self.window :]
        for ts, _ in snaps:
            if ts >= query_time:
                raise RuntimeError("Non-causal snapshot found in historical window.")
        return snaps

    def get_recent_edges(self, query_time: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.assert_strict_causality(query_time)
        snaps = [(ts, tri) for ts, tri in self.recent_snapshots if 0 < (query_time - ts) <= self.window]
        if not snaps:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            return empty, empty, empty, empty
        srcs = torch.cat([tri[:, 0] for _, tri in snaps], dim=0)
        rels = torch.cat([tri[:, 1] for _, tri in snaps], dim=0)
        dsts = torch.cat([tri[:, 2] for _, tri in snaps], dim=0)
        ages = torch.cat(
            [torch.full((len(tri),), query_time - ts, dtype=torch.long, device=self.device) for ts, tri in snaps],
            dim=0,
        )
        return srcs, rels, dsts, ages

    @torch.no_grad()
    def observe_triples(self, timestamp: int, directed_triples: np.ndarray | torch.Tensor) -> None:
        if timestamp <= self.last_observed_time:
            raise ValueError(
                f"Timestamps must be strictly increasing: got {timestamp} after {self.last_observed_time}."
            )
        ts_int = int(timestamp)
        self.last_observed_time = ts_int

        if isinstance(directed_triples, torch.Tensor):
            tri = directed_triples.to(device=self.device, dtype=torch.long)
            tri_list = directed_triples.detach().cpu().tolist()
        else:
            tri_np = np.asarray(directed_triples, dtype=np.int64)
            tri = torch.as_tensor(tri_np, dtype=torch.long, device=self.device)
            tri_list = tri_np.tolist()

        if len(tri) == 0:
            return
        self.recent_snapshots.append((ts_int, tri))

        src, dst = tri[:, 0], tri[:, 2]
        ones = torch.ones(len(tri), dtype=torch.float32, device=self.device)
        ts_f = float(ts_int)
        decay = self._decay_rate
        exp = math.exp

        if self.use_dense_so:
            if self._last_time >= 0:
                dt = float(ts_int - self._last_time)
                self.so_recency.mul_(exp(-decay * dt))
            self.so_recency.index_put_((src, dst), ones, accumulate=True)
        else:
            so_map = self._so_map
            for s_i, _, o_i in tri_list:
                sb = so_map.get(s_i)
                if sb is None:
                    so_map[s_i] = {o_i: [1.0, ts_f]}
                else:
                    entry = sb.get(o_i)
                    if entry is None:
                        sb[o_i] = [1.0, ts_f]
                    else:
                        dt_so = ts_f - entry[1]
                        entry[0] = (entry[0] * exp(-decay * dt_so) + 1.0) if dt_so > 0.0 else (entry[0] + 1.0)
                        entry[1] = ts_f

        self._last_time = ts_int
        self.ent_obs_count.index_add_(0, src, 0.5 * ones)
        self.ent_obs_count.index_add_(0, dst, 0.5 * ones)

        sr_map = self._sr_map
        for s_i, r_i, o_i in tri_list:
            key = (s_i, r_i)
            bucket = sr_map.get(key)
            if bucket is None:
                sr_map[key] = {o_i: [1.0, 1.0, ts_f]}
            else:
                ent = bucket.get(o_i)
                if ent is None:
                    bucket[o_i] = [1.0, 1.0, ts_f]
                else:
                    dt_e = ts_f - ent[2]
                    ent[0] += 1.0
                    ent[1] = (ent[1] * exp(-decay * dt_e) + 1.0) if dt_e > 0.0 else (ent[1] + 1.0)
                    ent[2] = ts_f

    @torch.no_grad()
    def get_query_recurrence_features(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        self.assert_strict_causality(query_time)
        b = len(q_sub)
        dev = self.device
        n_ent = self.n_ent

        if b == 0 or self._last_time < 0:
            zeros = lambda: torch.zeros((b, n_ent), dtype=torch.float32, device=dev)
            return {
                "c_sro_raw": zeros(),
                "c_sro_recent": zeros(),
                "c_so_recent": zeros(),
                "ent_obs_count": self.ent_obs_count.clone(),
            }

        ts_f = float(query_time)
        decay = self._decay_rate

        if self.use_dense_so:
            dt_q = max(float(query_time - self._last_time - 1), 0.0)
            c_so_recent = self.so_recency[q_sub] * math.exp(-decay * dt_q)
        else:
            uniq_s, inv_s = torch.unique(q_sub, return_inverse=True)
            n_us = len(uniq_s)
            so_map = self._so_map
            ub_l: List[int] = []
            uo_l: List[int] = []
            ur_l: List[float] = []
            ut_l: List[float] = []
            for ui, si in enumerate(uniq_s.detach().cpu().tolist()):
                sb = so_map.get(si)
                if sb is not None:
                    for oi, entry in sb.items():
                        ub_l.append(ui)
                        uo_l.append(oi)
                        ur_l.append(entry[0])
                        ut_l.append(entry[1])
            u_so = torch.zeros((n_us, n_ent), dtype=torch.float32, device=dev)
            if ub_l:
                bt = torch.tensor(ub_l, dtype=torch.long, device=dev)
                ot = torch.tensor(uo_l, dtype=torch.long, device=dev)
                age_m1 = (ts_f - torch.tensor(ut_l, dtype=torch.float32, device=dev) - 1.0).clamp_min(0.0)
                u_so[bt, ot] = torch.tensor(ur_l, dtype=torch.float32, device=dev) * torch.exp(-decay * age_m1)
            c_so_recent = u_so[inv_s]

        sr_keys = q_sub * self.n_rel + q_rel
        uniq_sr, inv_sr = torch.unique(sr_keys, return_inverse=True)
        n_usr = len(uniq_sr)
        sr_map = self._sr_map
        n_rel = self.n_rel

        b_idx_l: List[int] = []
        o_idx_l: List[int] = []
        raw_l: List[float] = []
        rec_l: List[float] = []
        last_t_l: List[float] = []

        for ui, k_int in enumerate(uniq_sr.detach().cpu().tolist()):
            si, ri = divmod(k_int, n_rel)
            bucket = sr_map.get((si, ri))
            if bucket is None:
                continue
            for oi, ent in bucket.items():
                b_idx_l.append(ui)
                o_idx_l.append(oi)
                raw_l.append(ent[0])
                rec_l.append(ent[1])
                last_t_l.append(ent[2])

        u_raw = torch.zeros((n_usr, n_ent), dtype=torch.float32, device=dev)
        u_rec = torch.zeros((n_usr, n_ent), dtype=torch.float32, device=dev)
        if b_idx_l:
            bt = torch.tensor(b_idx_l, dtype=torch.long, device=dev)
            ot = torch.tensor(o_idx_l, dtype=torch.long, device=dev)
            gap = ts_f - torch.tensor(last_t_l, dtype=torch.float32, device=dev)
            if (gap <= 0.0).any():
                raise RuntimeError("Non-causal timestamp gap detected.")
            age_m1 = gap - 1.0
            u_raw[bt, ot] = torch.tensor(raw_l, dtype=torch.float32, device=dev)
            u_rec[bt, ot] = torch.tensor(rec_l, dtype=torch.float32, device=dev) * torch.exp(-decay * age_m1)

        if n_usr == b and torch.equal(inv_sr, torch.arange(b, device=dev)):
            c_sro_raw, c_sro_recent = u_raw, u_rec
        else:
            c_sro_raw = u_raw[inv_sr]
            c_sro_recent = u_rec[inv_sr]

        return {
            "c_sro_raw": c_sro_raw,
            "c_sro_recent": c_sro_recent,
            "c_so_recent": c_so_recent,
            "ent_obs_count": self.ent_obs_count.clone(),
        }
