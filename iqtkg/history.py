"""Strictly causal (< t) incremental temporal history and recurrence tracker."""
from __future__ import annotations

from collections import deque
import math
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch


class CausalHistoryTracker:
    """Maintains past snapshots (< t) and exact historical recurrence statistics on GPU.

    Invariant: `observe_triples(ts, triples)` is called only after all queries at `ts`
    have been scored and evaluated.
    """

    def __init__(
        self,
        num_entities: int,
        num_directed_relations: int,
        device: torch.device,
        local_window: int = 7,
        loop_window: int = 7,
        global_max_edges: int = 15000,
        decay_fast: float = 0.20,
        decay_slow: float = 0.012,
    ) -> None:
        self.n_ent = int(num_entities)
        self.n_rel = int(num_directed_relations)
        self.device = device
        self.local_window = int(local_window)
        self.loop_window = int(loop_window)
        self.global_max_edges = int(global_max_edges)
        self.decay_fast = float(decay_fast)
        self.decay_slow = float(decay_slow)
        self.reset()

    def reset(self) -> None:
        self.last_observed_time: int = -1
        self.recent_snapshots: Deque[Tuple[int, torch.Tensor]] = deque(
            maxlen=max(self.local_window, self.loop_window)
        )
        self._past_src_chunks: List[torch.Tensor] = []
        self._past_rel_chunks: List[torch.Tensor] = []
        self._past_dst_chunks: List[torch.Tensor] = []
        self._past_time_chunks: List[torch.Tensor] = []
        self._cache_dirty: bool = True
        self._past_src = torch.empty(0, dtype=torch.long, device=self.device)
        self._past_rel = torch.empty(0, dtype=torch.long, device=self.device)
        self._past_dst = torch.empty(0, dtype=torch.long, device=self.device)
        self._past_time = torch.empty(0, dtype=torch.long, device=self.device)

        self.use_dense_so: bool = self.n_ent <= 10000
        if self.use_dense_so:
            self.so_fast = torch.zeros((self.n_ent, self.n_ent), dtype=torch.float32, device=self.device)
            self.so_slow = torch.zeros((self.n_ent, self.n_ent), dtype=torch.float32, device=self.device)
            self.so_last_rel = torch.full((self.n_ent, self.n_ent), -1, dtype=torch.int16, device=self.device)
        else:
            self.so_fast = self.so_slow = self.so_last_rel = None
            self._so_map: Dict[int, Dict[int, List[float]]] = {}

        self.rel_trans = torch.zeros((self.n_rel, self.n_rel), dtype=torch.float32, device=self.device)
        self._last_decay_time: int = -1
        self._sr_map: Dict[Tuple[int, int], Dict[int, List[float]]] = {}
        self.ent_obs_count = torch.zeros(self.n_ent, dtype=torch.float32, device=self.device)

    def _sync_past_tensors(self) -> None:
        if not self._cache_dirty:
            return
        if self._past_src_chunks:
            self._past_src = torch.cat(self._past_src_chunks, dim=0)
            self._past_rel = torch.cat(self._past_rel_chunks, dim=0)
            self._past_dst = torch.cat(self._past_dst_chunks, dim=0)
            self._past_time = torch.cat(self._past_time_chunks, dim=0)
            if len(self._past_src) > self.global_max_edges:
                s = len(self._past_src) - self.global_max_edges
                self._past_src = self._past_src[s:].contiguous()
                self._past_rel = self._past_rel[s:].contiguous()
                self._past_dst = self._past_dst[s:].contiguous()
                self._past_time = self._past_time[s:].contiguous()
            self._past_src_chunks = [self._past_src]
            self._past_rel_chunks = [self._past_rel]
            self._past_dst_chunks = [self._past_dst]
            self._past_time_chunks = [self._past_time]
        self._cache_dirty = False

    def assert_strict_causality(self, query_time: int) -> None:
        if self.last_observed_time >= query_time:
            raise RuntimeError(
                f"Causality violation: tracker observed timestamp {self.last_observed_time} >= query_time {query_time}."
            )

    def get_local_snapshots(self, query_time: int) -> List[Tuple[int, torch.Tensor]]:
        self.assert_strict_causality(query_time)
        snaps = list(self.recent_snapshots)[-self.local_window :]
        for ts, _ in snaps:
            if ts >= query_time:
                raise RuntimeError("Non-causal snapshot found in local window.")
        return snaps

    def get_loop_window_edges(self, query_time: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.assert_strict_causality(query_time)
        snaps = [(ts, tri) for ts, tri in self.recent_snapshots if 0 < (query_time - ts) <= self.loop_window]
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

    def get_global_edges(self, query_time: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.assert_strict_causality(query_time)
        self._sync_past_tensors()
        if len(self._past_src) == 0:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            return empty, empty, empty, empty
        ages = query_time - self._past_time
        return self._past_src, self._past_rel, self._past_dst, ages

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

        src, rel, dst = tri[:, 0], tri[:, 1], tri[:, 2]
        t_vec = torch.full_like(src, ts_int)
        self._past_src_chunks.append(src)
        self._past_rel_chunks.append(rel)
        self._past_dst_chunks.append(dst)
        self._past_time_chunks.append(t_vec)
        self._cache_dirty = True

        ones = torch.ones(len(tri), dtype=torch.float32, device=self.device)
        ts_f = float(ts_int)
        df, ds_w = self.decay_fast, self.decay_slow
        exp = math.exp

        if self.use_dense_so:
            if self._last_decay_time >= 0:
                dt = float(ts_int - self._last_decay_time)
                self.so_fast.mul_(exp(-df * dt))
                self.so_slow.mul_(exp(-ds_w * dt))
            prev_r = self.so_last_rel[src, dst].long()
            has_prev = prev_r >= 0
            if has_prev.any():
                pr_h = prev_r[has_prev]
                nr_h = rel[has_prev]
                self.rel_trans.index_put_(
                    (pr_h, nr_h), torch.ones(len(pr_h), dtype=torch.float32, device=self.device), accumulate=True
                )
            self.so_fast.index_put_((src, dst), ones, accumulate=True)
            self.so_slow.index_put_((src, dst), ones, accumulate=True)
            self.so_last_rel[src, dst] = rel.to(torch.int16)
        else:
            so_map = self._so_map
            rt_pr: List[int] = []
            rt_nr: List[int] = []
            for s_i, r_i, o_i in tri_list:
                sb = so_map.get(s_i)
                if sb is None:
                    so_map[s_i] = {o_i: [1.0, 1.0, 1.0, float(r_i), ts_f]}
                else:
                    e_so = sb.get(o_i)
                    if e_so is None:
                        sb[o_i] = [1.0, 1.0, 1.0, float(r_i), ts_f]
                    else:
                        rt_pr.append(int(e_so[3]))
                        rt_nr.append(r_i)
                        dt_so = ts_f - e_so[4]
                        if dt_so > 0.0:
                            e_so[1] = e_so[1] * exp(-df * dt_so) + 1.0
                            e_so[2] = e_so[2] * exp(-ds_w * dt_so) + 1.0
                            e_so[4] = ts_f
                        else:
                            e_so[1] += 1.0
                            e_so[2] += 1.0
                        e_so[0] += 1.0
                        e_so[3] = float(r_i)
            if rt_pr:
                pr_t = torch.tensor(rt_pr, dtype=torch.long, device=self.device)
                nr_t = torch.tensor(rt_nr, dtype=torch.long, device=self.device)
                self.rel_trans.index_put_(
                    (pr_t, nr_t), torch.ones(len(rt_pr), dtype=torch.float32, device=self.device), accumulate=True
                )

        self._last_decay_time = ts_int
        self.ent_obs_count.index_add_(0, src, 0.5 * ones)
        self.ent_obs_count.index_add_(0, dst, 0.5 * ones)

        sr_map = self._sr_map
        for s_i, r_i, o_i in tri_list:
            key = (s_i, r_i)
            bucket = sr_map.get(key)
            if bucket is None:
                sr_map[key] = {o_i: [1.0, 1.0, 1.0, 1.0, ts_f]}
            else:
                ent = bucket.get(o_i)
                if ent is None:
                    bucket[o_i] = [1.0, 1.0, 1.0, 1.0, ts_f]
                else:
                    dt_e = ts_f - ent[4]
                    if dt_e > 0.0:
                        ent[1] = ent[1] * exp(-df * dt_e) + 1.0
                        ent[3] = ent[3] * exp(-ds_w * dt_e) + 1.0
                        ent[4] = ts_f
                    else:
                        ent[1] += 1.0
                        ent[3] += 1.0
                    ent[0] += 1.0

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

        if b == 0 or self._last_decay_time < 0:
            zeros = lambda: torch.zeros((b, n_ent), dtype=torch.float32, device=dev)
            return {
                "c_sro_raw": zeros(),
                "c_sro_fast": zeros(),
                "c_sro_slow": zeros(),
                "c_so_fast": zeros(),
                "pair_rel_compat": zeros(),
                "ent_obs_count": self.ent_obs_count.clone(),
            }

        rt_prob = (self.rel_trans + 0.05) / (self.rel_trans.sum(dim=1, keepdim=True) + 0.05 * self.n_rel)
        ts_f = float(query_time)
        df, ds_w = self.decay_fast, self.decay_slow

        if self.use_dense_so:
            dt_q = max(float(query_time - self._last_decay_time - 1), 0.0)
            c_so_fast = self.so_fast[q_sub] * math.exp(-df * dt_q)
            c_so_slow = self.so_slow[q_sub] * math.exp(-ds_w * dt_q)
            prev_r = self.so_last_rel[q_sub].long()
            has_prev = prev_r >= 0
            trans_p = rt_prob[prev_r.clamp_min(0), q_rel[:, None]]
            pair_rel_compat = torch.where(
                has_prev,
                torch.log1p(25.0 * trans_p) * torch.log1p(c_so_slow),
                torch.zeros_like(c_so_slow),
            )
        else:
            uniq_s, inv_s = torch.unique(q_sub, return_inverse=True)
            n_us = len(uniq_s)
            u_s_list = uniq_s.detach().cpu().tolist()
            so_map = self._so_map
            ub_l: List[int] = []
            uo_l: List[int] = []
            uf_l: List[float] = []
            us_l: List[float] = []
            ur_l: List[int] = []
            ut_l: List[float] = []
            for ui, si in enumerate(u_s_list):
                sb = so_map.get(si)
                if sb is not None:
                    for oi, e_so in sb.items():
                        ub_l.append(ui)
                        uo_l.append(oi)
                        uf_l.append(e_so[1])
                        us_l.append(e_so[2])
                        ur_l.append(int(e_so[3]))
                        ut_l.append(e_so[4])
            u_so_fast = torch.zeros((n_us, n_ent), dtype=torch.float32, device=dev)
            u_so_slow = torch.zeros((n_us, n_ent), dtype=torch.float32, device=dev)
            u_prev_r = torch.full((n_us, n_ent), -1, dtype=torch.int16, device=dev)
            if ub_l:
                bt = torch.tensor(ub_l, dtype=torch.long, device=dev)
                ot = torch.tensor(uo_l, dtype=torch.long, device=dev)
                age_m1 = (ts_f - torch.tensor(ut_l, dtype=torch.float32, device=dev) - 1.0).clamp_min(0.0)
                u_so_fast[bt, ot] = torch.tensor(uf_l, dtype=torch.float32, device=dev) * torch.exp(-df * age_m1)
                u_so_slow[bt, ot] = torch.tensor(us_l, dtype=torch.float32, device=dev) * torch.exp(-ds_w * age_m1)
                u_prev_r[bt, ot] = torch.tensor(ur_l, dtype=torch.int16, device=dev)
            c_so_fast = u_so_fast[inv_s]
            c_so_slow = u_so_slow[inv_s]
            prev_r = u_prev_r[inv_s].long()
            has_prev = prev_r >= 0
            trans_p = rt_prob[prev_r.clamp_min(0), q_rel[:, None]]
            pair_rel_compat = torch.where(
                has_prev,
                torch.log1p(25.0 * trans_p) * torch.log1p(c_so_slow),
                torch.zeros_like(c_so_slow),
            )

        sr_keys = q_sub * self.n_rel + q_rel
        uniq_sr, inv_sr = torch.unique(sr_keys, return_inverse=True)
        n_usr = len(uniq_sr)
        u_sr_list = uniq_sr.detach().cpu().tolist()
        sr_map = self._sr_map
        n_rel = self.n_rel

        b_idx_l: List[int] = []
        o_idx_l: List[int] = []
        raw_l: List[float] = []
        fast_l: List[float] = []
        slow_l: List[float] = []
        last_t_l: List[float] = []

        for ui, k_int in enumerate(u_sr_list):
            si, ri = divmod(k_int, n_rel)
            bucket = sr_map.get((si, ri))
            if bucket is None:
                continue
            for oi, ent in bucket.items():
                b_idx_l.append(ui)
                o_idx_l.append(oi)
                raw_l.append(ent[0])
                fast_l.append(ent[1])
                slow_l.append(ent[3])
                last_t_l.append(ent[4])

        u_raw = torch.zeros((n_usr, n_ent), dtype=torch.float32, device=dev)
        u_fast = torch.zeros((n_usr, n_ent), dtype=torch.float32, device=dev)
        u_slow = torch.zeros((n_usr, n_ent), dtype=torch.float32, device=dev)
        if b_idx_l:
            bt = torch.tensor(b_idx_l, dtype=torch.long, device=dev)
            ot = torch.tensor(o_idx_l, dtype=torch.long, device=dev)
            gap = ts_f - torch.tensor(last_t_l, dtype=torch.float32, device=dev)
            if (gap <= 0.0).any():
                raise RuntimeError("Non-causal timestamp gap detected.")
            age_m1 = gap - 1.0
            u_raw[bt, ot] = torch.tensor(raw_l, dtype=torch.float32, device=dev)
            u_fast[bt, ot] = torch.tensor(fast_l, dtype=torch.float32, device=dev) * torch.exp(-df * age_m1)
            u_slow[bt, ot] = torch.tensor(slow_l, dtype=torch.float32, device=dev) * torch.exp(-ds_w * age_m1)

        if n_usr == b and torch.equal(inv_sr, torch.arange(b, device=dev)):
            c_sro_raw, c_sro_fast, c_sro_slow = u_raw, u_fast, u_slow
        else:
            c_sro_raw = u_raw[inv_sr]
            c_sro_fast = u_fast[inv_sr]
            c_sro_slow = u_slow[inv_sr]

        return {
            "c_sro_raw": c_sro_raw,
            "c_sro_fast": c_sro_fast,
            "c_sro_slow": c_sro_slow,
            "c_so_fast": c_so_fast,
            "pair_rel_compat": pair_rel_compat,
            "ent_obs_count": self.ent_obs_count.clone(),
        }
