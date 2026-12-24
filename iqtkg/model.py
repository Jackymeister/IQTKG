"""IQTKG: Iterative Evidence Relay via Quantized Semantics for TKG Extrapolation."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .history import CausalHistoryTracker
from .layers import (
    ContinuousDepthEncoder,
    ConvTransEDecoder,
    EntityRecurrencePrior,
    LinearCodebook,
    PureRelGraphLayer,
    StaticLexicalAnchor,
    sinkhorn_log_balance,
)


def _fast_static_anchor(
    anchor: StaticLexicalAnchor,
    ent_base: torch.Tensor,
    lex_ent_idx: torch.Tensor,
    lex_word_idx: torch.Tensor,
    lex_edge_type: torch.Tensor,
    lex_edge_onehot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fuse entity embeddings with surface-name token graph using dense type projection."""
    e_norm = F.normalize(ent_base, dim=-1)
    if len(lex_ent_idx) == 0:
        return e_norm
    n = len(e_norm)
    oh = (
        lex_edge_onehot
        if lex_edge_onehot is not None
        else F.one_hot(lex_edge_type, anchor.type_weight.shape[0]).to(e_norm.dtype)
    )
    tw = oh @ anchor.type_weight
    w_feat = anchor.word_emb(lex_word_idx) * tw
    agg = torch.zeros_like(e_norm)
    deg = torch.zeros(n, dtype=e_norm.dtype, device=e_norm.device)
    agg.index_add_(0, lex_ent_idx, w_feat)
    deg.index_add_(0, lex_ent_idx, torch.ones(len(lex_ent_idx), dtype=e_norm.dtype, device=e_norm.device))
    has_lex = deg > 0
    mean_lex = F.normalize(anchor.word_proj(anchor.drop(agg / deg.clamp_min(1.0)[:, None])), dim=-1)
    fused = F.leaky_relu(anchor.ent_self(e_norm) + mean_lex, 0.2)
    out = torch.where(has_lex[:, None], fused, e_norm)
    return F.normalize(out, dim=-1)


def _fast_rgcn_layer(
    layer: PureRelGraphLayer,
    h: torch.Tensor,
    rel_emb: torch.Tensor,
    src: torch.Tensor,
    rel: torch.Tensor,
    dst: torch.Tensor,
    edge_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Relation-aware message passing using index_select to avoid atomic contention."""
    n = len(h)
    if len(src) == 0:
        return h
    m = layer.msg_linear(torch.index_select(h, 0, src) + torch.index_select(rel_emb, 0, rel))
    if edge_weight is not None:
        m = m * edge_weight[:, None]
        w = edge_weight
    else:
        w = torch.ones(len(src), dtype=h.dtype, device=h.device)
    agg = torch.zeros_like(h)
    deg = torch.zeros(n, dtype=h.dtype, device=h.device)
    agg.index_add_(0, dst, m)
    deg.index_add_(0, dst, w)
    mean_msg = agg / deg.clamp_min(1e-6)[:, None]
    out = F.leaky_relu(layer.drop(layer.self_loop(h)) + layer.drop(mean_msg), 0.2)
    active = deg > 0
    return torch.where(active[:, None], out, h)


def _sparse_slot_lookup(h_vals: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Lookup active node states from a compact slot table while skipping zero slots."""
    out = h_vals.new_zeros((slots.numel(), h_vals.shape[1]))
    nz = slots.nonzero(as_tuple=True)[0]
    if nz.numel() > 0:
        out = out.index_copy(0, nz, torch.index_select(h_vals, 0, slots[nz].long()))
    return out


class CausalRecurrencePrior(nn.Module):
    """Strictly causal (< t) entity-level and semantic-code recurrence prior."""

    def __init__(self, num_directed_relations: int, k1: int, k2: int) -> None:
        super().__init__()
        self.n_rel = int(num_directed_relations)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.entity_prior = EntityRecurrencePrior(num_directed_relations)
        self.sid_rel_weights = nn.Embedding(num_directed_relations, 8)
        with torch.no_grad():
            self.sid_rel_weights.weight.fill_(-1.6)
            self.sid_rel_weights.weight[:, 4:6].fill_(-2.1)
            self.sid_rel_weights.weight[:, 6:8].fill_(-2.1)

    @torch.no_grad()
    def build_timestamp_code_stats(
        self,
        coarse_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        c1_top: torch.Tensor,
        c2_top: torch.Tensor,
        q_sub_all: torch.Tensor,
        num_entities: int,
        q_rel_all: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        dev = c1_top.device
        e_src, e_rel, e_dst, e_age = coarse_edges
        if len(e_src) == 0 or len(q_sub_all) == 0:
            return {"valid": False}

        if len(e_src) > 25000:
            e_src, e_rel, e_dst, e_age = e_src[-25000:], e_rel[-25000:], e_dst[-25000:], e_age[-25000:]

        age_f = (e_age.float() - 1.0).clamp_min(0.0)
        w_med = torch.exp(-0.025 * age_f)
        w_fast = torch.exp(-0.12 * age_f)
        w_slow = torch.exp(-0.015 * age_f)

        u1, v1 = c1_top[e_src], c1_top[e_dst]
        u2, v2 = c2_top[e_src], c2_top[e_dst]

        t1 = torch.zeros(self.n_rel * self.k1 * self.k1, dtype=torch.float32, device=dev)
        t1.index_add_(0, (e_rel * self.k1 + u1) * self.k1 + v1, w_med)
        t1 = t1.view(self.n_rel, self.k1, self.k1)
        p1_loglift = (
            torch.log((t1 + 0.15) / (t1.sum(dim=-1, keepdim=True) + 0.15 * self.k1)) + math.log(float(self.k1))
        ).clamp(-2.0, 3.5)

        t2 = torch.zeros(self.n_rel * self.k2 * self.k2, dtype=torch.float32, device=dev)
        t2.index_add_(0, (e_rel * self.k2 + u2) * self.k2 + v2, w_med)
        t2 = t2.view(self.n_rel, self.k2, self.k2)
        p2_loglift = (
            torch.log((t2 + 0.15) / (t2.sum(dim=-1, keepdim=True) + 0.15 * self.k2)) + math.log(float(self.k2))
        ).clamp(-2.0, 3.5)

        r1_sum = t1.sum(dim=1)
        r1_loglift = (
            torch.log((r1_sum + 0.2) / (r1_sum.sum(dim=-1, keepdim=True) + 0.2 * self.k1)) + math.log(float(self.k1))
        ).clamp(-2.0, 3.0)
        r2_sum = t2.sum(dim=1)
        r2_loglift = (
            torch.log((r2_sum + 0.2) / (r2_sum.sum(dim=-1, keepdim=True) + 0.2 * self.k2)) + math.log(float(self.k2))
        ).clamp(-2.0, 3.0)

        uniq_s = torch.unique(q_sub_all)
        s_to_local = torch.full((num_entities,), -1, dtype=torch.long, device=dev)
        s_to_local[uniq_s] = torch.arange(len(uniq_s), device=dev)
        loc_src = s_to_local[e_src]
        m_sub = loc_src >= 0
        ns = len(uniq_s)

        s_slow1 = torch.zeros((ns, self.k1), dtype=torch.float32, device=dev)
        s_slow2 = torch.zeros((ns, self.k2), dtype=torch.float32, device=dev)

        if q_rel_all is not None:
            uniq_sr = torch.unique(q_sub_all * self.n_rel + q_rel_all)
            nsr = len(uniq_sr)
            sr_fast1 = torch.zeros((nsr, self.k1), dtype=torch.float32, device=dev)
            sr_fast2 = torch.zeros((nsr, self.k2), dtype=torch.float32, device=dev)
            if m_sub.any():
                ls = loc_src[m_sub]
                lv1, lv2 = v1[m_sub], v2[m_sub]
                wf, ws = w_fast[m_sub], w_slow[m_sub]
                s_slow1.view(-1).index_add_(0, ls * self.k1 + lv1, ws)
                s_slow2.view(-1).index_add_(0, ls * self.k2 + lv2, ws)

                e_sr = e_src[m_sub] * self.n_rel + e_rel[m_sub]
                pos = torch.searchsorted(uniq_sr, e_sr)
                hit = (pos < nsr) & (uniq_sr[pos.clamp_max(max(nsr - 1, 0))] == e_sr)
                if hit.any():
                    hp = pos[hit]
                    sr_fast1.view(-1).index_add_(0, hp * self.k1 + lv1[hit], wf[hit])
                    sr_fast2.view(-1).index_add_(0, hp * self.k2 + lv2[hit], wf[hit])
            return {
                "valid": True,
                "compact_sr": True,
                "uniq_sr": uniq_sr,
                "p1_loglift": p1_loglift,
                "p2_loglift": p2_loglift,
                "r1_loglift": r1_loglift,
                "r2_loglift": r2_loglift,
                "s_to_local": s_to_local,
                "sr_fast1": sr_fast1,
                "sr_fast2": sr_fast2,
                "s_slow1": s_slow1,
                "s_slow2": s_slow2,
            }

        sr_fast1 = torch.zeros((ns * self.n_rel, self.k1), dtype=torch.float32, device=dev)
        sr_fast2 = torch.zeros((ns * self.n_rel, self.k2), dtype=torch.float32, device=dev)
        if m_sub.any():
            ls, lr = loc_src[m_sub], e_rel[m_sub]
            lv1, lv2 = v1[m_sub], v2[m_sub]
            wf, ws = w_fast[m_sub], w_slow[m_sub]
            sr_idx = ls * self.n_rel + lr
            sr_fast1.view(-1).index_add_(0, sr_idx * self.k1 + lv1, wf)
            sr_fast2.view(-1).index_add_(0, sr_idx * self.k2 + lv2, wf)
            s_slow1.view(-1).index_add_(0, ls * self.k1 + lv1, ws)
            s_slow2.view(-1).index_add_(0, ls * self.k2 + lv2, ws)

        return {
            "valid": True,
            "compact_sr": False,
            "p1_loglift": p1_loglift,
            "p2_loglift": p2_loglift,
            "r1_loglift": r1_loglift,
            "r2_loglift": r2_loglift,
            "s_to_local": s_to_local,
            "sr_fast1": sr_fast1.view(ns, self.n_rel, self.k1),
            "sr_fast2": sr_fast2.view(ns, self.n_rel, self.k2),
            "s_slow1": s_slow1,
            "s_slow2": s_slow2,
        }

    def forward(
        self,
        q_sub_c: torch.Tensor,
        q_rel_c: torch.Tensor,
        rec_feats: Dict[str, torch.Tensor],
        code_stats: Dict[str, object],
        c1_top: torch.Tensor,
        c2_top: torch.Tensor,
        pi1_t: Optional[torch.Tensor],
        pi2_t: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ent_out = self.entity_prior(q_rel_c, rec_feats)
        if not code_stats.get("valid", False):
            return ent_out, torch.zeros_like(ent_out)

        w = F.softplus(self.sid_rel_weights(q_rel_c))
        loc_s = code_stats["s_to_local"][q_sub_c]
        if code_stats.get("compact_sr", False):
            loc_sr = torch.searchsorted(code_stats["uniq_sr"], q_sub_c * self.n_rel + q_rel_c)
            f1 = code_stats["sr_fast1"][loc_sr]
            f2 = code_stats["sr_fast2"][loc_sr]
        else:
            f1 = code_stats["sr_fast1"][loc_s, q_rel_c]
            f2 = code_stats["sr_fast2"][loc_s, q_rel_c]

        sc1_code = (
            w[:, 0:1] * code_stats["p1_loglift"][q_rel_c, c1_top[q_sub_c]]
            + w[:, 2:3] * torch.log1p(f1)
            + w[:, 4:5] * torch.log1p(code_stats["s_slow1"][loc_s])
            + w[:, 6:7] * code_stats["r1_loglift"][q_rel_c]
        )
        sc2_code = (
            w[:, 1:2] * code_stats["p2_loglift"][q_rel_c, c2_top[q_sub_c]]
            + w[:, 3:4] * torch.log1p(f2)
            + w[:, 5:6] * torch.log1p(code_stats["s_slow2"][loc_s])
            + w[:, 7:8] * code_stats["r2_loglift"][q_rel_c]
        )

        if pi1_t is not None and pi2_t is not None:
            sid_prior = sc1_code @ pi1_t + sc2_code @ pi2_t
        else:
            sid_prior = sc1_code[:, c1_top] + sc2_code[:, c2_top]
        return ent_out + sid_prior, sid_prior


class TopKCandidateReranker(nn.Module):
    """Query-conditioned single-layer self-attention over Top-K competing candidates."""

    def __init__(self, relay_dim: int = 64, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.d = int(relay_dim)
        self.cand_in = nn.Sequential(
            nn.Linear(3 * relay_dim + 10, relay_dim),
            nn.LayerNorm(relay_dim),
            nn.GELU(),
        )
        self.q_tok_proj = nn.Sequential(
            nn.Linear(2 * relay_dim, relay_dim),
            nn.LayerNorm(relay_dim),
        )
        self.norm1 = nn.LayerNorm(relay_dim)
        self.attn = nn.MultiheadAttention(relay_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(relay_dim)
        self.ffn = nn.Sequential(
            nn.Linear(relay_dim, 2 * relay_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * relay_dim, relay_dim),
        )
        self.drop = nn.Dropout(dropout)
        self.out_head = nn.Linear(2 * relay_dim, 1)
        nn.init.normal_(self.out_head.weight, std=0.04)
        nn.init.zeros_(self.out_head.bias)
        self.rerank_gate = nn.Parameter(torch.tensor(0.08))

    def forward(
        self,
        z_base: torch.Tensor,
        q_probe: torch.Tensor,
        r_qc: torch.Tensor,
        h_vals: torch.Tensor,
        slot_map: torch.Tensor,
        e_cand_l: torch.Tensor,
        sid_vec_l: torch.Tensor,
        s_graph_k: torch.Tensor,
        s_code_k: torch.Tensor,
        sid_logp_k: torch.Tensor,
        c_sro_a: torch.Tensor,
        c_sro_fast_a: torch.Tensor,
        c_so_a: torch.Tensor,
        pair_compat_a: torch.Tensor,
        ent_obs: torch.Tensor,
        topk: int = 32,
    ) -> torch.Tensor:
        ba, n_ent = z_base.shape
        k_sel = min(topk, n_ent)
        top_scores, top_idx = z_base.topk(k_sel, dim=-1)
        b_row = torch.arange(ba, device=z_base.device)[:, None]
        flat_top = (b_row * n_ent + top_idx).reshape(-1)

        h_top = _sparse_slot_lookup(h_vals, slot_map[flat_top]).view(ba, k_sel, self.d)
        e_top = torch.index_select(e_cand_l, 0, top_idx.reshape(-1)).view(ba, k_sel, self.d)
        sid_top = torch.index_select(sid_vec_l, 0, top_idx.reshape(-1)).view(ba, k_sel, self.d)

        z_rel = (top_scores - top_scores[:, 0:1]).clamp(-10.0, 0.0) / 5.0
        z_prob = F.softmax(top_scores.float(), dim=-1).to(h_top.dtype)
        sg_top = s_graph_k.gather(1, top_idx).clamp(-5.0, 5.0) / 3.0
        sm_top = s_code_k.gather(1, top_idx).clamp(-5.0, 5.0) / 3.0
        sl_top = sid_logp_k.gather(1, top_idx).clamp(-10.0, 0.0) / 5.0
        sro_top = torch.log1p(c_sro_a.gather(1, top_idx).clamp_min(0.0)) / 3.0
        sro_f_top = torch.log1p(c_sro_fast_a.gather(1, top_idx).clamp_min(0.0)) / 3.0
        so_top = torch.log1p(c_so_a.gather(1, top_idx).clamp_min(0.0)) / 3.0
        pc_top = pair_compat_a.gather(1, top_idx).clamp(0.0, 1.0)
        obs_top = torch.log1p(ent_obs[top_idx].clamp_min(0.0)) / 5.0

        scal = torch.stack(
            [z_rel, z_prob, sg_top, sm_top, sl_top, sro_top, sro_f_top, so_top, pc_top, obs_top], dim=-1
        ).to(h_top.dtype)
        cand_toks = self.cand_in(torch.cat([h_top, e_top, sid_top, scal], dim=-1))
        q_tok = self.q_tok_proj(torch.cat([q_probe, r_qc], dim=-1)).unsqueeze(1)

        seq = torch.cat([q_tok, cand_toks], dim=1)
        sn = self.norm1(seq)
        attn_out, _ = self.attn(sn, sn, sn, need_weights=False)
        seq = seq + self.drop(attn_out)
        seq = seq + self.drop(self.ffn(self.norm2(seq)))

        q_ref = seq[:, 0:1, :].expand(-1, k_sel, -1)
        c_ref = seq[:, 1:, :]
        delta = self.out_head(torch.cat([c_ref, c_ref * q_ref], dim=-1)).squeeze(-1)
        delta = delta - delta.mean(dim=-1, keepdim=True)
        g_rr = torch.tanh(self.rerank_gate)
        return z_base.scatter_add(1, top_idx, (g_rr * delta).to(z_base.dtype))


class IterativeRelayCore(nn.Module):
    """Weight-shared iterative evidence relay over historical edges and semantic codes."""

    def __init__(
        self,
        num_entities: int,
        k1: int,
        k2: int,
        k3: int,
        c1: torch.Tensor,
        c2: torch.Tensor,
        hidden_dim: int = 200,
        relay_dim: int = 64,
        frontier_topk: int = 32,
        rerank_topk: int = 32,
        code_rel_dim: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_ent = int(num_entities)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.k3 = int(k3)
        self.relay_dim = int(relay_dim)
        self.frontier_topk = int(frontier_topk)
        self.rerank_topk = int(rerank_topk)
        self.code_rel_dim = int(code_rel_dim)

        self.register_buffer("c1", c1.clone())
        self.register_buffer("c2", c2.clone())
        self.register_buffer("c1_sqrt_cnt", torch.bincount(c1, minlength=self.k1).clamp_min(1).float().sqrt())
        self.register_buffer("c2_sqrt_cnt", torch.bincount(c2, minlength=self.k2).clamp_min(1).float().sqrt())

        self.q_proj = nn.Linear(hidden_dim, relay_dim)
        self.q_norm = nn.LayerNorm(relay_dim)
        self.cand_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.rel_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.p1_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.p2_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.p3_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.depth_enc = ContinuousDepthEncoder(relay_dim)

        time_freqs = torch.exp(torch.linspace(0.0, -4.0, relay_dim // 2))
        self.register_buffer("time_freqs", time_freqs)
        self.edge_op = nn.Sequential(nn.Linear(2 * relay_dim, relay_dim), nn.GELU(), nn.Linear(relay_dim, relay_dim))
        self.edge_att_q = nn.Linear(2 * relay_dim, relay_dim, bias=False)
        self.edge_att_k = nn.Linear(relay_dim, relay_dim, bias=False)
        self.max_proj = nn.Linear(relay_dim, relay_dim, bias=False)
        self.max_gate = nn.Parameter(torch.tensor(0.05))

        self.code_gru = nn.GRUCell(relay_dim, relay_dim)
        self.code_q_fuse = nn.Linear(3 * relay_dim, relay_dim)
        self.code_score = nn.Linear(relay_dim, 1, bias=False)
        nn.init.normal_(self.code_score.weight, std=0.08)
        self.sid_temp = nn.Parameter(torch.tensor(0.25))
        self.code_scale = nn.Parameter(torch.tensor(0.6))

        self.code_gru3 = nn.GRUCell(relay_dim, relay_dim)
        self.code_q3_fuse = nn.Linear(4 * relay_dim, relay_dim)
        self.code_score3 = nn.Linear(relay_dim, 1, bias=False)
        nn.init.normal_(self.code_score3.weight, std=0.06)
        self.sid_temp3 = nn.Parameter(torch.tensor(0.25))
        self.l3_gate = nn.Parameter(torch.tensor(0.10))

        self.code_rel_sig = nn.Linear(relay_dim, code_rel_dim, bias=False)
        self.code_q_rel = nn.Linear(2 * relay_dim, code_rel_dim, bias=False)
        self.m1_prop = nn.Linear(relay_dim, relay_dim, bias=False)
        self.m2_prop = nn.Linear(relay_dim, relay_dim, bias=False)
        self.m12_prop = nn.Linear(relay_dim, relay_dim, bias=False)
        self.m21_prop = nn.Linear(relay_dim, relay_dim, bias=False)
        self.m1_norm = nn.LayerNorm(relay_dim)
        self.m2_norm = nn.LayerNorm(relay_dim)
        self.diff_gate_self = nn.Parameter(torch.tensor(0.08))
        self.diff_gate_cross = nn.Parameter(torch.tensor(0.06))
        self.diff_rel_scale = nn.Parameter(torch.tensor(2.0))

        self.node_gru = nn.GRUCell(2 * relay_dim, relay_dim)
        self.node_norm = nn.LayerNorm(relay_dim)
        self.drop = nn.Dropout(dropout)
        self.node_score = nn.Linear(relay_dim, 1, bias=False)
        self.match_weight = nn.Parameter(torch.zeros(relay_dim))
        nn.init.normal_(self.node_score.weight, std=0.05)
        nn.init.normal_(self.match_weight, std=0.05)

        self.loop_gate = nn.Linear(relay_dim + 2, 1)
        nn.init.zeros_(self.loop_gate.weight)
        nn.init.zeros_(self.loop_gate.bias)

        self.sid_gate = nn.Linear(3, 1)
        with torch.no_grad():
            self.sid_gate.weight.copy_(torch.tensor([[2.0, 1.5, 1.0]]))
            self.sid_gate.bias.fill_(-1.5)

        self.reranker = TopKCandidateReranker(relay_dim=relay_dim, n_heads=4, dropout=dropout)

    def _encode_age(self, ages: torch.Tensor) -> torch.Tensor:
        a = torch.log1p(ages.float().clamp_min(0.0))[..., None] * self.time_freqs
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)

    def _build_code_graphs(
        self,
        coarse_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        r_cur_l: torch.Tensor,
        c1_top: torch.Tensor,
        c2_top: torch.Tensor,
    ) -> Dict[str, object]:
        dev = r_cur_l.device
        dtype = r_cur_l.dtype
        e_src, e_rel, e_dst, e_age = coarse_edges
        k1, k2, dr = self.k1, self.k2, self.code_rel_dim
        if len(e_src) == 0:
            return {"has_code_graph": False}
        if len(e_src) > 6000:
            e_src, e_rel, e_dst, e_age = e_src[-6000:], e_rel[-6000:], e_dst[-6000:], e_age[-6000:]

        with torch.no_grad():
            w_e = torch.exp(-0.02 * (e_age.float() - 1.0).clamp_min(0.0)).to(dtype)
            u1, v1 = c1_top[e_src], c1_top[e_dst]
            u2, v2 = c2_top[e_src], c2_top[e_dst]
            idx11 = v1 * k1 + u1
            idx22 = v2 * k2 + u2

            a11_raw = torch.zeros(k1 * k1, dtype=dtype, device=dev)
            a11_raw.index_add_(0, idx11, w_e)
            a11_v = a11_raw.view(k1, k1) + 0.25 * torch.eye(k1, dtype=dtype, device=dev)
            log_a11 = torch.log((a11_v / a11_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6))

            a22_raw = torch.zeros(k2 * k2, dtype=dtype, device=dev)
            a22_raw.index_add_(0, idx22, w_e)
            a22_v = a22_raw.view(k2, k2) + 0.25 * torch.eye(k2, dtype=dtype, device=dev)
            log_a22 = torch.log((a22_v / a22_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6))

            a12 = torch.zeros(k1 * k2, dtype=dtype, device=dev)
            a12.index_add_(0, v1 * k2 + u2, w_e)
            a12 = a12.view(k1, k2)
            a12 = a12 / a12.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            a21 = torch.zeros(k2 * k1, dtype=dtype, device=dev)
            a21.index_add_(0, v2 * k1 + u1, w_e)
            a21 = a21.view(k2, k1)
            a21 = a21 / a21.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        r_sig = torch.index_select(F.normalize(self.code_rel_sig(r_cur_l), dim=-1), 0, e_rel)
        wr_e = w_e[:, None] * r_sig

        r11 = torch.zeros((k1 * k1, dr), dtype=dtype, device=dev)
        r11.index_add_(0, idx11, wr_e)
        r11 = (r11 / a11_raw.clamp_min(1e-6)[:, None]).view(k1, k1, dr)

        r22 = torch.zeros((k2 * k2, dr), dtype=dtype, device=dev)
        r22.index_add_(0, idx22, wr_e)
        r22 = (r22 / a22_raw.clamp_min(1e-6)[:, None]).view(k2, k2, dr)

        return {
            "log_a11": log_a11, "log_a22": log_a22, "a12": a12, "a21": a21,
            "r11": r11, "r22": r22, "has_code_graph": True,
        }

    def prepare_timestamp_cache(
        self,
        e_cand: torch.Tensor,
        r_cur: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        p3: torch.Tensor,
        loop_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        coarse_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        evol_sid: Dict[str, torch.Tensor],
        l3_sid: Dict[str, torch.Tensor],
        stream_obs: torch.Tensor,
    ) -> Dict[str, object]:
        dev = e_cand.device
        e_cand_l = F.normalize(self.cand_proj(e_cand), dim=-1)
        r_cur_l = F.normalize(self.rel_proj(r_cur), dim=-1)
        p1_l = F.normalize(self.p1_proj(p1), dim=-1)
        p2_l = F.normalize(self.p2_proj(p2), dim=-1)
        p3_l = F.normalize(self.p3_proj(p3), dim=-1)

        idx1, w1_sp = evol_sid["idx1"], evol_sid["w1"]
        idx2, w2_sp = evol_sid["idx2"], evol_sid["w2"]
        c1_top, c2_top = idx1[:, 0], idx2[:, 0]
        pi1_t = torch.zeros((self.k1, self.n_ent), dtype=e_cand_l.dtype, device=dev)
        pi1_t.scatter_add_(0, idx1.T, w1_sp.T)
        c1_sqrt = pi1_t.sum(dim=-1).clamp_min(1.0).sqrt()

        pi2_t = torch.zeros((self.k2, self.n_ent), dtype=e_cand_l.dtype, device=dev)
        pi2_t.scatter_add_(0, idx2.T, w2_sp.T)
        c2_sqrt = pi2_t.sum(dim=-1).clamp_min(1.0).sqrt()

        idx3, w3_sp = l3_sid["idx3"], l3_sid["w3"]
        l3_gate_obs = (1.0 - torch.exp(-0.45 * stream_obs.float().clamp_min(0.0))).to(e_cand_l.dtype)
        pi3_t = torch.zeros((self.k3, self.n_ent), dtype=e_cand_l.dtype, device=dev)
        pi3_t.scatter_add_(0, idx3.T, (w3_sp * l3_gate_obs[:, None]).T)
        c3_sqrt = pi3_t.sum(dim=-1).clamp_min(1.0).sqrt()

        sid_vec_l = F.normalize((pi1_t.T @ p1_l) + (pi2_t.T @ p2_l) + 0.5 * (pi3_t.T @ p3_l), dim=-1)
        code_g = self._build_code_graphs(coarse_edges, r_cur_l, c1_top, c2_top)

        e_src, e_rel, e_dst, e_age = loop_edges
        has_edges = len(e_src) > 0
        if has_edges:
            edge_feat = self.edge_op(
                torch.cat([torch.index_select(r_cur_l, 0, e_rel), self._encode_age(e_age).to(e_cand_l.dtype)], dim=-1)
            )
            edge_k = self.edge_att_k(edge_feat)
            dst_deg = torch.bincount(e_dst, minlength=self.n_ent).float().clamp_min(1.0).sqrt()
        else:
            edge_feat = edge_k = e_cand_l.new_zeros((0, self.relay_dim))
            dst_deg = e_cand_l.new_ones(self.n_ent)

        return {
            "e_cand_l": e_cand_l, "r_cur_l": r_cur_l, "p1_l": p1_l, "p2_l": p2_l, "p3_l": p3_l,
            "sid_vec_l": sid_vec_l, "idx1": idx1, "w1_sp": w1_sp, "idx2": idx2, "w2_sp": w2_sp,
            "pi1_t": pi1_t, "pi2_t": pi2_t, "c1_sqrt": c1_sqrt, "c2_sqrt": c2_sqrt, "soft_m": idx1.shape[1],
            "idx3": idx3, "w3_sp": w3_sp, "l3_gate_obs": l3_gate_obs, "pi3_t": pi3_t, "c3_sqrt": c3_sqrt, "m3": idx3.shape[1],
            "code_g": code_g, "e_src": e_src, "e_dst": e_dst, "has_edges": has_edges,
            "edge_feat": edge_feat, "edge_k": edge_k, "dst_deg": dst_deg,
        }

    def run_chunk(
        self,
        sub_c: torch.Tensor,
        rel_c: torch.Tensor,
        q0_c: torch.Tensor,
        z0_c: torch.Tensor,
        u0_c: torch.Tensor,
        c_sro_c: torch.Tensor,
        c_sro_fast_c: torch.Tensor,
        c_so_c: torch.Tensor,
        pair_compat_c: torch.Tensor,
        ent_obs: torch.Tensor,
        cache: Dict[str, object],
        num_loops: int = 3,
        halt_mode: str = "early_halt",
        halt_uncertainty_thresh: float = 0.22,
        halt_kl_thresh: float = 0.008,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, int]:
        dev = sub_c.device
        bc_full = len(sub_c)
        n_ent = self.n_ent
        d_l = self.relay_dim
        scale_att = 1.0 / math.sqrt(d_l)

        e_cand_l: torch.Tensor = cache["e_cand_l"]
        r_cur_l: torch.Tensor = cache["r_cur_l"]
        p1_l: torch.Tensor = cache["p1_l"]
        p2_l: torch.Tensor = cache["p2_l"]
        p3_l: torch.Tensor = cache["p3_l"]
        sid_vec_l: torch.Tensor = cache["sid_vec_l"]
        idx1, w1_sp, idx2, w2_sp = cache["idx1"], cache["w1_sp"], cache["idx2"], cache["w2_sp"]
        pi1_t, pi2_t = cache["pi1_t"], cache["pi2_t"]
        c1_sqrt, c2_sqrt, soft_m = cache["c1_sqrt"], cache["c2_sqrt"], cache["soft_m"]
        idx3, w3_sp, l3_obs = cache["idx3"], cache["w3_sp"], cache["l3_gate_obs"]
        pi3_t, c3_sqrt, m3 = cache["pi3_t"], cache["c3_sqrt"], cache["m3"]
        code_g = cache["code_g"]
        e_src, e_dst, has_edges = cache["e_src"], cache["e_dst"], cache["has_edges"]
        edge_feat, edge_k, dst_deg = cache["edge_feat"], cache["edge_k"], cache["dst_deg"]

        q_probe_full = self.q_norm(self.q_proj(q0_c))
        r_qc_full = torch.index_select(r_cur_l, 0, rel_c)
        dtype = q_probe_full.dtype

        do_compact = (not self.training) and (halt_mode == "early_halt")
        step_logits: List[torch.Tensor] = [z0_c] if not do_compact else []
        out_logits = z0_c.clone()
        out_depths = torch.zeros(bc_full, dtype=torch.long, device=dev)
        active_edge_ops = 0

        if do_compact:
            keep0 = ~(u0_c <= halt_uncertainty_thresh)
            orig_idx = keep0.nonzero(as_tuple=True)[0]
            if len(orig_idx) == 0:
                return [out_logits], out_logits, out_depths, 0
            sub_a = sub_c[orig_idx]
            q_probe = q_probe_full[orig_idx]
            r_qc = r_qc_full[orig_idx]
            z0_a = z0_c[orig_idx]
            u0_a = u0_c[orig_idx]
            c_sro_a = c_sro_c[orig_idx]
            c_sro_fast_a = c_sro_fast_c[orig_idx]
            c_so_a = c_so_c[orig_idx]
            pair_compat_a = pair_compat_c[orig_idx]
            prev_top_idx = z0_a.topk(16, dim=-1).indices
            prev_top_p = F.softmax(z0_a.gather(1, prev_top_idx).float(), dim=-1)
        else:
            orig_idx = torch.arange(bc_full, device=dev)
            sub_a, q_probe, r_qc = sub_c, q_probe_full, r_qc_full
            z0_a, u0_a, c_sro_a, c_sro_fast_a, c_so_a, pair_compat_a = (
                z0_c, u0_c, c_sro_c, c_sro_fast_c, c_so_c, pair_compat_c
            )
            prev_top_idx = prev_top_p = None

        ba = len(sub_a)
        b_idx = torch.arange(ba, device=dev)
        zero_row = torch.zeros((1, d_l), dtype=dtype, device=dev)

        active_flat = b_idx * n_ent + sub_a
        h_vals = torch.cat([zero_row, q_probe], dim=0)
        slot_map = torch.zeros(ba * n_ent, dtype=torch.int32, device=dev)
        slot_map[active_flat] = torch.arange(1, ba + 1, dtype=torch.int32, device=dev)

        active_mask = torch.zeros((ba, n_ent), dtype=torch.bool, device=dev)
        active_mask[b_idx, sub_a] = True

        h_anchor_vals: Optional[torch.Tensor] = None
        anchor_flat: Optional[torch.Tensor] = None
        anchor_slot_map: Optional[torch.Tensor] = None
        prev_delta_vals: Optional[torch.Tensor] = None

        m1_state = torch.zeros((ba, self.k1, d_l), dtype=dtype, device=dev)
        m2_state = torch.zeros((ba, self.k2, d_l), dtype=dtype, device=dev)
        m3_state = torch.zeros((ba, self.k3, d_l), dtype=dtype, device=dev)

        for k in range(1, num_loops + 1):
            ba = len(orig_idx)
            if ba == 0:
                break
            b_idx = torch.arange(ba, device=dev)
            d_emb = self.depth_enc(k, dev, dtype)[None, :].expand(ba, -1)

            # 1. Frontier selection
            if k == 1:
                frontier_bool = torch.zeros((ba, n_ent), dtype=torch.bool, device=dev)
                frontier_bool[b_idx, sub_a] = True
            else:
                delta_norm = torch.zeros((ba, n_ent), dtype=torch.float32, device=dev)
                if prev_delta_vals is not None and len(active_flat) > 0:
                    delta_norm.view(-1)[active_flat] = prev_delta_vals
                k_f = min(self.frontier_topk, n_ent)
                top_vals, top_idx = delta_norm.topk(k_f, dim=-1)
                frontier_bool = torch.zeros((ba, n_ent), dtype=torch.bool, device=dev)
                frontier_bool.scatter_(1, top_idx, top_vals > 1e-6)

            # 2. Historical edge propagation (Eq. 5)
            touched_mask = active_mask.clone()
            flat_dst: Optional[torch.Tensor] = None
            msg: Optional[torch.Tensor] = None
            if has_edges:
                active_src = frontier_bool[:, e_src]
                b_e, e_e = active_src.nonzero(as_tuple=True)
                active_edge_ops += len(b_e)
                if len(b_e) > 0:
                    es, ed = e_src[e_e], e_dst[e_e]
                    h_u = torch.index_select(h_vals, 0, slot_map[b_e * n_ent + es].long())
                    q_att = self.edge_att_q(torch.cat([q_probe, r_qc], dim=-1))
                    q_att_e = torch.index_select(q_att, 0, b_e)
                    edge_k_e = torch.index_select(edge_k, 0, e_e)
                    edge_f_e = torch.index_select(edge_feat, 0, e_e)
                    att = torch.sigmoid(((h_u + q_att_e) * edge_k_e).sum(dim=-1) * scale_att)
                    msg = att[:, None] * (h_u * edge_f_e)
                    flat_dst = b_e * n_ent + ed
                    touched_mask[b_e, ed] = True

            # 3. Semantic code relay (Eqs. 6-8)
            act_b = active_flat // n_ent
            act_u = active_flat % n_ent
            act_h = h_vals[1:]

            agg1 = torch.zeros((ba * self.k1, d_l), dtype=dtype, device=dev)
            agg2 = torch.zeros((ba * self.k2, d_l), dtype=dtype, device=dev)
            w1_act = torch.index_select(w1_sp, 0, act_u)
            w2_act = torch.index_select(w2_sp, 0, act_u)
            idx1_act = idx1[act_u]
            idx2_act = idx2[act_u]
            act_b_k1 = act_b * self.k1
            act_b_k2 = act_b * self.k2
            for mi in range(soft_m):
                agg1.index_add_(0, act_b_k1 + idx1_act[:, mi], act_h * w1_act[:, mi:mi + 1])
                agg2.index_add_(0, act_b_k2 + idx2_act[:, mi], act_h * w2_act[:, mi:mi + 1])
            agg1 = agg1.view(ba, self.k1, d_l) / c1_sqrt[None, :, None]
            agg2 = agg2.view(ba, self.k2, d_l) / c2_sqrt[None, :, None]
            m1_state = self.code_gru(agg1.reshape(-1, d_l), m1_state.reshape(-1, d_l)).view(ba, self.k1, d_l)
            m2_state = self.code_gru(agg2.reshape(-1, d_l), m2_state.reshape(-1, d_l)).view(ba, self.k2, d_l)

            if code_g["has_code_graph"]:
                q_rel_sig = F.normalize(self.code_q_rel(torch.cat([q_probe, r_qc], dim=-1)), dim=-1)
                r_scale = self.diff_rel_scale.abs().clamp(0.2, 6.0)
                rel_bias1 = torch.einsum("bd,ijd->bij", q_rel_sig, code_g["r11"]) * r_scale
                rel_bias2 = torch.einsum("bd,ijd->bij", q_rel_sig, code_g["r22"]) * r_scale
                att11 = F.softmax(code_g["log_a11"][None] + rel_bias1, dim=-1)
                att22 = F.softmax(code_g["log_a22"][None] + rel_bias2, dim=-1)

                m1_self = self.m1_norm(torch.einsum("bij,bjd->bid", att11, self.m1_prop(m1_state)))
                m2_self = self.m2_norm(torch.einsum("bij,bjd->bid", att22, self.m2_prop(m2_state)))
                m1_cross = self.m1_norm(torch.einsum("ij,bjd->bid", code_g["a12"], self.m12_prop(m2_state)))
                m2_cross = self.m2_norm(torch.einsum("ij,bjd->bid", code_g["a21"], self.m21_prop(m1_state)))
                g_s, g_c = torch.tanh(self.diff_gate_self), torch.tanh(self.diff_gate_cross)
                m1_state = m1_state + g_s * m1_self + g_c * m1_cross
                m2_state = m2_state + g_s * m2_self + g_c * m2_cross

            q_step = F.normalize(self.code_q_fuse(torch.cat([q_probe, r_qc, d_emb], dim=-1)), dim=-1)
            temp = self.sid_temp.abs().clamp(0.05, 1.0)
            l1 = (q_step @ p1_l.T) / temp + 0.25 * (m1_state * q_step[:, None, :]).sum(-1)
            l2 = (q_step @ p2_l.T) / temp + 0.25 * (m2_state * q_step[:, None, :]).sum(-1)
            w1, w2 = F.softmax(l1, dim=-1), F.softmax(l2, dim=-1)

            ctx_12 = (
                torch.einsum("bk,bkd->bd", w1, m1_state + p1_l[None])
                + torch.einsum("bk,bkd->bd", w2, m2_state + p2_l[None])
            )
            code1_msg = self.code_scale * w1[:, :, None] * m1_state
            code2_msg = self.code_scale * w2[:, :, None] * m2_state
            s_m1, s_m2 = self.code_score(code1_msg).squeeze(-1), self.code_score(code2_msg).squeeze(-1)
            lp1_k, lp2_k = F.log_softmax(l1, dim=-1), F.log_softmax(l2, dim=-1)

            s_code_k = s_m1 @ pi1_t + s_m2 @ pi2_t
            sid_logp_k = lp1_k @ pi1_t + lp2_k @ pi2_t

            agg3 = torch.zeros((ba * self.k3, d_l), dtype=dtype, device=dev)
            w3_act = torch.index_select(w3_sp, 0, act_u) * l3_obs[act_u][:, None]
            idx3_act = idx3[act_u]
            act_b_k3 = act_b * self.k3
            for mi in range(m3):
                agg3.index_add_(0, act_b_k3 + idx3_act[:, mi], act_h * w3_act[:, mi:mi + 1])
            agg3 = agg3.view(ba, self.k3, d_l) / c3_sqrt[None, :, None]
            m3_state = self.code_gru3(agg3.reshape(-1, d_l), m3_state.reshape(-1, d_l)).view(ba, self.k3, d_l)

            code3_msg: Optional[torch.Tensor] = None
            ctx_p = ctx_12
            if k >= 2:
                q_res3 = F.normalize(self.code_q3_fuse(torch.cat([q_probe, ctx_12, r_qc, d_emb], dim=-1)), dim=-1)
                temp3 = self.sid_temp3.abs().clamp(0.05, 1.0)
                l3 = (q_res3 @ p3_l.T) / temp3 + 0.25 * (m3_state * q_res3[:, None, :]).sum(-1)
                w3 = F.softmax(l3, dim=-1)
                g3 = torch.tanh(self.l3_gate)
                ctx_p = ctx_12 + g3 * torch.einsum("bk,bkd->bd", w3, m3_state + p3_l[None])
                code3_msg = (g3 * self.code_scale) * w3[:, :, None] * m3_state
                s_m3 = self.code_score3(code3_msg).squeeze(-1)
                lp3_k = F.log_softmax(l3, dim=-1)
                s_code_k = s_code_k + (s_m3 @ pi3_t)
                sid_logp_k = sid_logp_k + g3.abs() * (lp3_k @ pi3_t)

            q_probe = self.q_norm(q_probe + 0.25 * ctx_p)

            # 4. Sparse active-entity state update
            new_flat_idx = touched_mask.view(-1).nonzero(as_tuple=True)[0]
            m_new = len(new_flat_idx)
            if m_new > 0:
                new_slot_map = torch.zeros(ba * n_ent, dtype=torch.int32, device=dev)
                new_slot_map[new_flat_idx] = torch.arange(1, m_new + 1, dtype=torch.int32, device=dev)
                b_t = new_flat_idx // n_ent
                u_t = new_flat_idx % n_ent

                if msg is not None and flat_dst is not None:
                    dst_pos = (new_slot_map[flat_dst] - 1).long()
                    a_sum_sub = torch.zeros((m_new, d_l), dtype=dtype, device=dev)
                    a_sum_sub.index_add_(0, dst_pos, msg)
                    a_max_sub = torch.zeros((m_new, d_l), dtype=dtype, device=dev)
                    a_max_sub.scatter_reduce_(0, dst_pos[:, None].expand(-1, d_l), msg, reduce="amax", include_self=False)
                    msg_sub = (a_sum_sub / dst_deg[u_t, None]) + torch.tanh(self.max_gate) * self.max_proj(a_max_sub)
                else:
                    msg_sub = torch.zeros((m_new, d_l), dtype=dtype, device=dev)

                p1_flat = code1_msg.reshape(ba * self.k1, d_l)
                p2_flat = code2_msg.reshape(ba * self.k2, d_l)
                w1_ut = torch.index_select(w1_sp, 0, u_t)
                w2_ut = torch.index_select(w2_sp, 0, u_t)
                idx1_ut = idx1[u_t]
                idx2_ut = idx2[u_t]
                b_k1 = b_t * self.k1
                b_k2 = b_t * self.k2
                for mi in range(soft_m):
                    msg_sub = (
                        msg_sub
                        + torch.index_select(p1_flat, 0, b_k1 + idx1_ut[:, mi]) * w1_ut[:, mi:mi + 1]
                        + torch.index_select(p2_flat, 0, b_k2 + idx2_ut[:, mi]) * w2_ut[:, mi:mi + 1]
                    )
                if code3_msg is not None:
                    p3_flat = code3_msg.reshape(ba * self.k3, d_l)
                    w3_ut = torch.index_select(w3_sp, 0, u_t) * l3_obs[u_t][:, None]
                    idx3_ut = idx3[u_t]
                    b_k3 = b_t * self.k3
                    for mi in range(m3):
                        msg_sub = msg_sub + torch.index_select(p3_flat, 0, b_k3 + idx3_ut[:, mi]) * w3_ut[:, mi:mi + 1]
                msg_sub = self.drop(msg_sub)

                h_old = _sparse_slot_lookup(h_vals, slot_map[new_flat_idx])
                anc_sub = (
                    h_old
                    if (h_anchor_vals is None or anchor_slot_map is None)
                    else _sparse_slot_lookup(h_anchor_vals, anchor_slot_map[new_flat_idx])
                )
                upd_sub = self.node_norm(self.node_gru(torch.cat([msg_sub, anc_sub], dim=-1), h_old))
                eta = 0.90 if k == 1 else (0.85 / (1.0 + 0.15 * float(k - 1)))
                h_new_sub = (1.0 - eta) * h_old + eta * upd_sub

                with torch.no_grad():
                    prev_delta_vals = torch.linalg.vector_norm((h_new_sub - h_old).float(), dim=-1)
                h_vals = torch.cat([zero_row, h_new_sub], dim=0)
                slot_map = new_slot_map
                active_flat = new_flat_idx
                active_mask = touched_mask
            else:
                prev_delta_vals = None

            if k == 1:
                h_anchor_vals = h_vals.detach() if not self.training else h_vals
                anchor_flat = active_flat
                anchor_slot_map = slot_map

            # 5. Score refinement (Eq. 9) and candidate reranking
            s_graph_k = torch.zeros((ba, n_ent), dtype=torch.float32, device=dev)
            if len(active_flat) > 0:
                s_graph_k = s_graph_k.view(-1).scatter(
                    0, active_flat, self.node_score(h_vals[1:]).squeeze(-1).float()
                ).view(ba, n_ent)

            s_match_k = (q_probe * self.match_weight) @ e_cand_l.T
            g_in = torch.cat([q_probe, u0_a[:, None], torch.full((ba, 1), math.log1p(float(k)), dtype=dtype, device=dev)], dim=-1)
            g_k = torch.sigmoid(self.loop_gate(g_in))

            unseen_sro = torch.exp(-c_sro_a)
            obs_sparse = torch.exp(-0.2 * ent_obs)
            gw, gb = self.sid_gate.weight[0], self.sid_gate.bias[0]
            gamma_k = 0.40 * torch.sigmoid(gw[0] * u0_a[:, None] + gw[1] * unseen_sro + gw[2] * obs_sparse[None, :] + gb)
            z_k = z0_a + g_k * (s_graph_k + s_code_k + s_match_k) + gamma_k * sid_logp_k

            z_k = self.reranker(
                z_base=z_k, q_probe=q_probe, r_qc=r_qc,
                h_vals=h_vals, slot_map=slot_map, e_cand_l=e_cand_l, sid_vec_l=sid_vec_l,
                s_graph_k=s_graph_k, s_code_k=s_code_k, sid_logp_k=sid_logp_k,
                c_sro_a=c_sro_a, c_sro_fast_a=c_sro_fast_a, c_so_a=c_so_a,
                pair_compat_a=pair_compat_a, ent_obs=ent_obs, topk=self.rerank_topk,
            )

            if not do_compact:
                step_logits.append(z_k)
                out_logits = z_k
                out_depths.fill_(k)
            else:
                out_logits[orig_idx] = z_k
                out_depths[orig_idx] = k
                if k < num_loops:
                    top16_v, top16_i = z_k.topk(16, dim=-1)
                    cur_top_p = F.softmax(top16_v.float(), dim=-1)
                    ent_16 = -(cur_top_p * cur_top_p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(16.0)
                    u_k = 0.5 * (ent_16 + 1.0 - (cur_top_p[:, 0] - cur_top_p[:, 1]))
                    p_on_prev = F.softmax(z_k.gather(1, prev_top_idx).float(), dim=-1)
                    kl_16 = (p_on_prev * (p_on_prev.clamp_min(1e-12).log() - prev_top_p.clamp_min(1e-12).log())).sum(dim=-1)
                    keep_local = ~((u_k <= halt_uncertainty_thresh) | (kl_16 <= halt_kl_thresh))
                    prev_top_idx_next, prev_top_p_next = top16_i, cur_top_p

                    n_keep = int(keep_local.sum().item())
                    if n_keep == 0:
                        break
                    if n_keep < int(0.85 * ba):
                        orig_idx = orig_idx[keep_local]
                        old_to_new = torch.full((ba,), -1, dtype=torch.long, device=dev)
                        old_to_new[keep_local] = torch.arange(n_keep, device=dev)

                        sub_a, q_probe, r_qc = sub_a[keep_local], q_probe[keep_local], r_qc[keep_local]
                        z0_a, u0_a = z0_a[keep_local], u0_a[keep_local]
                        c_sro_a, c_sro_fast_a = c_sro_a[keep_local], c_sro_fast_a[keep_local]
                        c_so_a, pair_compat_a = c_so_a[keep_local], pair_compat_a[keep_local]
                        active_mask = active_mask[keep_local]
                        m1_state, m2_state, m3_state = m1_state[keep_local], m2_state[keep_local], m3_state[keep_local]
                        prev_top_idx, prev_top_p = prev_top_idx_next[keep_local], prev_top_p_next[keep_local]

                        keep_act = keep_local[active_flat // n_ent]
                        kept_flat = active_flat[keep_act]
                        active_flat = old_to_new[kept_flat // n_ent] * n_ent + (kept_flat % n_ent)
                        h_vals = torch.cat([zero_row, h_vals[1:][keep_act]], dim=0)
                        slot_map = torch.zeros(n_keep * n_ent, dtype=torch.int32, device=dev)
                        if len(active_flat) > 0:
                            slot_map[active_flat] = torch.arange(1, len(active_flat) + 1, dtype=torch.int32, device=dev)
                        if prev_delta_vals is not None:
                            prev_delta_vals = prev_delta_vals[keep_act]

                        if h_anchor_vals is not None and anchor_flat is not None:
                            keep_anc = keep_local[anchor_flat // n_ent]
                            kept_anc = anchor_flat[keep_anc]
                            anchor_flat = old_to_new[kept_anc // n_ent] * n_ent + (kept_anc % n_ent)
                            h_anchor_vals = torch.cat([zero_row, h_anchor_vals[1:][keep_anc]], dim=0)
                            anchor_slot_map = torch.zeros(n_keep * n_ent, dtype=torch.int32, device=dev)
                            if len(anchor_flat) > 0:
                                anchor_slot_map[anchor_flat] = torch.arange(1, len(anchor_flat) + 1, dtype=torch.int32, device=dev)
                    else:
                        prev_top_idx, prev_top_p = prev_top_idx_next, prev_top_p_next

        return step_logits, out_logits, out_depths, active_edge_ops


class IQTKGModel(nn.Module):
    """Full IQTKG model for temporal knowledge graph extrapolation."""

    def __init__(
        self,
        num_entities: int,
        num_directed_relations: int,
        code_pack: Dict[str, object],
        hidden_dim: int = 200,
        relay_dim: int = 64,
        k3: int = 64,
        frontier_topk: int = 32,
        rerank_topk: int = 32,
        soft_topm: int = 3,
        num_loops: int = 3,
        aux_lambda: float = 0.30,
        dropout: float = 0.2,
        ent_id_drop: float = 0.20,
        prior_drop: float = 0.10,
        edge_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_ent = int(num_entities)
        self.n_rel = int(num_directed_relations)
        self.hidden_dim = int(hidden_dim)
        self.k1 = int(code_pack["k1"])
        self.k2 = int(code_pack["k2"])
        self.k3 = int(k3)
        self.soft_topm = int(min(soft_topm, self.k1, self.k2, self.k3))
        self.default_num_loops = int(num_loops)
        self.aux_lambda = float(aux_lambda)
        self.ent_id_drop = float(ent_id_drop)
        self.prior_drop = float(prior_drop)
        self.edge_drop = float(edge_drop)

        self.register_buffer("c1", code_pack["c1"].clone())
        self.register_buffer("c2", code_pack["c2"].clone())
        self.register_buffer("c1_cnt", torch.bincount(code_pack["c1"], minlength=self.k1).clamp_min(1).float()[:, None], persistent=False)
        self.register_buffer("c2_cnt", torch.bincount(code_pack["c2"], minlength=self.k2).clamp_min(1).float()[:, None], persistent=False)
        self.register_buffer("train_freq", code_pack["train_freq"].clone().float())
        self.register_buffer("lex_ent_idx", code_pack["lex_ent_idx"].clone())
        self.register_buffer("lex_word_idx", code_pack["lex_word_idx"].clone())
        self.register_buffer("lex_edge_type", code_pack["lex_edge_type"].clone())
        self.register_buffer(
            "lex_edge_onehot",
            F.one_hot(code_pack["lex_edge_type"].long(), 4).float()
            if len(code_pack["lex_edge_type"]) > 0
            else torch.zeros((0, 4), dtype=torch.float32),
            persistent=False,
        )

        # Temporal encoder and initial decoder
        self.ent_emb = nn.Embedding(self.n_ent, hidden_dim)
        self.rel_emb = nn.Embedding(self.n_rel, hidden_dim)
        nn.init.normal_(self.ent_emb.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.xavier_normal_(self.rel_emb.weight)

        self.static_anchor = StaticLexicalAnchor(int(code_pack["num_words"]), hidden_dim, dropout=dropout)
        self.local_gnn1 = PureRelGraphLayer(hidden_dim, dropout=dropout)
        self.local_gnn2 = PureRelGraphLayer(hidden_dim, dropout=dropout)
        self.global_gnn = PureRelGraphLayer(hidden_dim, dropout=dropout)

        self.time_weight = nn.Parameter(torch.randn(1, hidden_dim))
        self.time_bias = nn.Parameter(torch.randn(1, hidden_dim))
        self.time_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.entity_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.rel_time_gate = nn.Linear(hidden_dim, hidden_dim)

        self.w_qmask = nn.Linear(2 * hidden_dim, hidden_dim)
        self.w_loc_att = nn.Linear(hidden_dim, hidden_dim)
        self.w_glob_att = nn.Linear(hidden_dim, hidden_dim)
        self.loc_glob_alpha = nn.Parameter(torch.tensor(2.2))

        self.decoder = ConvTransEDecoder(hidden_dim, inp_drop=dropout, feat_drop=dropout, hid_drop=dropout)
        self.prior = CausalRecurrencePrior(self.n_rel, self.k1, self.k2)

        # Semantic codebooks
        self.codebook_c1 = LinearCodebook(self.k1, hidden_dim, init_std=0.2)
        self.codebook_c2 = LinearCodebook(self.k2, hidden_dim, init_std=0.2)
        self.codebook_c3 = LinearCodebook(self.k3, hidden_dim, init_std=0.2, orth_init=True)
        self.sid_in_scale = nn.Parameter(torch.tensor(0.40))
        self.sid_q1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.sid_q2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.sid_p1_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.sid_p2_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.sid_p3_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.sid_temp = nn.Parameter(torch.tensor(0.25))
        self.sid_gate0 = nn.Linear(3, 1)
        with torch.no_grad():
            self.sid_gate0.weight.copy_(torch.tensor([[2.0, 1.5, 1.0]]))
            self.sid_gate0.bias.fill_(-1.5)

        self.evol_proj1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.evol_proj2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.evol_temp = nn.Parameter(torch.tensor(0.20))
        self.evol_gate = nn.Linear(4, 1)
        with torch.no_grad():
            self.evol_gate.weight.copy_(torch.tensor([[1.4, 0.5, 0.9, 0.9]]))
            self.evol_gate.bias.fill_(-1.4)

        self.l3_res_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.l3_temp = nn.Parameter(torch.tensor(0.20))

        self.relay_core = IterativeRelayCore(
            num_entities=self.n_ent, k1=self.k1, k2=self.k2, k3=self.k3,
            c1=code_pack["c1"], c2=code_pack["c2"],
            hidden_dim=hidden_dim, relay_dim=relay_dim,
            frontier_topk=frontier_topk, rerank_topk=rerank_topk,
            dropout=min(0.15, dropout),
        )

    def _base_entities(self) -> torch.Tensor:
        u = F.normalize(self.ent_emb.weight, dim=-1)
        shrink = torch.sqrt(self.train_freq / (self.train_freq + 3.0))[:, None]
        if self.training and self.ent_id_drop > 0.0:
            keep = (torch.rand((self.n_ent, 1), device=u.device) >= self.ent_id_drop).to(u.dtype)
            shrink = shrink * keep
        sid_vec = F.normalize(self.codebook_c1(self.c1) + self.codebook_c2(self.c2), dim=-1)
        return _fast_static_anchor(
            self.static_anchor,
            shrink * u + self.sid_in_scale * sid_vec,
            self.lex_ent_idx, self.lex_word_idx, self.lex_edge_type,
            lex_edge_onehot=self.lex_edge_onehot.to(u.dtype) if self.lex_edge_onehot.shape[0] == len(self.lex_edge_type) else None,
        )

    @staticmethod
    @torch.no_grad()
    def _uncertainty(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / math.log(logits.shape[-1])
        top2 = probs.topk(2, dim=-1).values
        return (0.5 * (ent + 1.0 - (top2[:, 0] - top2[:, 1]))).clamp(0.0, 1.0)

    def _compute_dynamic_codes(
        self,
        e_cand: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        stream_obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        dev = e_cand.device
        tau = self.evol_temp.abs().clamp(0.08, 1.0)
        z1 = F.normalize(self.evol_proj1(e_cand), dim=-1)
        z2 = F.normalize(self.evol_proj2(e_cand), dim=-1)
        cos1, cos2 = z1 @ p1.T, z2 @ p2.T

        row = torch.arange(self.n_ent, device=dev)
        drift1 = 1.0 - cos1.gather(1, self.c1[:, None]).squeeze(1)
        drift2 = 1.0 - cos2.gather(1, self.c2[:, None]).squeeze(1)
        unseen_train = torch.exp(-0.30 * self.train_freq)
        obs_log = torch.log1p(stream_obs.float().clamp_min(0.0))

        has_obs = (stream_obs > 0).to(e_cand.dtype)
        lam = 0.65 * torch.sigmoid(self.evol_gate(torch.stack([unseen_train, obs_log, drift1, drift2], dim=-1)).squeeze(-1)) * has_obs

        s1_in, s2_in = cos1 / tau, cos2 / tau
        if self.training:
            s1_in = s1_in + 0.06 * torch.randn_like(s1_in)
            s2_in = s2_in + 0.06 * torch.randn_like(s2_in)

        bal1 = sinkhorn_log_balance(s1_in, n_iters=3)
        bal2 = sinkhorn_log_balance(s2_in, n_iters=3)

        m_alt = self.soft_topm - 1
        sim1_alt = bal1.clone()
        sim1_alt[row, self.c1] = -1e4
        v1_alt, i1_alt = sim1_alt.topk(m_alt, dim=-1)
        w1_alt = F.softmax(v1_alt, dim=-1) * lam[:, None]

        sim2_alt = bal2.clone()
        sim2_alt[row, self.c2] = -1e4
        v2_alt, i2_alt = sim2_alt.topk(m_alt, dim=-1)
        w2_alt = F.softmax(v2_alt, dim=-1) * lam[:, None]

        idx1 = torch.cat([self.c1[:, None], i1_alt], dim=-1)
        w1 = torch.cat([(1.0 - lam)[:, None], w1_alt], dim=-1)
        idx2 = torch.cat([self.c2[:, None], i2_alt], dim=-1)
        w2 = torch.cat([(1.0 - lam)[:, None], w2_alt], dim=-1)

        pi1_t = torch.zeros((self.k1, self.n_ent), dtype=e_cand.dtype, device=dev)
        pi1_t.scatter_add_(0, idx1.T, w1.T)
        pi2_t = torch.zeros((self.k2, self.n_ent), dtype=e_cand.dtype, device=dev)
        pi2_t.scatter_add_(0, idx2.T, w2.T)

        p1 = F.normalize(self.codebook_c1.weight + self.sid_p1_proj((pi1_t @ e_cand) / pi1_t.sum(dim=-1, keepdim=True).clamp_min(1.0)), dim=-1)
        p2 = F.normalize(self.codebook_c2.weight + self.sid_p2_proj((pi2_t @ e_cand) / pi2_t.sum(dim=-1, keepdim=True).clamp_min(1.0)), dim=-1)
        evol_sid = {"idx1": idx1, "w1": w1, "idx2": idx2, "w2": w2}
        e_hat_12 = F.normalize(pi1_t.T @ p1 + pi2_t.T @ p2, dim=-1)

        r3_ent = F.normalize(e_cand - 0.5 * e_hat_12, dim=-1)
        c3_w = F.normalize(self.codebook_c3.weight, dim=-1)
        tau3 = self.l3_temp.abs().clamp(0.05, 1.0)
        sim3 = (F.normalize(self.l3_res_proj(r3_ent), dim=-1) @ c3_w.T) / tau3
        if self.training:
            sim3 = sim3 + 0.06 * torch.randn_like(sim3)
        bal3 = sinkhorn_log_balance(sim3, n_iters=3)
        top3_v, idx3 = bal3.topk(self.soft_topm, dim=-1)
        w3 = F.softmax(top3_v, dim=-1)
        pi3_t = torch.zeros((self.k3, self.n_ent), dtype=e_cand.dtype, device=dev)
        pi3_t.scatter_add_(0, idx3.T, w3.T)
        p3 = F.normalize(c3_w + self.sid_p3_proj((pi3_t @ r3_ent) / pi3_t.sum(dim=-1, keepdim=True).clamp_min(1.0)), dim=-1)
        l3_sid = {"idx3": idx3, "w3": w3}

        e_hat_full = F.normalize(e_hat_12 + 0.5 * (pi3_t.T @ p3), dim=-1)
        l_align = (1.0 - (e_cand * e_hat_full).sum(dim=-1)).mean()
        l_orth = (self.codebook_c1.orth_loss() + self.codebook_c2.orth_loss() + self.codebook_c3.orth_loss()) / 3.0
        reg_loss = 0.05 * l_align + 0.02 * l_orth
        return p1, p2, p3, evol_sid, l3_sid, reg_loss

    def _encode_snapshot(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
        tracker: CausalHistoryTracker,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        tracker.assert_strict_causality(query_time)
        local_snaps = tracker.get_local_snapshots(query_time)
        g_src, g_rel, g_dst, g_age = tracker.get_global_edges(query_time)

        h_static = self._base_entities()
        r_base = self.rel_emb.weight
        r_cur = F.normalize(r_base, dim=-1)

        if len(g_src) > 0:
            g_w = torch.exp(-0.015 * (g_age.float() - 1.0).clamp_min(0.0))
            h_glob_raw = F.normalize(_fast_rgcn_layer(self.global_gnn, h_static, r_base, g_src, g_rel, g_dst, edge_weight=g_w), dim=-1)
        else:
            h_glob_raw = h_static

        h_cur = h_static
        seq_states: List[torch.Tensor] = []
        w_len = len(local_snaps)
        for idx_s, (_, tri) in enumerate(local_snaps):
            t_slot = float(w_len - idx_s + 1)
            t_emb = (0.1 * torch.cos(self.time_weight * t_slot + self.time_bias)).expand(self.n_ent, -1)
            h_in = F.normalize(self.time_proj(torch.cat([h_cur, t_emb], dim=-1)), dim=-1)
            src, rel, dst = tri[:, 0], tri[:, 1], tri[:, 2]
            h_g1 = F.normalize(_fast_rgcn_layer(self.local_gnn1, h_in, r_base, src, rel, dst), dim=-1)
            h_g2 = F.normalize(_fast_rgcn_layer(self.local_gnn2, h_g1, r_base, src, rel, dst), dim=-1)
            h_cur = F.normalize(self.entity_gru(h_g2, h_cur), dim=-1)
            seq_states.append(h_cur)
            if len(rel) > 0:
                r_agg = torch.zeros_like(r_base)
                r_deg = torch.zeros(self.n_rel, dtype=r_base.dtype, device=r_base.device)
                r_agg.index_add_(0, rel, 0.5 * (torch.index_select(h_in, 0, src) + torch.index_select(h_in, 0, dst)))
                r_deg.index_add_(0, rel, torch.ones(len(rel), dtype=r_base.dtype, device=r_base.device))
                r_mean = r_agg / r_deg.clamp_min(1.0)[:, None]
                r_in = r_base + torch.where((r_deg > 0)[:, None], r_mean, torch.zeros_like(r_mean))
                tw = torch.sigmoid(self.rel_time_gate(r_in))
                r_cur = F.normalize(tw * r_in + (1.0 - tw) * r_base, dim=-1)

        seq_stack = torch.stack(seq_states, dim=0) if seq_states else h_static.unsqueeze(0)
        h_last = seq_states[-1] if seq_states else h_static

        r_pool = torch.zeros((self.n_ent, self.hidden_dim), dtype=h_static.dtype, device=h_static.device)
        r_cnt = torch.zeros(self.n_ent, dtype=h_static.dtype, device=h_static.device)
        if len(q_sub) > 0:
            r_pool.index_add_(0, q_sub, torch.index_select(r_base, 0, q_rel))
            r_cnt.index_add_(0, q_sub, torch.ones(len(q_sub), dtype=h_static.dtype, device=h_static.device))
        q_mask_all = self.w_qmask(torch.cat([h_static, r_pool / r_cnt.clamp_min(1.0)[:, None]], dim=-1))
        query_mask = torch.where((r_cnt > 0)[:, None], q_mask_all, torch.zeros_like(q_mask_all))

        att_e = F.softmax(self.w_loc_att(query_mask[None] + seq_stack), dim=-1)
        e_cand = F.normalize(F.normalize((att_e * seq_stack).mean(dim=0), dim=-1) + h_last, dim=-1)
        h_glob = F.normalize(F.softmax(self.w_glob_att(query_mask + h_glob_raw), dim=-1) * h_glob_raw, dim=-1)

        e_tanh = torch.tanh(e_cand)
        alpha = torch.sigmoid(self.loc_glob_alpha)
        s_mix = alpha * torch.index_select(e_tanh, 0, q_sub) + (1.0 - alpha) * torch.index_select(torch.tanh(h_glob), 0, q_sub)
        q0 = self.decoder.encode_query(s_mix, torch.index_select(r_cur, 0, q_rel))

        m1 = torch.zeros((self.k1, self.hidden_dim), dtype=e_cand.dtype, device=e_cand.device)
        m1.index_add_(0, self.c1, e_cand)
        p1 = F.normalize(self.codebook_c1.weight + self.sid_p1_proj(m1 / self.c1_cnt), dim=-1)

        m2 = torch.zeros((self.k2, self.hidden_dim), dtype=e_cand.dtype, device=e_cand.device)
        m2.index_add_(0, self.c2, e_cand)
        p2 = F.normalize(self.codebook_c2.weight + self.sid_p2_proj(m2 / self.c2_cnt), dim=-1)

        p1, p2, p3, evol_sid, l3_sid, reg_loss = self._compute_dynamic_codes(e_cand, p1, p2, tracker.ent_obs_count)
        return q0, e_cand, r_cur, p1, p2, p3, evol_sid, l3_sid, reg_loss

    def _score_initial_chunk(
        self,
        query_time: int,
        q_sub_c: torch.Tensor,
        q_rel_c: torch.Tensor,
        q0_c: torch.Tensor,
        e_cand: torch.Tensor,
        r_cur: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        evol_sid: Dict[str, torch.Tensor],
        code_stats: Dict[str, object],
        tracker: CausalHistoryTracker,
        prior_keep_c: Optional[torch.Tensor] = None,
        e_tanh: Optional[torch.Tensor] = None,
        pi1_t: Optional[torch.Tensor] = None,
        pi2_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        s_str_c = q0_c @ (e_tanh if e_tanh is not None else torch.tanh(e_cand)).T
        rec_feats_c = tracker.get_query_recurrence_features(query_time, q_sub_c, q_rel_c)

        if pi1_t is None:
            pi1_t = torch.zeros((self.k1, self.n_ent), dtype=q0_c.dtype, device=q0_c.device)
            pi1_t.scatter_add_(0, evol_sid["idx1"].T, evol_sid["w1"].T)
        if pi2_t is None:
            pi2_t = torch.zeros((self.k2, self.n_ent), dtype=q0_c.dtype, device=q0_c.device)
            pi2_t.scatter_add_(0, evol_sid["idx2"].T, evol_sid["w2"].T)
        c1_top, c2_top = evol_sid["idx1"][:, 0], evol_sid["idx2"][:, 0]

        prior_term_c, _ = self.prior(q_sub_c, q_rel_c, rec_feats_c, code_stats, c1_top, c2_top, pi1_t, pi2_t)
        if prior_keep_c is not None:
            prior_term_c = prior_term_c * prior_keep_c
        elif self.training and self.prior_drop > 0.0 and len(q_sub_c) > 0:
            p_keep = (torch.rand((len(q_sub_c), 1), device=q_sub_c.device) >= self.prior_drop).to(prior_term_c.dtype)
            prior_term_c = prior_term_c * p_keep

        z_hist_c = s_str_c + prior_term_c
        u0_c = self._uncertainty(z_hist_c)

        temp = self.sid_temp.abs().clamp(0.05, 1.0)
        q_sid_in = torch.cat([q0_c, torch.index_select(r_cur, 0, q_rel_c)], dim=-1)
        lp1 = F.log_softmax((F.normalize(self.sid_q1(q_sid_in), dim=-1) @ p1.T) / temp, dim=-1)
        lp2 = F.log_softmax((F.normalize(self.sid_q2(q_sid_in), dim=-1) @ p2.T) / temp, dim=-1)
        sid_logp0 = lp1 @ pi1_t + lp2 @ pi2_t

        unseen_sro = torch.exp(-rec_feats_c["c_sro_raw"])
        obs_sparse = torch.exp(-0.2 * rec_feats_c["ent_obs_count"])
        gw0, gb0 = self.sid_gate0.weight[0], self.sid_gate0.bias[0]
        gamma0 = 0.35 * torch.sigmoid(gw0[0] * u0_c[:, None] + gw0[1] * unseen_sro + gw0[2] * obs_sparse[None, :] + gb0)
        z0_c = z_hist_c + gamma0 * sid_logp0
        return z0_c, u0_c, rec_feats_c, s_str_c

    def forward_and_backward_timestamp(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
        q_obj: torch.Tensor,
        tracker: CausalHistoryTracker,
        chunk_size: int = 256,
    ) -> float:
        total_b = len(q_sub)
        if total_b == 0:
            return 0.0

        q0, e_cand, r_cur, p1, p2, p3, evol_sid, l3_sid, reg_loss = self._encode_snapshot(query_time, q_sub, q_rel, tracker)
        loop_edges = tracker.get_loop_window_edges(query_time)
        coarse_edges = tracker.get_global_edges(query_time)
        if self.training and self.edge_drop > 0.0 and len(loop_edges[0]) > 0:
            e_keep = torch.rand(len(loop_edges[0]), device=q_sub.device) >= self.edge_drop
            loop_edges = (loop_edges[0][e_keep], loop_edges[1][e_keep], loop_edges[2][e_keep], loop_edges[3][e_keep])

        code_stats = self.prior.build_timestamp_code_stats(
            coarse_edges, evol_sid["idx1"][:, 0], evol_sid["idx2"][:, 0], q_sub, self.n_ent, q_rel_all=q_rel
        )
        e_tanh = torch.tanh(e_cand)
        cache_orig = self.relay_core.prepare_timestamp_cache(
            e_cand, r_cur, p1, p2, p3, loop_edges, coarse_edges, evol_sid, l3_sid, tracker.ent_obs_count
        )

        if total_b <= chunk_size:
            z0, u0, rec_feats, s_str = self._score_initial_chunk(
                query_time, q_sub, q_rel, q0, e_cand, r_cur, p1, p2, evol_sid, code_stats, tracker,
                e_tanh=e_tanh, pi1_t=cache_orig["pi1_t"], pi2_t=cache_orig["pi2_t"],
            )
            step_zs, _, _, _ = self.relay_core.run_chunk(
                sub_c=q_sub, rel_c=q_rel, q0_c=q0, z0_c=z0, u0_c=u0,
                c_sro_c=rec_feats["c_sro_raw"], c_sro_fast_c=rec_feats["c_sro_fast"],
                c_so_c=rec_feats["c_so_fast"], pair_compat_c=rec_feats["pair_rel_compat"],
                ent_obs=rec_feats["ent_obs_count"], cache=cache_orig,
                num_loops=self.default_num_loops, halt_mode="fixed",
            )
            loss = self.compute_loss(
                step_zs, q_obj, s_str=s_str,
                q_sub_c=q_sub, q_rel_c=q_rel, q_sub_all=q_sub, q_rel_all=q_rel, q_obj_all=q_obj,
            ) + reg_loss
            loss.backward()
            return float(loss.item())

        prior_keep_all: Optional[torch.Tensor] = None
        if self.training and self.prior_drop > 0.0:
            prior_keep_all = (torch.rand((total_b, 1), device=q_sub.device) >= self.prior_drop).to(q0.dtype)

        boundary_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        def _det(t: torch.Tensor) -> torch.Tensor:
            d = t.detach().requires_grad_(True)
            if t.requires_grad:
                boundary_pairs.append((t, d))
            return d

        q0_d = _det(q0)
        e_tanh_d = _det(e_tanh)
        r_cur_d = _det(r_cur)
        p1_d = _det(p1)
        p2_d = _det(p2)

        code_orig = cache_orig["code_g"]
        if code_orig["has_code_graph"]:
            code_d = {
                "has_code_graph": True,
                "log_a11": code_orig["log_a11"], "log_a22": code_orig["log_a22"],
                "a12": code_orig["a12"], "a21": code_orig["a21"],
                "r11": _det(code_orig["r11"]), "r22": _det(code_orig["r22"]),
            }
        else:
            code_d = code_orig

        pi1_t_d, pi2_t_d, pi3_t_d = _det(cache_orig["pi1_t"]), _det(cache_orig["pi2_t"]), _det(cache_orig["pi3_t"])
        w1_sp_d, w2_sp_d, w3_sp_d = _det(cache_orig["w1_sp"]), _det(cache_orig["w2_sp"]), _det(cache_orig["w3_sp"])
        cache_d: Dict[str, object] = {
            "e_cand_l": _det(cache_orig["e_cand_l"]), "r_cur_l": _det(cache_orig["r_cur_l"]),
            "p1_l": _det(cache_orig["p1_l"]), "p2_l": _det(cache_orig["p2_l"]), "p3_l": _det(cache_orig["p3_l"]),
            "sid_vec_l": _det(cache_orig["sid_vec_l"]),
            "idx1": cache_orig["idx1"], "w1_sp": w1_sp_d,
            "idx2": cache_orig["idx2"], "w2_sp": w2_sp_d,
            "pi1_t": pi1_t_d, "pi2_t": pi2_t_d,
            "c1_sqrt": _det(cache_orig["c1_sqrt"]), "c2_sqrt": _det(cache_orig["c2_sqrt"]),
            "soft_m": cache_orig["soft_m"],
            "idx3": cache_orig["idx3"], "w3_sp": w3_sp_d,
            "l3_gate_obs": cache_orig["l3_gate_obs"],
            "pi3_t": pi3_t_d, "c3_sqrt": _det(cache_orig["c3_sqrt"]), "m3": cache_orig["m3"],
            "code_g": code_d, "e_src": cache_orig["e_src"], "e_dst": cache_orig["e_dst"],
            "has_edges": cache_orig["has_edges"],
            "edge_feat": _det(cache_orig["edge_feat"]) if cache_orig["has_edges"] else cache_orig["edge_feat"],
            "edge_k": _det(cache_orig["edge_k"]) if cache_orig["has_edges"] else cache_orig["edge_k"],
            "dst_deg": cache_orig["dst_deg"],
        }
        evol_sid_d = {"idx1": evol_sid["idx1"], "w1": w1_sp_d, "idx2": evol_sid["idx2"], "w2": w2_sp_d}

        total_loss_t = reg_loss.detach().clone()
        for start in range(0, total_b, chunk_size):
            end = min(total_b, start + chunk_size)
            frac = float(end - start) / float(total_b)
            z0_c, u0_c, rec_feats_c, s_str_c = self._score_initial_chunk(
                query_time=query_time, q_sub_c=q_sub[start:end], q_rel_c=q_rel[start:end],
                q0_c=q0_d[start:end], e_cand=e_tanh_d, r_cur=r_cur_d, p1=p1_d, p2=p2_d,
                evol_sid=evol_sid_d, code_stats=code_stats, tracker=tracker,
                prior_keep_c=prior_keep_all[start:end] if prior_keep_all is not None else None,
                e_tanh=e_tanh_d, pi1_t=pi1_t_d, pi2_t=pi2_t_d,
            )
            step_zs, _, _, _ = self.relay_core.run_chunk(
                sub_c=q_sub[start:end], rel_c=q_rel[start:end], q0_c=q0_d[start:end],
                z0_c=z0_c, u0_c=u0_c,
                c_sro_c=rec_feats_c["c_sro_raw"], c_sro_fast_c=rec_feats_c["c_sro_fast"],
                c_so_c=rec_feats_c["c_so_fast"], pair_compat_c=rec_feats_c["pair_rel_compat"],
                ent_obs=rec_feats_c["ent_obs_count"], cache=cache_d,
                num_loops=self.default_num_loops, halt_mode="fixed",
            )
            chunk_loss = frac * self.compute_loss(
                step_zs, q_obj[start:end], s_str=s_str_c,
                q_sub_c=q_sub[start:end], q_rel_c=q_rel[start:end],
                q_sub_all=q_sub, q_rel_all=q_rel, q_obj_all=q_obj,
            )
            chunk_loss.backward()
            total_loss_t = total_loss_t + chunk_loss.detach()

        surrogate: Optional[torch.Tensor] = reg_loss if reg_loss.requires_grad else None
        for orig, det in boundary_pairs:
            if det.grad is not None:
                term = (orig * det.grad).sum()
                surrogate = term if surrogate is None else (surrogate + term)
        if surrogate is not None:
            surrogate.backward()
        return float(total_loss_t.item())

    @torch.no_grad()
    def forward_timestamp(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
        tracker: CausalHistoryTracker,
        num_loops: Optional[int] = None,
        halt_mode: str = "early_halt",
        halt_uncertainty_thresh: float = 0.22,
        halt_kl_thresh: float = 0.008,
        chunk_size: int = 256,
    ) -> Dict[str, object]:
        total_b = len(q_sub)
        n_loops = self.default_num_loops if num_loops is None else int(num_loops)

        q0, e_cand, r_cur, p1, p2, p3, evol_sid, l3_sid, _ = self._encode_snapshot(query_time, q_sub, q_rel, tracker)
        coarse_edges = tracker.get_global_edges(query_time)
        code_stats = self.prior.build_timestamp_code_stats(
            coarse_edges, evol_sid["idx1"][:, 0], evol_sid["idx2"][:, 0], q_sub, self.n_ent, q_rel_all=q_rel
        )
        loop_edges = tracker.get_loop_window_edges(query_time) if n_loops > 0 else None
        cache = (
            self.relay_core.prepare_timestamp_cache(
                e_cand, r_cur, p1, p2, p3, loop_edges, coarse_edges, evol_sid, l3_sid, tracker.ent_obs_count
            )
            if n_loops > 0
            else None
        )
        e_tanh = torch.tanh(e_cand)
        pi1_t_eval = cache["pi1_t"] if cache is not None else None
        pi2_t_eval = cache["pi2_t"] if cache is not None else None

        final_chunks, depth_chunks = [], []
        for start in range(0, total_b, chunk_size):
            end = min(total_b, start + chunk_size)
            q_sub_c, q_rel_c, q0_c = q_sub[start:end], q_rel[start:end], q0[start:end]
            z0_c, u0_c, rec_feats_c, _ = self._score_initial_chunk(
                query_time, q_sub_c, q_rel_c, q0_c, e_cand, r_cur, p1, p2, evol_sid, code_stats, tracker,
                e_tanh=e_tanh, pi1_t=pi1_t_eval, pi2_t=pi2_t_eval,
            )
            if n_loops == 0 or cache is None:
                final_chunks.append(z0_c)
                depth_chunks.append(torch.zeros(len(q_sub_c), dtype=torch.long, device=q_sub.device))
            else:
                _, out_l, out_d, _ = self.relay_core.run_chunk(
                    sub_c=q_sub_c, rel_c=q_rel_c, q0_c=q0_c, z0_c=z0_c, u0_c=u0_c,
                    c_sro_c=rec_feats_c["c_sro_raw"], c_sro_fast_c=rec_feats_c["c_sro_fast"],
                    c_so_c=rec_feats_c["c_so_fast"], pair_compat_c=rec_feats_c["pair_rel_compat"],
                    ent_obs=rec_feats_c["ent_obs_count"], cache=cache, num_loops=n_loops, halt_mode=halt_mode,
                    halt_uncertainty_thresh=halt_uncertainty_thresh, halt_kl_thresh=halt_kl_thresh,
                )
                final_chunks.append(out_l)
                depth_chunks.append(out_d)

        return {
            "final_logits": torch.cat(final_chunks, dim=0),
            "query_depths": torch.cat(depth_chunks, dim=0),
        }

    def compute_loss(
        self,
        step_logits: List[torch.Tensor],
        targets: torch.Tensor,
        s_str: Optional[torch.Tensor] = None,
        q_sub_c: Optional[torch.Tensor] = None,
        q_rel_c: Optional[torch.Tensor] = None,
        q_sub_all: Optional[torch.Tensor] = None,
        q_rel_all: Optional[torch.Tensor] = None,
        q_obj_all: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = len(step_logits)
        if m == 1:
            anytime_ce = F.cross_entropy(step_logits[0], targets)
            mono_loss = step_logits[0].new_tensor(0.0)
        else:
            raw_w = [0.8 + 0.15 * k + 0.07 * k * k for k in range(m)]
            w_sum = sum(raw_w)
            per_step_ce = [F.cross_entropy(lk, targets, reduction="none") for lk in step_logits]
            anytime_ce = sum((w / w_sum) * ce.mean() for w, ce in zip(raw_w, per_step_ce))
            mono_terms = [F.relu(per_step_ce[k] - per_step_ce[k - 1].detach() + 0.02).mean() for k in range(1, m)]
            mono_loss = 0.08 * (sum(mono_terms) / max(len(mono_terms), 1))

        hard_loss = step_logits[-1].new_tensor(0.0)
        if len(targets) > 0:
            z_last = step_logits[-1]
            b_idx = torch.arange(len(targets), device=z_last.device)
            pos_sc = z_last.gather(1, targets[:, None]).squeeze(1)
            with torch.no_grad():
                masked = z_last.detach().clone()
                masked[b_idx, targets] = -1e9
                if (
                    q_sub_c is not None and q_rel_c is not None
                    and q_sub_all is not None and q_rel_all is not None and q_obj_all is not None
                ):
                    same_sr = (q_sub_c[:, None] == q_sub_all[None, :]) & (q_rel_c[:, None] == q_rel_all[None, :])
                    row_m, col_m = same_sr.nonzero(as_tuple=True)
                    if len(row_m) > 0:
                        masked[row_m, q_obj_all[col_m]] = -1e9
                hard_neg_idx = masked.topk(min(16, z_last.shape[1]), dim=-1).indices
            neg_sc = z_last.gather(1, hard_neg_idx)
            hard_loss = 0.08 * F.softplus(neg_sc - pos_sc[:, None] + 0.5).mean()

        if s_str is not None:
            str_ce = F.cross_entropy(s_str, targets, label_smoothing=0.02)
            base = (1.0 - self.aux_lambda) * anytime_ce + self.aux_lambda * str_ce
        else:
            base = anytime_ce
        return base + mono_loss + hard_loss
