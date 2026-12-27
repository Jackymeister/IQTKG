from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .history import CausalHistoryTracker
from .layers import (
    ConvTransEDecoder,
    EntityNameEncoder,
    RecurrenceBias,
    RelationalGraphLayer,
    SemanticCodebook,
    StepEncoder,
)


def _sparse_slot_lookup(h_vals: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    out = h_vals.new_zeros((slots.numel(), h_vals.shape[1]))
    nz = slots.nonzero(as_tuple=True)[0]
    if nz.numel() > 0:
        out = out.index_copy(0, nz, torch.index_select(h_vals, 0, slots[nz].long()))
    return out


def predictive_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    log_p = F.log_softmax(logits.float(), dim=-1)
    norm_ent = -(probs * log_p).sum(dim=-1) / math.log(max(logits.shape[-1], 2))
    top2 = probs.topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return (0.5 * (norm_ent + 1.0 - margin)).clamp(0.0, 1.0)


class IterativeRelayCore(nn.Module):
    def __init__(
        self,
        num_entities: int,
        k1: int,
        k2: int,
        c1: torch.Tensor,
        c2: torch.Tensor,
        hidden_dim: int = 200,
        relay_dim: int = 64,
        frontier_topk: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_ent = int(num_entities)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.relay_dim = int(relay_dim)
        self.frontier_topk = int(frontier_topk)

        self.register_buffer("c1", c1.clone())
        self.register_buffer("c2", c2.clone())
        self.register_buffer("c1_sqrt_cnt", torch.bincount(c1, minlength=self.k1).clamp_min(1).float().sqrt())
        self.register_buffer("c2_sqrt_cnt", torch.bincount(c2, minlength=self.k2).clamp_min(1).float().sqrt())

        self.q_proj = nn.Linear(hidden_dim, relay_dim)
        self.q_norm = nn.LayerNorm(relay_dim)
        self.cand_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.rel_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.psi_role_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.psi_comm_proj = nn.Linear(hidden_dim, relay_dim, bias=False)
        self.step_enc = StepEncoder(relay_dim)

        time_freqs = torch.exp(torch.linspace(0.0, -4.0, relay_dim // 2))
        self.register_buffer("time_freqs", time_freqs)
        self.edge_op = nn.Sequential(
            nn.Linear(2 * relay_dim, relay_dim),
            nn.GELU(),
            nn.Linear(relay_dim, relay_dim),
        )
        self.edge_att_q = nn.Linear(2 * relay_dim, relay_dim, bias=False)
        self.edge_att_k = nn.Linear(relay_dim, relay_dim, bias=False)

        self.code_gru = nn.GRUCell(relay_dim, relay_dim)
        self.step_q_proj = nn.Linear(3 * relay_dim, relay_dim)
        self.raw_tau_p = nn.Parameter(torch.tensor(0.0))
        self.raw_rho = nn.Parameter(torch.tensor(0.0))

        self.node_gru = nn.GRUCell(2 * relay_dim, relay_dim)
        self.node_norm = nn.LayerNorm(relay_dim)
        self.raw_eta0 = nn.Parameter(torch.tensor(1.0))
        self.drop = nn.Dropout(dropout)

        self.sim_weight = nn.Parameter(torch.empty(relay_dim))
        nn.init.normal_(self.sim_weight, std=1.0 / math.sqrt(relay_dim))
        self.g_readout = nn.Linear(relay_dim, 1, bias=False)
        self.h_readout = nn.Linear(relay_dim, 1, bias=False)
        self.zeta_gate = nn.Linear(relay_dim + 2, 1)
        self.gamma_gate = nn.Linear(3, 1)

    def _encode_recency(self, ages: torch.Tensor) -> torch.Tensor:
        a = torch.log1p(ages.float().clamp_min(0.0))[..., None] * self.time_freqs
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)

    def prepare_timestamp_cache(
        self,
        h_t: torch.Tensor,
        r_cur: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        recent_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Dict[str, object]:
        h_proj = F.normalize(self.cand_proj(h_t), dim=-1)
        r_proj = F.normalize(self.rel_proj(r_cur), dim=-1)
        psi1 = F.normalize(self.psi_role_proj(p1), dim=-1)
        psi2 = F.normalize(self.psi_comm_proj(p2), dim=-1)

        e_src, e_rel, e_dst, e_age = recent_edges
        has_edges = len(e_src) > 0
        if has_edges:
            phi_e = self.edge_op(
                torch.cat(
                    [torch.index_select(r_proj, 0, e_rel), self._encode_recency(e_age).to(h_proj.dtype)],
                    dim=-1,
                )
            )
            edge_k = self.edge_att_k(phi_e)
            dst_sqrt_deg = torch.bincount(e_dst, minlength=self.n_ent).float().clamp_min(1.0).sqrt()
        else:
            phi_e = edge_k = h_proj.new_zeros((0, self.relay_dim))
            dst_sqrt_deg = h_proj.new_ones(self.n_ent)

        return {
            "h_proj": h_proj,
            "r_proj": r_proj,
            "psi1": psi1,
            "psi2": psi2,
            "e_src": e_src,
            "e_dst": e_dst,
            "has_edges": has_edges,
            "phi_e": phi_e,
            "edge_k": edge_k,
            "dst_sqrt_deg": dst_sqrt_deg,
        }

    def run_chunk(
        self,
        sub_c: torch.Tensor,
        rel_c: torch.Tensor,
        q_str_c: torch.Tensor,
        z0_c: torch.Tensor,
        u_tilde_c: torch.Tensor,
        c_sro_c: torch.Tensor,
        ent_obs: torch.Tensor,
        cache: Dict[str, object],
        num_loops: int = 3,
        adaptive_stop: bool = False,
        tau_u: Optional[float] = None,
        tau_kl: Optional[float] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        dev = sub_c.device
        bc_full = len(sub_c)
        n_ent = self.n_ent
        d_l = self.relay_dim
        scale_att = 1.0 / math.sqrt(d_l)

        h_proj: torch.Tensor = cache["h_proj"]
        r_proj: torch.Tensor = cache["r_proj"]
        psi1: torch.Tensor = cache["psi1"]
        psi2: torch.Tensor = cache["psi2"]
        e_src: torch.Tensor = cache["e_src"]
        e_dst: torch.Tensor = cache["e_dst"]
        has_edges: bool = bool(cache["has_edges"])
        phi_e: torch.Tensor = cache["phi_e"]
        edge_k: torch.Tensor = cache["edge_k"]
        dst_sqrt_deg: torch.Tensor = cache["dst_sqrt_deg"]

        q0_full = self.q_norm(self.q_proj(q_str_c))
        r_q_full = torch.index_select(r_proj, 0, rel_c)
        dtype = q0_full.dtype

        do_stop = (not self.training) and adaptive_stop
        step_logits: List[torch.Tensor] = [z0_c] if not do_stop else []
        out_logits = z0_c.clone()
        out_depths = torch.zeros(bc_full, dtype=torch.long, device=dev)

        if do_stop:
            if tau_u is None or tau_kl is None:
                raise ValueError("Stopping thresholds must be provided when adaptive_stop=True.")
            keep0 = u_tilde_c > tau_u
            orig_idx = keep0.nonzero(as_tuple=True)[0]
            if len(orig_idx) == 0:
                return [out_logits], out_logits, out_depths
            sub_a = sub_c[orig_idx]
            q_state = q0_full[orig_idx]
            r_q = r_q_full[orig_idx]
            z0_a = z0_c[orig_idx]
            u_tilde_a = u_tilde_c[orig_idx]
            c_sro_a = c_sro_c[orig_idx]
        else:
            orig_idx = torch.arange(bc_full, device=dev)
            sub_a, q_state, r_q = sub_c, q0_full, r_q_full
            z0_a, u_tilde_a, c_sro_a = z0_c, u_tilde_c, c_sro_c

        ba = len(sub_a)
        b_idx = torch.arange(ba, device=dev)
        zero_row = torch.zeros((1, d_l), dtype=dtype, device=dev)

        active_flat = b_idx * n_ent + sub_a
        h_vals = torch.cat([zero_row, q_state], dim=0)
        slot_map = torch.zeros(ba * n_ent, dtype=torch.int32, device=dev)
        slot_map[active_flat] = torch.arange(1, ba + 1, dtype=torch.int32, device=dev)
        active_mask = torch.zeros((ba, n_ent), dtype=torch.bool, device=dev)
        active_mask[b_idx, sub_a] = True

        h_anchor_vals: Optional[torch.Tensor] = None
        anchor_flat: Optional[torch.Tensor] = None
        anchor_slot_map: Optional[torch.Tensor] = None
        prev_delta_vals: Optional[torch.Tensor] = None
        prev_log_p: Optional[torch.Tensor] = None

        m1_state = torch.zeros((ba, self.k1, d_l), dtype=dtype, device=dev)
        m2_state = torch.zeros((ba, self.k2, d_l), dtype=dtype, device=dev)

        tau_p = F.softplus(self.raw_tau_p).clamp_min(1e-2)
        rho = F.softplus(self.raw_rho)
        eta0 = torch.sigmoid(self.raw_eta0)
        obs_sparse = torch.exp(-ent_obs)

        for k in range(1, num_loops + 1):
            ba = len(orig_idx)
            if ba == 0:
                break
            b_idx = torch.arange(ba, device=dev)
            step_e = self.step_enc(k, dev, dtype)[None, :].expand(ba, -1)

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

            touched_mask = active_mask.clone()
            flat_dst: Optional[torch.Tensor] = None
            edge_msg: Optional[torch.Tensor] = None
            if has_edges:
                b_e, e_e = frontier_bool[:, e_src].nonzero(as_tuple=True)
                if len(b_e) > 0:
                    es, ed = e_src[e_e], e_dst[e_e]
                    h_i = torch.index_select(h_vals, 0, slot_map[b_e * n_ent + es].long())
                    q_att = self.edge_att_q(torch.cat([q_state, r_q], dim=-1))
                    q_att_e = torch.index_select(q_att, 0, b_e)
                    k_e = torch.index_select(edge_k, 0, e_e)
                    phi_sel = torch.index_select(phi_e, 0, e_e)
                    alpha_e = torch.sigmoid(((h_i + q_att_e) * k_e).sum(dim=-1) * scale_att)
                    edge_msg = alpha_e[:, None] * (h_i * phi_sel)
                    flat_dst = b_e * n_ent + ed
                    touched_mask[b_e, ed] = True

            act_b = active_flat // n_ent
            act_u = active_flat % n_ent
            act_h = h_vals[1:]

            agg1 = torch.zeros((ba * self.k1, d_l), dtype=dtype, device=dev)
            agg2 = torch.zeros((ba * self.k2, d_l), dtype=dtype, device=dev)
            agg1.index_add_(0, act_b * self.k1 + self.c1[act_u], act_h)
            agg2.index_add_(0, act_b * self.k2 + self.c2[act_u], act_h)
            h_bar1 = agg1.view(ba, self.k1, d_l) / self.c1_sqrt_cnt[None, :, None]
            h_bar2 = agg2.view(ba, self.k2, d_l) / self.c2_sqrt_cnt[None, :, None]

            m1_state = self.code_gru(h_bar1.reshape(-1, d_l), m1_state.reshape(-1, d_l)).view(ba, self.k1, d_l)
            m2_state = self.code_gru(h_bar2.reshape(-1, d_l), m2_state.reshape(-1, d_l)).view(ba, self.k2, d_l)

            q_tilde = F.normalize(self.step_q_proj(torch.cat([q_state, r_q, step_e], dim=-1)), dim=-1)
            logits_c1 = (q_tilde @ psi1.T) / tau_p + rho * (m1_state * q_tilde[:, None, :]).sum(dim=-1)
            logits_c2 = (q_tilde @ psi2.T) / tau_p + rho * (m2_state * q_tilde[:, None, :]).sum(dim=-1)
            w1 = F.softmax(logits_c1, dim=-1)
            w2 = F.softmax(logits_c2, dim=-1)
            log_w1 = F.log_softmax(logits_c1, dim=-1)
            log_w2 = F.log_softmax(logits_c2, dim=-1)

            wm1 = w1[:, :, None] * m1_state
            wm2 = w2[:, :, None] * m2_state
            g_q = (
                torch.einsum("bk,bkd->bd", w1, psi1[None] + m1_state)
                + torch.einsum("bk,bkd->bd", w2, psi2[None] + m2_state)
            )
            q_state = self.q_norm(q_state + rho * g_q)

            new_flat_idx = touched_mask.view(-1).nonzero(as_tuple=True)[0]
            m_new = len(new_flat_idx)
            if m_new > 0:
                new_slot_map = torch.zeros(ba * n_ent, dtype=torch.int32, device=dev)
                new_slot_map[new_flat_idx] = torch.arange(1, m_new + 1, dtype=torch.int32, device=dev)
                b_t = new_flat_idx // n_ent
                u_t = new_flat_idx % n_ent

                if edge_msg is not None and flat_dst is not None:
                    dst_pos = (new_slot_map[flat_dst] - 1).long()
                    a_sum = torch.zeros((m_new, d_l), dtype=dtype, device=dev)
                    a_sum.index_add_(0, dst_pos, edge_msg)
                    a_v = a_sum / dst_sqrt_deg[u_t, None]
                else:
                    a_v = torch.zeros((m_new, d_l), dtype=dtype, device=dev)

                g_v = wm1[b_t, self.c1[u_t]] + wm2[b_t, self.c2[u_t]]
                msg_v = self.drop(a_v + g_v)

                h_old = _sparse_slot_lookup(h_vals, slot_map[new_flat_idx])
                h_anc = (
                    h_old
                    if (h_anchor_vals is None or anchor_slot_map is None)
                    else _sparse_slot_lookup(h_anchor_vals, anchor_slot_map[new_flat_idx])
                )
                h_hat = self.node_norm(self.node_gru(torch.cat([msg_v, h_anc], dim=-1), h_old))
                if k == 1:
                    h_new = h_hat
                else:
                    eta_k = eta0 / math.sqrt(float(k - 1))
                    h_new = (1.0 - eta_k) * h_old + eta_k * h_hat

                with torch.no_grad():
                    prev_delta_vals = torch.linalg.vector_norm((h_new - h_old).float(), dim=-1)
                h_vals = torch.cat([zero_row, h_new], dim=0)
                slot_map = new_slot_map
                active_flat = new_flat_idx
                active_mask = touched_mask
            else:
                prev_delta_vals = None

            if k == 1:
                h_anchor_vals = h_vals.detach() if not self.training else h_vals
                anchor_flat = active_flat
                anchor_slot_map = slot_map

            s_sim = (q_state * self.sim_weight) @ h_proj.T
            s_g = (
                self.g_readout(wm1).squeeze(-1)[:, self.c1]
                + self.g_readout(wm2).squeeze(-1)[:, self.c2]
            )
            s_h = torch.zeros((ba, n_ent), dtype=s_sim.dtype, device=dev)
            if len(active_flat) > 0:
                s_h = s_h.view(-1).scatter(
                    0, active_flat, self.h_readout(h_vals[1:]).squeeze(-1).to(s_sim.dtype)
                ).view(ba, n_ent)
            delta_k = s_sim + s_g + s_h

            z_sem_k = log_w1[:, self.c1] + log_w2[:, self.c2]
            zeta_in = torch.cat(
                [q_state, u_tilde_a[:, None], torch.full((ba, 1), math.log1p(float(k)), dtype=dtype, device=dev)],
                dim=-1,
            )
            zeta_k = torch.sigmoid(self.zeta_gate(zeta_in))

            gw, gb = self.gamma_gate.weight[0], self.gamma_gate.bias[0]
            gamma_k = torch.sigmoid(
                gw[0] * u_tilde_a[:, None] + gw[1] * torch.exp(-c_sro_a) + gw[2] * obs_sparse[None, :] + gb
            )
            z_k = z0_a + zeta_k * delta_k + gamma_k * z_sem_k

            if not do_stop:
                step_logits.append(z_k)
                out_logits = z_k
                out_depths.fill_(k)
            else:
                out_logits[orig_idx] = z_k
                out_depths[orig_idx] = k
                if k < num_loops:
                    log_p_k = F.log_softmax(z_k.float(), dim=-1)
                    p_k = log_p_k.exp()
                    u_k = predictive_uncertainty(z_k)
                    stop_local = u_k <= tau_u
                    if k >= 2 and prev_log_p is not None:
                        kl_k = (p_k * (log_p_k - prev_log_p)).sum(dim=-1).clamp_min(0.0)
                        stop_local = stop_local | (kl_k <= tau_kl)

                    keep_local = ~stop_local
                    n_keep = int(keep_local.sum().item())
                    if n_keep == 0:
                        break
                    if n_keep < ba:
                        orig_idx = orig_idx[keep_local]
                        old_to_new = torch.full((ba,), -1, dtype=torch.long, device=dev)
                        old_to_new[keep_local] = torch.arange(n_keep, device=dev)

                        sub_a = sub_a[keep_local]
                        q_state = q_state[keep_local]
                        r_q = r_q[keep_local]
                        z0_a = z0_a[keep_local]
                        u_tilde_a = u_tilde_a[keep_local]
                        c_sro_a = c_sro_a[keep_local]
                        active_mask = active_mask[keep_local]
                        m1_state = m1_state[keep_local]
                        m2_state = m2_state[keep_local]
                        prev_log_p = log_p_k[keep_local]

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
                                anchor_slot_map[anchor_flat] = torch.arange(
                                    1, len(anchor_flat) + 1, dtype=torch.int32, device=dev
                                )
                    else:
                        prev_log_p = log_p_k

        return step_logits, out_logits, out_depths


class IQTKGModel(nn.Module):
    def __init__(
        self,
        num_entities: int,
        num_directed_relations: int,
        code_pack: Dict[str, object],
        hidden_dim: int = 200,
        relay_dim: int = 64,
        frontier_topk: int = 32,
        num_loops: int = 3,
        aux_lambda: float = 0.3,
        dropout: float = 0.2,
        tau_u: float = 0.2,
        tau_kl: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_ent = int(num_entities)
        self.n_rel = int(num_directed_relations)
        self.hidden_dim = int(hidden_dim)
        self.k1 = int(code_pack["k1"])
        self.k2 = int(code_pack["k2"])
        self.num_loops = int(num_loops)
        self.aux_lambda = float(aux_lambda)
        self.tau_u = float(tau_u)
        self.tau_kl = float(tau_kl)

        self.register_buffer("c1", code_pack["c1"].clone())
        self.register_buffer("c2", code_pack["c2"].clone())
        self.register_buffer(
            "c1_cnt", torch.bincount(code_pack["c1"], minlength=self.k1).clamp_min(1).float()[:, None], persistent=False
        )
        self.register_buffer(
            "c2_cnt", torch.bincount(code_pack["c2"], minlength=self.k2).clamp_min(1).float()[:, None], persistent=False
        )
        self.register_buffer("train_freq", code_pack["train_freq"].clone().float())
        self.register_buffer("lex_ent_idx", code_pack["lex_ent_idx"].clone())
        self.register_buffer("lex_word_idx", code_pack["lex_word_idx"].clone())

        self.ent_emb = nn.Embedding(self.n_ent, hidden_dim)
        self.rel_emb = nn.Embedding(self.n_rel, hidden_dim)
        self.role_codebook = SemanticCodebook(self.k1, hidden_dim)
        self.comm_codebook = SemanticCodebook(self.k2, hidden_dim)
        nn.init.normal_(self.ent_emb.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.xavier_normal_(self.rel_emb.weight)
        self.name_encoder = EntityNameEncoder(int(code_pack["num_words"]), hidden_dim, dropout=dropout)

        self.gnn1 = RelationalGraphLayer(hidden_dim, dropout=dropout)
        self.gnn2 = RelationalGraphLayer(hidden_dim, dropout=dropout)
        self.entity_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.rel_gate = nn.Linear(hidden_dim, hidden_dim)

        self.decoder = ConvTransEDecoder(hidden_dim, dropout=dropout)
        self.recurrence_bias = RecurrenceBias(self.n_rel)
        self.role_member_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.comm_member_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.init_q_role = nn.Linear(2 * hidden_dim, hidden_dim)
        self.init_q_comm = nn.Linear(2 * hidden_dim, hidden_dim)
        self.raw_init_temp = nn.Parameter(torch.tensor(0.0))
        self.gamma0_gate = nn.Linear(3, 1)

        self.relay_core = IterativeRelayCore(
            num_entities=self.n_ent,
            k1=self.k1,
            k2=self.k2,
            c1=code_pack["c1"],
            c2=code_pack["c2"],
            hidden_dim=hidden_dim,
            relay_dim=relay_dim,
            frontier_topk=frontier_topk,
            dropout=dropout,
        )

    def _init_entities(self) -> torch.Tensor:
        e_id = F.normalize(self.ent_emb.weight, dim=-1)
        freq_scale = torch.sqrt(self.train_freq / (self.train_freq + 1.0))[:, None]
        e_name = self.name_encoder(self.n_ent, self.lex_ent_idx, self.lex_word_idx, e_id.dtype, e_id.device)
        e_codes = self.role_codebook(self.c1) + self.comm_codebook(self.c2)
        return F.normalize(freq_scale * e_id + e_name + e_codes, dim=-1)

    def _encode_snapshot(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
        tracker: CausalHistoryTracker,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tracker.assert_strict_causality(query_time)
        local_snaps = tracker.get_local_snapshots(query_time)

        h_cur = self._init_entities()
        r_base = self.rel_emb.weight
        r_cur = F.normalize(r_base, dim=-1)

        for _, tri in local_snaps:
            src, rel, dst = tri[:, 0], tri[:, 1], tri[:, 2]
            h1 = F.normalize(self.gnn1(h_cur, r_cur, src, rel, dst), dim=-1)
            h2 = F.normalize(self.gnn2(h1, r_cur, src, rel, dst), dim=-1)
            h_cur = F.normalize(self.entity_gru(h2, h_cur), dim=-1)
            if len(rel) > 0:
                r_agg = torch.zeros_like(r_base)
                r_deg = torch.zeros(self.n_rel, dtype=r_base.dtype, device=r_base.device)
                r_agg.index_add_(0, rel, 0.5 * (torch.index_select(h_cur, 0, src) + torch.index_select(h_cur, 0, dst)))
                r_deg.index_add_(0, rel, torch.ones(len(rel), dtype=r_base.dtype, device=r_base.device))
                r_mean = r_agg / r_deg.clamp_min(1.0)[:, None]
                r_in = r_base + torch.where((r_deg > 0)[:, None], r_mean, torch.zeros_like(r_mean))
                g_r = torch.sigmoid(self.rel_gate(r_in))
                r_cur = F.normalize(g_r * r_in + (1.0 - g_r) * r_base, dim=-1)

        h_t = h_cur
        q_str = self.decoder.encode_query(torch.index_select(h_t, 0, q_sub), torch.index_select(r_cur, 0, q_rel))

        m1_sum = torch.zeros((self.k1, self.hidden_dim), dtype=h_t.dtype, device=h_t.device)
        m1_sum.index_add_(0, self.c1, h_t)
        p1 = F.normalize(self.role_codebook.weight + self.role_member_proj(m1_sum / self.c1_cnt), dim=-1)

        m2_sum = torch.zeros((self.k2, self.hidden_dim), dtype=h_t.dtype, device=h_t.device)
        m2_sum.index_add_(0, self.c2, h_t)
        p2 = F.normalize(self.comm_codebook.weight + self.comm_member_proj(m2_sum / self.c2_cnt), dim=-1)

        return q_str, h_t, r_cur, p1, p2

    def _score_initial_chunk(
        self,
        query_time: int,
        q_sub_c: torch.Tensor,
        q_rel_c: torch.Tensor,
        q_str_c: torch.Tensor,
        h_t: torch.Tensor,
        r_cur: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        tracker: CausalHistoryTracker,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        z_str_c = q_str_c @ h_t.T
        rec_feats_c = tracker.get_query_recurrence_features(query_time, q_sub_c, q_rel_c)
        z_hist_c = z_str_c + self.recurrence_bias(q_rel_c, rec_feats_c)

        with torch.no_grad():
            u_tilde_c = predictive_uncertainty(z_hist_c)

        temp0 = F.softplus(self.raw_init_temp).clamp_min(1e-2)
        q_in = torch.cat([q_str_c, torch.index_select(r_cur, 0, q_rel_c)], dim=-1)
        log_w1_0 = F.log_softmax((F.normalize(self.init_q_role(q_in), dim=-1) @ p1.T) / temp0, dim=-1)
        log_w2_0 = F.log_softmax((F.normalize(self.init_q_comm(q_in), dim=-1) @ p2.T) / temp0, dim=-1)
        z_sem_0 = log_w1_0[:, self.c1] + log_w2_0[:, self.c2]

        gw0, gb0 = self.gamma0_gate.weight[0], self.gamma0_gate.bias[0]
        gamma0 = torch.sigmoid(
            gw0[0] * u_tilde_c[:, None]
            + gw0[1] * torch.exp(-rec_feats_c["c_sro_raw"])
            + gw0[2] * torch.exp(-rec_feats_c["ent_obs_count"])[None, :]
            + gb0
        )
        z0_c = z_hist_c + gamma0 * z_sem_0
        return z0_c, u_tilde_c, rec_feats_c, z_str_c

    def compute_loss(
        self,
        step_logits: List[torch.Tensor],
        targets: torch.Tensor,
        z_str: torch.Tensor,
    ) -> torch.Tensor:
        m = len(step_logits)
        raw_w = [float(k + 1) for k in range(m)]
        w_sum = sum(raw_w)
        relay_loss = sum((w / w_sum) * F.cross_entropy(z_k, targets) for w, z_k in zip(raw_w, step_logits))
        aux_loss = F.cross_entropy(z_str, targets)
        return (1.0 - self.aux_lambda) * relay_loss + self.aux_lambda * aux_loss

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

        q_str, h_t, r_cur, p1, p2 = self._encode_snapshot(query_time, q_sub, q_rel, tracker)
        recent_edges = tracker.get_recent_edges(query_time)
        cache_orig = self.relay_core.prepare_timestamp_cache(h_t, r_cur, p1, p2, recent_edges)

        if total_b <= chunk_size:
            z0, u_tilde, rec_feats, z_str = self._score_initial_chunk(
                query_time, q_sub, q_rel, q_str, h_t, r_cur, p1, p2, tracker
            )
            step_zs, _, _ = self.relay_core.run_chunk(
                sub_c=q_sub,
                rel_c=q_rel,
                q_str_c=q_str,
                z0_c=z0,
                u_tilde_c=u_tilde,
                c_sro_c=rec_feats["c_sro_raw"],
                ent_obs=rec_feats["ent_obs_count"],
                cache=cache_orig,
                num_loops=self.num_loops,
                adaptive_stop=False,
            )
            loss = self.compute_loss(step_zs, q_obj, z_str)
            loss.backward()
            return float(loss.item())

        boundary_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        def _det(t: torch.Tensor) -> torch.Tensor:
            d = t.detach().requires_grad_(True)
            if t.requires_grad:
                boundary_pairs.append((t, d))
            return d

        q_str_d = _det(q_str)
        h_t_d = _det(h_t)
        r_cur_d = _det(r_cur)
        p1_d = _det(p1)
        p2_d = _det(p2)
        cache_d: Dict[str, object] = {
            "h_proj": _det(cache_orig["h_proj"]),
            "r_proj": _det(cache_orig["r_proj"]),
            "psi1": _det(cache_orig["psi1"]),
            "psi2": _det(cache_orig["psi2"]),
            "e_src": cache_orig["e_src"],
            "e_dst": cache_orig["e_dst"],
            "has_edges": cache_orig["has_edges"],
            "phi_e": _det(cache_orig["phi_e"]) if cache_orig["has_edges"] else cache_orig["phi_e"],
            "edge_k": _det(cache_orig["edge_k"]) if cache_orig["has_edges"] else cache_orig["edge_k"],
            "dst_sqrt_deg": cache_orig["dst_sqrt_deg"],
        }

        total_loss = 0.0
        for start in range(0, total_b, chunk_size):
            end = min(total_b, start + chunk_size)
            frac = float(end - start) / float(total_b)
            z0_c, u_tilde_c, rec_feats_c, z_str_c = self._score_initial_chunk(
                query_time,
                q_sub[start:end],
                q_rel[start:end],
                q_str_d[start:end],
                h_t_d,
                r_cur_d,
                p1_d,
                p2_d,
                tracker,
            )
            step_zs, _, _ = self.relay_core.run_chunk(
                sub_c=q_sub[start:end],
                rel_c=q_rel[start:end],
                q_str_c=q_str_d[start:end],
                z0_c=z0_c,
                u_tilde_c=u_tilde_c,
                c_sro_c=rec_feats_c["c_sro_raw"],
                ent_obs=rec_feats_c["ent_obs_count"],
                cache=cache_d,
                num_loops=self.num_loops,
                adaptive_stop=False,
            )
            chunk_loss = frac * self.compute_loss(step_zs, q_obj[start:end], z_str_c)
            chunk_loss.backward()
            total_loss += float(chunk_loss.item())

        surrogate: Optional[torch.Tensor] = None
        for orig, det in boundary_pairs:
            if det.grad is not None:
                term = (orig * det.grad).sum()
                surrogate = term if surrogate is None else (surrogate + term)
        if surrogate is not None:
            surrogate.backward()
        return total_loss

    @torch.no_grad()
    def forward_timestamp(
        self,
        query_time: int,
        q_sub: torch.Tensor,
        q_rel: torch.Tensor,
        tracker: CausalHistoryTracker,
        num_loops: Optional[int] = None,
        adaptive_stop: bool = True,
        chunk_size: int = 256,
    ) -> Dict[str, torch.Tensor]:
        total_b = len(q_sub)
        n_loops = self.num_loops if num_loops is None else int(num_loops)

        q_str, h_t, r_cur, p1, p2 = self._encode_snapshot(query_time, q_sub, q_rel, tracker)
        cache = (
            self.relay_core.prepare_timestamp_cache(h_t, r_cur, p1, p2, tracker.get_recent_edges(query_time))
            if n_loops > 0
            else None
        )

        final_chunks: List[torch.Tensor] = []
        depth_chunks: List[torch.Tensor] = []
        for start in range(0, total_b, chunk_size):
            end = min(total_b, start + chunk_size)
            q_sub_c = q_sub[start:end]
            q_rel_c = q_rel[start:end]
            q_str_c = q_str[start:end]
            z0_c, u_tilde_c, rec_feats_c, _ = self._score_initial_chunk(
                query_time, q_sub_c, q_rel_c, q_str_c, h_t, r_cur, p1, p2, tracker
            )
            if n_loops == 0 or cache is None:
                final_chunks.append(z0_c)
                depth_chunks.append(torch.zeros(len(q_sub_c), dtype=torch.long, device=q_sub.device))
            else:
                _, out_l, out_d = self.relay_core.run_chunk(
                    sub_c=q_sub_c,
                    rel_c=q_rel_c,
                    q_str_c=q_str_c,
                    z0_c=z0_c,
                    u_tilde_c=u_tilde_c,
                    c_sro_c=rec_feats_c["c_sro_raw"],
                    ent_obs=rec_feats_c["ent_obs_count"],
                    cache=cache,
                    num_loops=n_loops,
                    adaptive_stop=adaptive_stop,
                    tau_u=self.tau_u,
                    tau_kl=self.tau_kl,
                )
                final_chunks.append(out_l)
                depth_chunks.append(out_d)

        return {
            "final_logits": torch.cat(final_chunks, dim=0),
            "query_depths": torch.cat(depth_chunks, dim=0),
        }
