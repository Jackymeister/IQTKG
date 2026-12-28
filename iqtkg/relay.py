from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .layers import ContinuousDepthEncoder


def uncertainty(logits, eligible=None):
    x = logits.float() if eligible is None else logits[:, eligible].float()
    if x.size(1) == 1:
        return x.new_zeros(len(x))
    logp = x.log_softmax(-1)
    p = logp.exp()
    entropy = -(p * logp).sum(-1) / math.log(x.size(1))
    best = p.topk(2, dim=1).values
    return (0.5 * (entropy + 1 - (best[:, 0] - best[:, 1]))).clamp(0, 1)


def stop_rows(logits, previous_logp, step, tau_u, tau_kl):
    current_logp = logits.float().log_softmax(-1)
    done = uncertainty(logits) <= tau_u
    if step >= 2:
        kl = (current_logp.exp() * (current_logp - previous_logp)).sum(-1)
        done = done | (kl.clamp_min(0) <= tau_kl)
    return done, current_logp


def interpolation(step, eta0):
    return 1.0 if step == 1 else eta0 / math.sqrt(step - 1)


class SemanticGate(nn.Module):

    def __init__(self, scale, fixed, use_uncertainty=True):
        super().__init__()
        self.scale, self.fixed = scale, fixed
        self.use_uncertainty = use_uncertainty
        self.weight = nn.Parameter(torch.tensor([2., 1.5, 1., -1.5]))

    def forward(self, u, exact_count, observed):
        if self.fixed:
            return self.scale * 0.5
        a, b, c, bias = self.weight.unbind()
        term = a * u[:, None] if self.use_uncertainty else 0.
        return self.scale * torch.sigmoid(term + b * (-exact_count).exp()
                                          + c * (-0.2 * observed).exp() + bias)


@dataclass
class Active:
    ids: torch.Tensor
    values: torch.Tensor
    anchor: torch.Tensor
    change: torch.Tensor

    def restrict(self, keep, n):
        qid = self.ids // n
        take = keep[qid]
        new_batch = keep.long().cumsum(0) - 1
        ids = new_batch[qid[take]] * n + self.ids[take] % n
        return Active(ids, self.values[take], self.anchor[take], self.change[take])


class IterativeRelayCore(nn.Module):

    def __init__(self, hidden_dim, relay_dim, frontier_topk, eta0, rho, ablation):
        super().__init__()
        d = self.d = relay_dim
        self.frontier_topk, self.eta0, self.rho = frontier_topk, eta0, rho
        self.history = ablation != "no-history"
        self.semantic = ablation not in ("no-relay", "no-both")
        self.q_proj = nn.Linear(hidden_dim, d)
        self.q_norm = nn.LayerNorm(d)
        self.cand_proj = nn.Linear(hidden_dim, d, bias=False)
        self.rel_proj = nn.Linear(hidden_dim, d, bias=False)
        self.depth_enc = ContinuousDepthEncoder(d)
        self.register_buffer("time_freqs", torch.exp(torch.linspace(0., -4., d // 2)))
        self.edge_op = nn.Sequential(nn.Linear(d + 2 * (d // 2), d), nn.GELU(), nn.Linear(d, d))
        self.edge_att_q = nn.Linear(d, d, bias=False)
        self.edge_att_k = nn.Linear(d, d, bias=False)
        self.code_gru = nn.GRUCell(d, d, bias=False)
        self.temperature = nn.Parameter(torch.tensor(0.25))
        self.node_gru = nn.GRUCell(2 * d, d)
        self.node_norm = nn.LayerNorm(d)
        self.node_score = nn.Linear(d, 1, bias=False)
        self.code_score = nn.Linear(d, 1, bias=False)
        self.gamma = SemanticGate(0.40, ablation == "fixed-gate", ablation != "no-gate-uncertainty")
        self.zeta = nn.Linear(d + 2, 1)
        self.fixed_gate = ablation == "fixed-gate"

    def prepare_edges(self, n, relations, edges):
        src, rel, dst, age = edges
        order = src.argsort(stable=True)
        counts = torch.bincount(src, minlength=n)
        ptr = F.pad(counts.cumsum(0), (1, 0))
        degree = torch.bincount(dst, minlength=n).float().clamp_min(1).sqrt()
        angles = torch.log1p(age[order].float())[:, None] * self.time_freqs
        x = torch.cat((self.rel_proj(relations)[rel[order]], angles.sin(), angles.cos()), -1)
        phi = self.edge_op(x)
        return ptr, dst[order], degree, phi, self.edge_att_k(phi)

    def _send(self, state, q_step, graph, n):
        ptr, dst, degree, phi, keys = graph
        b = len(q_step)
        if not self.history or not len(dst):
            return state.ids[:0], state.values[:0]
        if len(state.ids) == b:
            slots = torch.arange(b, device=dst.device)
        else:
            rows = state.ids // n
            order = state.change.argsort(descending=True, stable=True)
            order = order[rows[order].argsort(stable=True)]
            rank = torch.arange(len(order), device=dst.device) - torch.searchsorted(rows, rows)
            slots = order[rank < self.frontier_topk]
        senders = state.ids[slots] % n
        lengths = ptr[senders + 1] - ptr[senders]
        groups = torch.repeat_interleave(torch.arange(len(slots), device=dst.device), lengths)
        offsets = torch.arange(len(groups), device=dst.device)
        edge = offsets + (ptr[senders] - lengths.cumsum(0) + lengths)[groups]
        sending_slot = slots[groups]
        batch = state.ids[sending_slot] // n
        to = dst[edge]
        att = (self.edge_att_q(q_step)[batch] * keys[edge]).sum(-1) / math.sqrt(self.d)
        msg = state.values[sending_slot] * phi[edge] * (att.sigmoid() / degree[to])[:, None]
        return batch * n + to, msg

    def _codes(self, q_step, active, books, features, memories, n):
        b = len(q_step)
        row, entity = active.ids // n, active.ids % n
        pooled = torch.zeros_like(q_step)
        log_prior = q_step.new_zeros((b, n))
        g_readout = torch.zeros_like(log_prior)
        messages, updated = [], []
        if self.semantic:
            for book, (_, psi, sqrt_count), previous in zip(books, features, memories):
                code = book.ids
                group = row * book.size + code[entity]
                sums = q_step.new_zeros((b * book.size, self.d)).index_add(0, group, active.values)
                inputs = sums.view(b, book.size, self.d) / sqrt_count[None, :, None]
                mem = self.code_gru(inputs.flatten(0, 1), previous.flatten(0, 1)).view_as(previous)
                score = q_step @ psi.T / self.temperature.abs().clamp_min(0.05)
                score = score + self.rho * (q_step[:, None] * mem).sum(-1)
                logw = score.log_softmax(-1)
                weight = logw.exp().unsqueeze(-1)
                pooled = pooled + (weight * (psi[None] + mem)).sum(1)
                message = weight * mem
                g_readout = g_readout + self.code_score(message).squeeze(-1)[:, code]
                log_prior = log_prior + logw[:, code]
                messages.append(message)
                updated.append(mem)
        return pooled, log_prior, g_readout, messages, updated

    def _update(self, step, state, destinations, incoming, messages, books, n):
        ids, inverse = torch.unique(torch.cat([state.ids, destinations]), sorted=True, return_inverse=True)
        old_at, received_at = inverse[:len(state.ids)], inverse[len(state.ids):]
        zeros = state.values.new_zeros((len(ids), self.d))
        old = zeros.index_copy(0, old_at, state.values)
        anchor = zeros.index_copy(0, old_at, state.anchor)
        total = zeros.index_add(0, received_at, incoming)
        for book, msg in zip(books, messages):
            total = total + msg[ids // n, book.ids[ids % n]]
        proposal = self.node_norm(self.node_gru(torch.cat([total, anchor], dim=1), old))
        new = torch.lerp(old, proposal, interpolation(step, self.eta0))
        change = (new - old).detach().norm(dim=-1)
        return Active(ids, new, new if step == 1 else anchor, change)

    def forward(self, initial, u, decoded, subjects, counts, observed, books, features,
                candidates, graph, steps, adaptive, tau_u, tau_kl, keep_steps=False):
        n = initial.size(1)
        final = initial.clone()
        depths = torch.zeros_like(subjects)
        trace = [initial] if keep_steps else []
        edge_ops = 0
        live = torch.arange(len(u), device=u.device)
        if adaptive:
            live = live[u > tau_u]
        if steps == 0 or not len(live):
            return final, depths, edge_ops, trace

        q = self.q_norm(self.q_proj(decoded[live]))
        ids = torch.arange(len(q), device=u.device) * n + subjects[live]
        active = Active(ids, q, q, q.detach().norm(dim=-1))
        memories = [q.new_zeros(len(q), book.size, self.d) for book in books]
        last_logp = None
        for k in range(1, steps + 1):
            q_step = F.normalize(q + self.depth_enc(k, q.device, q.dtype), dim=-1)
            dest, incoming = self._send(active, q_step, graph, n)
            edge_ops += len(dest)
            context, sem, g_score, msgs, memories = self._codes(
                q_step, active, books, features, memories, n)
            q = self.q_norm(q + self.rho * context)
            active = self._update(k, active, dest, incoming, msgs, books, n)
            h_score = g_score.new_zeros(len(q) * n).scatter(
                0, active.ids, self.node_score(active.values).squeeze(-1)).view(len(q), n)
            delta = q @ candidates.T + g_score + h_score
            gate_input = torch.cat([q, u[live, None], q.new_full((len(q), 1), math.log1p(k))], 1)
            zeta = 0.5 if self.fixed_gate else self.zeta(gate_input).sigmoid()
            gamma = self.gamma(u[live], counts[live], observed)
            logits = initial[live] + zeta * delta + gamma * sem
            if keep_steps:
                trace.append(logits)
            if adaptive:
                final[live] = logits
                depths[live] = k
            else:
                final = logits
                depths.fill_(k)
            if adaptive and k < steps:
                done, current_logp = stop_rows(logits, last_logp, k, tau_u, tau_kl)
                keep = ~done
                live = live[keep]
                if not len(live):
                    break
                last_logp = current_logp[keep]
                q, active = q[keep], active.restrict(keep, n)
                memories = [memory[keep] for memory in memories]
        return final, depths, edge_ops, trace
