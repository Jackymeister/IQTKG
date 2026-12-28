from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .layers import ConvTransEDecoder, EntityRecurrencePrior, PureRelGraphLayer, SemanticBook
from .relay import IterativeRelayCore, SemanticGate, uncertainty


class IQTKGModel(nn.Module):
    def __init__(self, num_entities, num_directed_relations, code_pack,
                 hidden_dim=200, relay_dim=64, num_loops=3, aux_lambda=0.3,
                 dropout=0.2, frontier_topk=32, eta0=0.85, rho=0.25, ablation="full"):
        super().__init__()
        if not (2 <= relay_dim < hidden_dim and 0 < eta0 <= 1 and frontier_topk > 0):
            raise ValueError("Require 2 <= relay_dim < hidden_dim, 0 < eta0 <= 1, Kf > 0")
        if not 0 <= aux_lambda <= 1 or num_loops < 0 or not math.isfinite(rho):
            raise ValueError("Invalid loss weight, depth or evidence scale")
        if ablation not in {"full", "no-role", "no-community", "no-both", "random", "fixed-gate",
                            "no-gate-uncertainty", "no-iter", "no-relay", "no-history",
                            "no-name", "no-estimate", "no-text"}:
            raise ValueError(f"Unknown variant {ablation}")
        self.n_ent, self.n_rel = num_entities, num_directed_relations
        self.hidden_dim = d = hidden_dim
        self.default_num_loops = 0 if ablation == "no-iter" else num_loops
        self.aux_lambda, self.ablation = aux_lambda, ablation
        self.register_buffer("train_freq", torch.as_tensor(code_pack["train_freq"], dtype=torch.float32).clone())
        for name in ("lex_ent_idx", "lex_word_idx"):
            self.register_buffer(name, torch.as_tensor(code_pack[name], dtype=torch.long).clone())
        if len(self.train_freq) != num_entities or (self.train_freq < 0).any():
            raise ValueError("Training frequencies do not match the graph")

        self.books = nn.ModuleList()
        for index, component in ((1, "role"), (2, "community")):
            if ablation in ("no-both", "no-" + component):
                continue
            ids, size = code_pack[f"c{index}"], int(code_pack[f"k{index}"])
            if len(ids) != num_entities:
                raise ValueError("Semantic ID count does not match entity count")
            self.books.append(SemanticBook(ids, size, d, relay_dim))

        self.ent_emb = nn.Embedding(num_entities, d)
        self.rel_emb = nn.Embedding(num_directed_relations, d)
        self.word_emb = nn.Embedding(max(1, int(code_pack["num_words"])), d)
        for emb in (self.ent_emb, self.rel_emb, self.word_emb):
            nn.init.normal_(emb.weight, std=1 / math.sqrt(d))
        self.local_gnn1 = PureRelGraphLayer(d, dropout)
        self.local_gnn2 = PureRelGraphLayer(d, dropout)
        self.time_weight = nn.Parameter(torch.randn(1, d))
        self.time_bias = nn.Parameter(torch.randn(1, d))
        self.time_proj = nn.Linear(2 * d, d)
        self.entity_gru = nn.GRUCell(d, d)
        self.rel_time_gate = nn.Linear(d, d)
        self.decoder = ConvTransEDecoder(d, dropout=dropout)
        self.prior = EntityRecurrencePrior(num_directed_relations)
        self.sid_temp = nn.Parameter(torch.tensor(0.25))
        self.gamma0 = SemanticGate(0.35, ablation == "fixed-gate", ablation != "no-gate-uncertainty")
        self.relay = IterativeRelayCore(d, relay_dim, frontier_topk, eta0, rho, ablation)

    def _base_entities(self):
        shrink = torch.sqrt(self.train_freq / (self.train_freq + 3.0))
        h = shrink[:, None] * self.ent_emb.weight
        if self.ablation not in ("no-name", "no-text") and len(self.lex_ent_idx):
            words = torch.zeros_like(h).index_add(0, self.lex_ent_idx, self.word_emb(self.lex_word_idx))
            degree = torch.bincount(self.lex_ent_idx, minlength=self.n_ent).clamp_min(1)
            h = h + words / degree[:, None]
        for book in self.books:
            h = h + book.embedding(book.ids)
        return h

    def _encode_snapshot(self, query_time, tracker):
        h, base = self._base_entities(), self.rel_emb.weight
        r = F.normalize(base, dim=-1)
        for t, triples in tracker.get_local_snapshots(query_time):
            age = float(query_time - t)
            time = 0.1 * torch.cos(self.time_weight * age + self.time_bias)
            x = F.normalize(self.time_proj(torch.cat((h, time.expand_as(h)), -1)), dim=-1)
            y = F.normalize(self.local_gnn1(x, base, triples), dim=-1)
            y = F.normalize(self.local_gnn2(y, base, triples), dim=-1)
            h = F.normalize(self.entity_gru(y, h), dim=-1)
            src, rel, dst = triples.unbind(1)
            totals = torch.zeros_like(base).index_add(0, rel, 0.5 * (x[src] + x[dst]))
            counts = torch.bincount(rel, minlength=self.n_rel).clamp_min(1)[:, None]
            summary = base + totals / counts
            gate = self.rel_time_gate(summary).sigmoid()
            r = F.normalize(gate * summary + (1.0 - gate) * r, dim=-1)
        return h, r

    def prepare_timestamp(self, query_time, tracker):
        tracker.assert_strict_causality(query_time)
        h, r = self._encode_snapshot(query_time, tracker)
        members = (self.train_freq > 0) | (tracker.ent_obs_count > 0)
        features = tuple(book.representations(h, members) for book in self.books)
        graph = self.relay.prepare_edges(self.n_ent, r, tracker.get_loop_window_edges(query_time))
        return dict(time=query_time, history=tracker, observed=tracker.last_observed_time,
                    entities=h.tanh(), relations=r, features=features,
                    candidates=self.relay.cand_proj(h), graph=graph)

    def _score_initial_chunk(self, t, subjects, relations, cache):
        h, r = cache["entities"], cache["relations"][relations]
        decoded = self.decoder.encode_query(h[subjects], r)
        structural = decoded @ h.T
        rec = cache["history"].get_query_recurrence_features(t, subjects, relations)
        historical = structural + self.prior(relations, rec)
        eligible = self.train_freq > 0 if self.training else None
        u = uncertainty(historical, eligible)
        query = torch.cat((decoded, r), -1)
        semantic = torch.zeros_like(historical)
        for book, (p, _, _) in zip(self.books, cache["features"]):
            scores = F.normalize(book.query_proj(query), dim=-1) @ p.T
            logw = F.log_softmax(scores / self.sid_temp.abs().clamp_min(0.05), dim=-1)
            semantic = semantic + logw[:, book.ids]
        counts, observed = rec["c_sro_raw"], rec["ent_obs_count"]
        initial = historical + self.gamma0(u, counts, observed) * semantic
        return structural, initial, u, decoded, counts, observed

    def _chunk(self, cache, subjects, relations, steps, adaptive, tau_u, tau_kl, trace=False):
        structural, initial, u, q, counts, observed = self._score_initial_chunk(
            cache["time"], subjects, relations, cache)
        final, depths, edge_ops, logits = self.relay(
            initial, u, q, subjects, counts, observed, self.books, cache["features"],
            cache["candidates"], cache["graph"], steps, adaptive, tau_u, tau_kl, trace)
        return final, depths, u, edge_ops, logits, structural

    @torch.no_grad()
    def forward_timestamp(self, query_time, q_sub, q_rel, tracker, num_loops=None,
                          halt_mode="early_halt", halt_uncertainty_thresh=0.15,
                          halt_kl_thresh=0.008, chunk_size=256, prepared=None):
        if self.training:
            raise RuntimeError("Call model.eval() for inference")
        if halt_mode not in ("early_halt", "fixed") or chunk_size < 1:
            raise ValueError("Invalid halt mode or chunk size")
        if not (0 <= halt_uncertainty_thresh <= 1 and halt_kl_thresh >= 0):
            raise ValueError("Invalid halting thresholds")
        steps = self.default_num_loops if num_loops is None else int(num_loops)
        if steps < 0 or (self.ablation == "no-iter" and steps > 0):
            raise ValueError("Incompatible inference depth")
        tracker.assert_strict_causality(query_time)
        cache = self.prepare_timestamp(query_time, tracker) if prepared is None else prepared
        if (cache["time"] != query_time or cache["history"] is not tracker
                or cache["observed"] != tracker.last_observed_time):
            raise RuntimeError("Stale timestamp context")
        if q_sub.shape != q_rel.shape or q_sub.ndim != 1 or not len(q_sub):
            raise ValueError("Expected equally sized nonempty vectors of query IDs")
        logits, depths, uncertainty_rows, total = [], [], [], 0
        for s, r in zip(q_sub.split(chunk_size), q_rel.split(chunk_size)):
            z, k, u, ops, _, _ = self._chunk(cache, s, r, steps, halt_mode == "early_halt",
                                             halt_uncertainty_thresh, halt_kl_thresh)
            logits.append(z)
            depths.append(k)
            uncertainty_rows.append(u)
            total += ops
        return dict(final_logits=torch.cat(logits), query_depths=torch.cat(depths),
                    initial_uncertainty=torch.cat(uncertainty_rows), active_edge_ops=total)

    def compute_loss(self, step_logits, targets, s_str):
        unseen = self.train_freq == 0

        def ce(scores):
            return F.cross_entropy(scores.masked_fill(unseen[None], -torch.inf), targets)

        weights = [0.8 + 0.15 * k + 0.07 * k * k for k in range(len(step_logits))]
        loss = sum(w * ce(z) for w, z in zip(weights, step_logits)) / sum(weights)
        return (1 - self.aux_lambda) * loss + self.aux_lambda * ce(s_str)

    def forward_and_backward_timestamp(self, query_time, q_sub, q_rel, q_obj, tracker,
                                       chunk_size=128):
        if not self.training or chunk_size < 1 or not len(q_sub):
            raise ValueError("Training mode, positive chunk size and nonempty queries required")
        if q_sub.shape != q_obj.shape or q_sub.shape != q_rel.shape or q_sub.ndim != 1:
            raise ValueError("Expected equally sized training query vectors")
        if (self.train_freq[q_obj] <= 0).any() or (self.train_freq[q_sub] <= 0).any():
            raise ValueError("Unseen endpoint in training queries")
        context = self.prepare_timestamp(query_time, tracker)
        links = []

        def as_leaf(value):
            if isinstance(value, tuple):
                return tuple(as_leaf(v) for v in value)
            if torch.is_tensor(value) and value.requires_grad:
                leaf = value.detach().requires_grad_()
                links.append((value, leaf))
                return leaf
            return value

        cache = {key: as_leaf(v) for key, v in context.items()}
        total = self.train_freq.new_zeros(())
        for s, r, o in zip(q_sub.split(chunk_size), q_rel.split(chunk_size), q_obj.split(chunk_size)):
            outputs = self._chunk(cache, s, r, self.default_num_loops, False, 0., 0., True)
            logits, structural = outputs[-2:]
            loss = self.compute_loss(logits, o, structural) * (len(s) / len(q_sub))
            loss.backward()
            total += loss.detach()
            del outputs, logits, structural, loss
        used = [(v, leaf.grad) for v, leaf in links if leaf.grad is not None]
        if used:
            torch.autograd.backward([v for v, _ in used], [g for _, g in used])
        return float(total)
