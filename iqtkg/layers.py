from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SemanticBook(nn.Module):

    def __init__(self, ids, size, hidden_dim, relay_dim):
        super().__init__()
        ids = torch.as_tensor(ids, dtype=torch.long).clone()
        if ids.ndim != 1 or size < 1 or (ids < 0).any() or (ids >= size).any():
            raise ValueError("Invalid code assignments")
        self.register_buffer("ids", ids)
        self.size = int(size)
        self.embedding = nn.Embedding(size, hidden_dim)
        nn.init.normal_(self.embedding.weight, std=hidden_dim ** -0.5)
        self.mean_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.relay_proj = nn.Linear(hidden_dim, relay_dim, bias=False)

    def representations(self, temporal, members):
        indices = self.ids[members]
        count = torch.bincount(indices, minlength=self.size).to(temporal.dtype).clamp_min(1)
        sums = temporal.new_zeros(self.size, temporal.shape[-1]).index_add(0, indices, temporal[members])
        p = F.normalize(self.embedding.weight + self.mean_proj(sums / count[:, None]), dim=-1)
        return p, F.normalize(self.relay_proj(p), dim=-1), count.sqrt()


class PureRelGraphLayer(nn.Module):

    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.msg_linear, self.self_loop = (
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(2)
        )
        self.drop = nn.Dropout(dropout)
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_uniform_(self.msg_linear.weight, gain=gain)
        nn.init.xavier_uniform_(self.self_loop.weight, gain=gain)

    def forward(self, h, rel_emb, triples):
        src, rel, dst = triples.unbind(1)
        msg = self.msg_linear(h[src] + rel_emb[rel])
        sums = torch.zeros_like(h).index_add(0, dst, msg)
        deg = torch.bincount(dst, minlength=len(h))[:, None]
        agg = sums / deg.clamp_min(1)
        out = F.leaky_relu(self.drop(self.self_loop(h)) + self.drop(agg), 0.2)
        return torch.where(deg > 0, out, h)


class ConvTransEDecoder(nn.Module):

    def __init__(self, hidden_dim, channels=50, kernel_size=3, dropout=0.2):
        super().__init__()
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(2, channels, kernel_size, padding=kernel_size // 2)
        self.conv_norm = nn.GroupNorm(1, channels)
        self.fc = nn.Linear(hidden_dim * channels, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def encode_query(self, sub_emb, rel_emb):
        x = self.in_norm(torch.stack([sub_emb, rel_emb], dim=1))
        x = self.conv_norm(self.conv1(self.drop(x)))
        x = self.fc(self.drop(F.relu(x)).flatten(1))
        return F.relu(self.out_norm(self.drop(x)))


class EntityRecurrencePrior(nn.Module):
    def __init__(self, num_directed_relations):
        super().__init__()
        self.rel_weights = nn.Embedding(num_directed_relations, 4)
        weights = self.rel_weights.weight
        with torch.no_grad():
            weights.copy_(weights.new_tensor([-0.9, -1.1, -1.6, -1.2]))

    def forward(self, q_rel, rec_feats):
        exact_fast, exact_slow, pair, transition = F.softplus(self.rel_weights(q_rel)).split(1, dim=-1)
        scores = exact_fast * rec_feats["c_sro_fast"].log1p()
        scores = scores + exact_slow * rec_feats["c_sro_slow"].log1p()
        scores = scores + pair * rec_feats["c_so_fast"].log1p()
        return scores + transition * rec_feats["pair_rel_compat"]


class ContinuousDepthEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        bands = torch.linspace(0.0, -3.0, steps=dim // 2)
        self.register_buffer("freqs", bands.exp())
        self.proj = nn.Linear(bands.numel() * 2, dim)

    def forward(self, step_k, device, dtype):
        frequencies = self.freqs.to(device=device, dtype=torch.float32)
        phase = frequencies.mul(math.log1p(float(step_k)))
        features = torch.cat((phase.sin(), phase.cos()))
        return self.proj(features.to(dtype=dtype))
