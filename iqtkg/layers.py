from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticCodebook(nn.Module):
    def __init__(self, num_codes: int, dim: int) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.dim = int(dim)
        self.embedding = nn.Embedding(self.num_codes, self.dim)
        nn.init.normal_(self.embedding.weight, std=1.0 / math.sqrt(self.dim))

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(idx)


class EntityNameEncoder(nn.Module):
    def __init__(self, num_words: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(max(1, num_words), hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.word_emb.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(
        self,
        num_entities: int,
        ent_idx: torch.Tensor,
        word_idx: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        out = torch.zeros((num_entities, self.word_emb.embedding_dim), dtype=dtype, device=device)
        if len(ent_idx) == 0:
            return out
        tok_feats = self.drop(self.word_emb(word_idx).to(dtype))
        deg = torch.zeros(num_entities, dtype=dtype, device=device)
        out.index_add_(0, ent_idx, tok_feats)
        deg.index_add_(0, ent_idx, torch.ones(len(ent_idx), dtype=dtype, device=device))
        mean_tok = out / deg.clamp_min(1.0)[:, None]
        return torch.where((deg > 0)[:, None], self.proj(mean_tok), out)


class RelationalGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.msg_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_loop = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.msg_linear.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.self_loop.weight, gain=nn.init.calculate_gain("relu"))

    def forward(
        self,
        h: torch.Tensor,
        rel_emb: torch.Tensor,
        src: torch.Tensor,
        rel: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        if len(src) == 0:
            return h
        n = len(h)
        msg = self.msg_linear(torch.index_select(h, 0, src) + torch.index_select(rel_emb, 0, rel))
        agg = torch.zeros_like(h)
        deg = torch.zeros(n, dtype=h.dtype, device=h.device)
        agg.index_add_(0, dst, msg)
        deg.index_add_(0, dst, torch.ones(len(src), dtype=h.dtype, device=h.device))
        mean_msg = agg / deg.clamp_min(1.0)[:, None]
        out = F.leaky_relu(self.drop(self.self_loop(h)) + self.drop(mean_msg), 0.2)
        return torch.where((deg > 0)[:, None], out, h)


class ConvTransEDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        channels: int = 50,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm1d(2)
        self.inp_drop = nn.Dropout(dropout)
        self.conv1 = nn.Conv1d(2, channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.feat_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * channels, hidden_dim)
        self.hid_drop = nn.Dropout(dropout)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

    def _apply_bn(self, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        if self.training and len(x) == 1:
            return F.batch_norm(
                x, bn.running_mean, bn.running_var, bn.weight, bn.bias, training=False, eps=bn.eps
            )
        return bn(x)

    def encode_query(self, sub_emb: torch.Tensor, rel_emb: torch.Tensor) -> torch.Tensor:
        b = len(sub_emb)
        x = self._apply_bn(self.bn0, torch.stack([sub_emb, rel_emb], dim=1))
        x = self.conv1(self.inp_drop(x))
        x = self._apply_bn(self.bn1, x)
        x = self.feat_drop(F.relu(x)).reshape(b, -1)
        x = self.hid_drop(self.fc(x))
        x = self._apply_bn(self.bn2, x)
        return F.relu(x)


class RecurrenceBias(nn.Module):
    def __init__(self, num_directed_relations: int) -> None:
        super().__init__()
        self.rel_weights = nn.Embedding(num_directed_relations, 3)
        nn.init.zeros_(self.rel_weights.weight)

    def forward(self, q_rel: torch.Tensor, rec_feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        w = F.softplus(self.rel_weights(q_rel))
        return (
            w[:, 0:1] * torch.log1p(rec_feats["c_sro_recent"])
            + w[:, 1:2] * torch.log1p(rec_feats["c_sro_raw"])
            + w[:, 2:3] * torch.log1p(rec_feats["c_so_recent"])
        )


class StepEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, -3.0, half))
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(2 * half, dim)

    def forward(self, step_k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        angles = math.log1p(float(step_k)) * self.freqs.to(device=device, dtype=torch.float32)
        raw = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(dtype=dtype)
        return self.proj(raw)
