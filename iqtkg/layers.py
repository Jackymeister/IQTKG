"""Core neural building blocks for IQTKG."""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class StaticLexicalAnchor(nn.Module):
    """Fuses entity embeddings with surface-name token representations."""

    def __init__(self, num_words: int, hidden_dim: int, num_edge_types: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(max(1, num_words), hidden_dim)
        self.type_weight = nn.Parameter(torch.ones(num_edge_types, hidden_dim))
        self.word_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ent_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.word_emb.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.xavier_uniform_(self.word_proj.weight)
        nn.init.xavier_uniform_(self.ent_self.weight)


class PureRelGraphLayer(nn.Module):
    """Relation-aware message passing layer in pure PyTorch."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.msg_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_loop = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.msg_linear.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.self_loop.weight, gain=nn.init.calculate_gain("relu"))


class ConvTransEDecoder(nn.Module):
    """ConvTransE query-relation encoder for initial structural scoring."""

    def __init__(
        self,
        hidden_dim: int,
        channels: int = 50,
        kernel_size: int = 3,
        inp_drop: float = 0.2,
        feat_drop: float = 0.2,
        hid_drop: float = 0.2,
    ) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm1d(2)
        self.inp_drop = nn.Dropout(inp_drop)
        self.conv1 = nn.Conv1d(2, channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.feat_drop = nn.Dropout(feat_drop)
        self.fc = nn.Linear(hidden_dim * channels, hidden_dim)
        self.hid_drop = nn.Dropout(hid_drop)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

    def encode_query(self, sub_emb: torch.Tensor, rel_emb: torch.Tensor) -> torch.Tensor:
        b = len(sub_emb)
        stacked = torch.stack([sub_emb, rel_emb], dim=1)
        if self.training and b == 1:
            x = F.batch_norm(
                stacked, self.bn0.running_mean, self.bn0.running_var,
                self.bn0.weight, self.bn0.bias, training=False, eps=self.bn0.eps,
            )
        else:
            x = self.bn0(stacked)
        x = self.conv1(self.inp_drop(x))
        if self.training and b == 1:
            x = F.batch_norm(
                x, self.bn1.running_mean, self.bn1.running_var,
                self.bn1.weight, self.bn1.bias, training=False, eps=self.bn1.eps,
            )
        else:
            x = self.bn1(x)
        x = self.feat_drop(F.relu(x)).reshape(b, -1)
        x = self.hid_drop(self.fc(x))
        if self.training and b == 1:
            x = F.batch_norm(
                x, self.bn2.running_mean, self.bn2.running_var,
                self.bn2.weight, self.bn2.bias, training=False, eps=self.bn2.eps,
            )
        else:
            x = self.bn2(x)
        return F.relu(x)


class EntityRecurrencePrior(nn.Module):
    """Four-term strictly causal (< t) entity recurrence and relation-transfer bias."""

    def __init__(self, num_directed_relations: int) -> None:
        super().__init__()
        self.rel_weights = nn.Embedding(num_directed_relations, 4)
        with torch.no_grad():
            self.rel_weights.weight.zero_()
            self.rel_weights.weight[:, 0].fill_(-0.9)
            self.rel_weights.weight[:, 1].fill_(-1.1)
            self.rel_weights.weight[:, 2].fill_(-1.6)
            self.rel_weights.weight[:, 3].fill_(-1.2)

    def forward(self, q_rel: torch.Tensor, rec_feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        w = F.softplus(self.rel_weights(q_rel))
        return (
            w[:, 0:1] * torch.log1p(rec_feats["c_sro_fast"])
            + w[:, 1:2] * torch.log1p(rec_feats["c_sro_slow"])
            + w[:, 2:3] * torch.log1p(rec_feats["c_so_fast"])
            + w[:, 3:4] * rec_feats["pair_rel_compat"]
        )


class ContinuousDepthEncoder(nn.Module):
    """Smooth log-frequency encoding of reasoning depth k."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, -3.0, half))
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(2 * half, dim)

    def forward(self, step_k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        val = math.log1p(float(step_k))
        angles = val * self.freqs.to(device=device, dtype=torch.float32)
        raw = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(dtype=dtype)
        return self.proj(raw)


def sinkhorn_log_balance(logits: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp balancing over [N, K] assignment logits."""
    n_rows, n_cols = logits.shape
    q = logits - logits.max(dim=-1, keepdim=True).values
    log_ratio = math.log(float(n_rows) / max(float(n_cols), 1.0))
    for _ in range(n_iters):
        q = q - torch.logsumexp(q, dim=-1, keepdim=True)
        q = q - torch.logsumexp(q, dim=0, keepdim=True) + log_ratio
    return q


class LinearCodebook(nn.Module):
    """Linearly reparameterized semantic codebook preventing codebook collapse."""

    def __init__(self, num_codes: int, dim: int, init_std: float = 0.2, orth_init: bool = False) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.dim = int(dim)
        self.raw = nn.Parameter(torch.empty(num_codes, dim))
        if orth_init and num_codes <= dim:
            nn.init.orthogonal_(self.raw)
            with torch.no_grad():
                self.raw.mul_(0.5)
        else:
            nn.init.normal_(self.raw, std=init_std)
        self.proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.proj.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.proj(self.raw)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(idx, self.weight)

    def orth_loss(self) -> torch.Tensor:
        c = F.normalize(self.weight, dim=-1)
        gram = c @ c.T
        eye = torch.eye(self.num_codes, dtype=gram.dtype, device=gram.device)
        return ((gram - eye) ** 2).mean()
