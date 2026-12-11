"""Masked multi-head cross-attention for one query and a variable-size set."""

from __future__ import annotations

import math

import torch
from torch import nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int = 2):
        super().__init__()
        if emb_dim < 1 or num_heads < 1 or emb_dim % num_heads != 0:
            raise ValueError("emb_dim must be positive and divisible by num_heads.")
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.q_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        # No bias: an all-masked set must add exactly zero attention information.
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, query, key_value, valid_mask=None):
        """Return features (B,1,D) and per-head weights (B,H,1,L).

        ``valid_mask`` is (B,L); True means the key is visible. An empty or
        fully masked set contributes zero, leaving the normalized query path.
        """
        if query.ndim != 3 or query.shape[1:] != (1, self.emb_dim):
            raise ValueError("query must have shape (B, 1, emb_dim).")
        batch = query.shape[0]
        if (
            key_value.ndim != 3
            or key_value.shape[0] != batch
            or key_value.shape[2] != self.emb_dim
        ):
            raise ValueError("key_value must have shape (B, L, emb_dim).")
        length = key_value.shape[1]
        if valid_mask is None:
            valid_mask = torch.ones(batch, length, dtype=torch.bool, device=query.device)
        elif valid_mask.shape != (batch, length):
            raise ValueError("valid_mask must have shape (B, L).")
        else:
            valid_mask = valid_mask.to(device=query.device, dtype=torch.bool)

        if length == 0:
            return self.norm(query), query.new_zeros((batch, self.num_heads, 1, 0))

        q = self.q_proj(query).reshape(batch, 1, self.num_heads, self.head_dim)
        k = self.k_proj(key_value).reshape(batch, length, self.num_heads, self.head_dim)
        v = self.v_proj(key_value).reshape(batch, length, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        visible = valid_mask[:, None, None, :]
        has_visible = visible.any(dim=-1, keepdim=True)
        masked_scores = scores.masked_fill(~visible, -torch.inf)
        # Softmax over all -inf is NaN, so use finite scores for those rows.
        safe_scores = torch.where(has_visible, masked_scores, torch.zeros_like(scores))
        weights = torch.softmax(safe_scores, dim=-1) * visible

        context = weights @ v
        context = context.transpose(1, 2).reshape(batch, 1, self.emb_dim)
        return self.norm(query + self.out_proj(context)), weights
