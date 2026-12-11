"""Mean-pooling baseline and three-stage Figure 6 feature extractor."""

import torch
from torch import nn

from transformers.cross_attention_block import CrossAttentionBlock


class MeanPoolingFeatureExtractor(nn.Module):
    """The teaching baseline, kept for controlled comparisons."""

    def __init__(self, emb_dim: int = 32):
        super().__init__()
        self.output_dim = 4 + 2 * emb_dim
        self.own_embed = nn.Linear(4, emb_dim)
        self.poi_embed = nn.Linear(4, emb_dim)
        self.neighbor_embed = nn.Linear(5, emb_dim)

    def forward(self, own, poi, neighbors):
        """own (B,4), poi (B,K,4), neighbors (B,N-1,5)."""
        if own.ndim != 2 or poi.ndim != 3 or neighbors.ndim != 3:
            raise ValueError("Expected (B,4), (B,K,4), (B,N-1,5).")
        # Independent PoI and visible-neighbor means from the original baseline.
        own_token = torch.relu(self.own_embed(own))
        poi_summary = torch.relu(self.poi_embed(poi)).mean(dim=1)
        visible = (neighbors[..., 4:5] > 0.5).to(neighbors.dtype)
        neighbor_tokens = torch.relu(self.neighbor_embed(neighbors))
        neighbor_summary = (neighbor_tokens * visible).sum(dim=1)
        neighbor_summary = neighbor_summary / visible.sum(dim=1).clamp_min(1)

        return torch.cat(
            (own, own_token + poi_summary, own_token + neighbor_summary), dim=-1
        )


class HierarchicalFeatureExtractor(nn.Module):
    """Own-to-PoI, then neighbor, then PoI cross-attention."""

    def __init__(self, emb_dim: int = 32):
        super().__init__()
        self.output_dim = 4 + 2 * emb_dim
        self.own_embed = nn.Linear(4, emb_dim)
        self.poi_embed = nn.Linear(4, emb_dim)
        self.neighbor_embed = nn.Linear(5, emb_dim)
        self.stage1 = CrossAttentionBlock(emb_dim)
        self.stage2 = CrossAttentionBlock(emb_dim)
        self.stage3 = CrossAttentionBlock(emb_dim)

    def forward(self, own, poi, neighbors):
        """own (B,4), poi (B,K,4), neighbors (B,N-1,5)."""
        if own.ndim != 2 or own.shape[1] != 4:
            raise ValueError("own must have shape (B, 4).")
        if poi.ndim != 3 or poi.shape[0] != own.shape[0] or poi.shape[2] != 4:
            raise ValueError("poi must have shape (B, K, 4).")
        if (
            neighbors.ndim != 3
            or neighbors.shape[0] != own.shape[0]
            or neighbors.shape[2] != 5
        ):
            raise ValueError("neighbors must have shape (B, N-1, 5).")

        visible_neighbors = neighbors[..., 4] > 0.5
        own_token = torch.relu(self.own_embed(own)).unsqueeze(1)
        poi_tokens = torch.relu(self.poi_embed(poi))
        neighbor_tokens = torch.relu(self.neighbor_embed(neighbors))

        stage1, _ = self.stage1(own_token, poi_tokens)
        stage1 = torch.relu(stage1)
        stage2, _ = self.stage2(stage1, neighbor_tokens, visible_neighbors)
        stage2 = torch.relu(stage2)
        stage3, _ = self.stage3(stage2, poi_tokens)
        stage3 = torch.relu(stage3)

        return torch.cat((own, stage2.squeeze(1), stage3.squeeze(1)), dim=-1)
