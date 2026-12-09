from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class MolecularGraphEncoderConfig:
    d_model: int = 256
    num_layers: int = 4
    num_heads: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    z_dim: int = 256
    max_distance: int = 8


class GraphTransformerLayer(nn.Module):
    def __init__(self, config: MolecularGraphEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.dim_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_feedforward, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        pair_bias: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_nodes, _ = x.shape
        bias = pair_bias.permute(0, 3, 1, 2).reshape(batch * self.config.num_heads, num_nodes, num_nodes)
        padding_bias = torch.zeros_like(key_padding_mask, dtype=x.dtype).masked_fill(key_padding_mask, -1e4)
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            attn_mask=bias,
            key_padding_mask=padding_bias,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class MolecularGraphTransformerEncoder(nn.Module):
    """Graphormer-style molecule encoder for chemical latent alignment."""

    def __init__(self, config: MolecularGraphEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.atom_embeddings = nn.ModuleList(
            [
                nn.Embedding(119, config.d_model, padding_idx=0),  # atomic number
                nn.Embedding(8, config.d_model, padding_idx=0),  # heavy-atom degree + 1
                nn.Embedding(12, config.d_model, padding_idx=0),  # formal charge offset + 1
                nn.Embedding(8, config.d_model, padding_idx=0),  # chirality
                nn.Embedding(8, config.d_model, padding_idx=0),  # hybridization
                nn.Embedding(3, config.d_model, padding_idx=0),  # aromatic flag + 1
                nn.Embedding(3, config.d_model, padding_idx=0),  # ring flag + 1
                nn.Embedding(8, config.d_model, padding_idx=0),  # total H count + 1
            ]
        )
        self.graph_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.distance_bias = nn.Embedding(config.max_distance + 2, config.num_heads)
        self.bond_bias = nn.Embedding(6, config.num_heads, padding_idx=0)
        self.input_norm = nn.LayerNorm(config.d_model)
        self.layers = nn.ModuleList([GraphTransformerLayer(config) for _ in range(config.num_layers)])
        self.output_norm = nn.LayerNorm(config.d_model)
        self.to_z = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.z_dim),
        )
