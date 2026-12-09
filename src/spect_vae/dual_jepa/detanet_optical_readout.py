"""Atomwise UV--Vis scalar readout on 3D atom tokens with 512->128 feature bridge."""
from __future__ import annotations

import torch
from torch import nn

FORMAT = "uv_atomwise_readout_v1"
HIDDEN_FEATURES = 128
UV_BINS = 240


def _init_linear(layer):
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


class LearnableSwish(nn.Module):
    def __init__(self, num_features=HIDDEN_FEATURES):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.full((num_features,), 1.702))

    def forward(self, x):
        return x * self.alpha * torch.sigmoid(self.beta * x)


class AtomwiseUVMLP(nn.Module):
    def __init__(self):
        super().__init__()
        first = nn.Linear(HIDDEN_FEATURES, HIDDEN_FEATURES, bias=True)
        _init_linear(first)
        last = nn.Linear(HIDDEN_FEATURES, UV_BINS, bias=True)
        _init_linear(last)
        self.mlp = nn.Sequential(first, LearnableSwish(HIDDEN_FEATURES), nn.Dropout(p=0.0), last)

    def forward(self, x):
        return self.mlp(x)


class DetaNetUVReadout(nn.Module):
    """Project native 3D atom tokens, apply atomwise MLP, and sum over valid atoms."""

    def __init__(self, input_dim=512):
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("UV readout input_dim must be a positive integer")
        self.input_dim = input_dim
        self.bins = UV_BINS
        if input_dim == HIDDEN_FEATURES:
            self.input_adapter = nn.Identity()
        else:
            self.input_adapter = nn.Linear(input_dim, HIDDEN_FEATURES, bias=True)
            _init_linear(self.input_adapter)
        self.sout = AtomwiseUVMLP()

    def forward(self, atom_tokens, valid):
        if not isinstance(atom_tokens, torch.Tensor) or not atom_tokens.is_floating_point():
            raise ValueError("UV atom_tokens must be a floating tensor")
        if atom_tokens.ndim != 3 or atom_tokens.shape[-1] != self.input_dim:
            raise ValueError("UV atom_tokens must have shape [B, N, input_dim]")
        if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.shape != atom_tokens.shape[:2]:
            raise ValueError("UV valid mask must match [B, N]")
        safe = torch.where(valid[..., None], atom_tokens, torch.zeros_like(atom_tokens))
        atom_out = self.sout(self.input_adapter(safe))
        return torch.where(valid[..., None], atom_out, torch.zeros_like(atom_out)).sum(dim=1)

    def metadata(self):
        return {"format": FORMAT, "input_dim": self.input_dim, "hidden_dim": HIDDEN_FEATURES, "bins": self.bins}
