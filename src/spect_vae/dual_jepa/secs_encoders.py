"""SECS CNN/ResNet/MLP backbones adapted to raw-mask, online JEPA.

Architecture provenance and intentional normalization/readout adaptations are in
docs/JEPA_PAPER_ENCODERS.md. No pretrained SECS parameters are loaded.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@contextmanager
def _restore_module_modes(modes):
    """Recomputation must retain clean eval-with-grad, even after A uses train."""
    previous = [(module, module.training) for module, _ in modes]
    try:
        for module, training in modes:
            module.training = training
        yield
    finally:
        for module, training in previous:
            module.training = training


def spectral_view(raw, mask, normalization):
    """Normalize visible raw values only; even a fully hidden view stays finite."""
    mask = torch.zeros_like(raw, dtype=torch.bool) if mask is None else mask.bool()
    if mask.shape != raw.shape:
        raise ValueError("Local spectrum mask must match the raw spectrum")
    x = raw.masked_fill(mask, 0)
    dims = tuple(range(1, raw.ndim))
    if normalization == "minmax":
        low = raw.masked_fill(mask, float("inf")).amin(dims, keepdim=True)
        high = raw.masked_fill(mask, -float("inf")).amax(dims, keepdim=True)
        low = torch.where(torch.isfinite(low), low, 0)
        high = torch.where(torch.isfinite(high), high, 0)
        x = ((x - low) / (high - low).clamp_min(1e-8)).masked_fill(mask, 0)
    elif normalization == "max":
        x = x / x.abs().amax(dims, keepdim=True).clamp_min(1e-8)
    elif normalization != "none":
        raise ValueError(f"Unknown spectral normalization: {normalization}")
    return x, mask.to(x.dtype)


def coordinates(n, width, device, dtype):
    # Unlike the legacy Transformer helper, CNN channels need not divide four.
    p = torch.arange(n, device=device).float()[:, None]
    freq = torch.exp(torch.arange(0, width, 2, device=device).float()
                     * (-math.log(10000) / width))
    out = torch.zeros(n, width, device=device)
    out[:, 0::2] = torch.sin(p * freq)
    out[:, 1::2] = torch.cos(p * freq[:width // 2])
    return out.to(dtype)


class ResidualBottleneck(nn.Module):
    """SECS expansion-four bottleneck with squeeze-and-excitation."""
    def __init__(self, dimension, source, target, stride, dropout):
        super().__init__()
        conv = nn.Conv1d if dimension == 1 else nn.Conv2d
        pool = nn.AdaptiveAvgPool1d if dimension == 1 else nn.AdaptiveAvgPool2d
        mid = target // 4
        self.body = nn.Sequential(
            conv(source, mid, 1, bias=False), nn.GroupNorm(1, mid), nn.SiLU(),
            conv(mid, mid, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(1, mid), nn.SiLU(), nn.Dropout(dropout),
            conv(mid, target, 1, bias=False), nn.GroupNorm(1, target))
        se = max(1, target // 16)
        self.se = nn.Sequential(pool(1), conv(target, se, 1), nn.SiLU(),
                                conv(se, target, 1), nn.Sigmoid())
        self.skip = (nn.Sequential(conv(source, target, 1, stride=stride, bias=False),
                                   nn.GroupNorm(1, target))
                     if source != target or stride != 1 else nn.Identity())

    def forward(self, x):
        y = self.body(x)
        return F.silu(self.skip(x) + y * self.se(y))


class SECSEncoder(nn.Module):
    """Physical-axis local tokens and a whole-modality global representation.

CNN inputs contain an explicit second mask channel. GroupNorm/LayerNorm make
single-record, sparse-modality batches independent of other samples and EMA
running statistics. Native SECS output sigmoid is omitted for JEPA/SIGReg.
"""
    def __init__(self, name, spec, latent, settings):
        super().__init__()
        self.name, self.spec = name, spec
        self.kind = settings["kind"]
        self.activation_checkpointing = settings.get("activation_checkpointing", False)
        self.token_width = settings["width"]
        dropout = settings["dropout"]
        native = settings["native_latent"]
        if self.kind == "secs_ir":
            channels = settings["ir_channels"]
            length = spec.get("size", 1600)
            modules, source = [], 2
            for target, kernel, pool, stride in zip(channels[:3], [10, 5, 5], [5, 3, 2], [5, 2, 1]):
                modules.extend([nn.Conv1d(source, target, kernel), nn.GroupNorm(1, target),
                                nn.ReLU(), nn.AvgPool1d(pool, stride)])
                length = (length - kernel + 1 - pool) // stride + 1
                source = target
            modules.append(nn.Conv1d(source, channels[3], 4))
            length -= 3
            if length < 1:
                raise ValueError("SECS IR input is shorter than its convolution receptive field")
            self.body = nn.Sequential(*modules)
            hidden = settings["ir_hidden"]
            self.head = nn.Sequential(nn.Linear(channels[-1] * length, hidden),
                                      nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, native))
        elif self.kind in {"secs_h_nmr", "secs_hsqc"}:
            dimension = 1 if name == "h_nmr" else 2
            conv = nn.Conv1d if dimension == 1 else nn.Conv2d
            pool = nn.MaxPool1d if dimension == 1 else nn.MaxPool2d
            channels, blocks = settings["channels"], settings["blocks"]
            self.stem = nn.Sequential(conv(2, channels[0], 7, stride=2, padding=3, bias=False),
                                      nn.GroupNorm(1, channels[0]), nn.SiLU(),
                                      pool(3, stride=2, padding=1))
            # Explicit built stages, avoiding the reference's unused zero/final list entry.
            strides = [2] * len(blocks) if dimension == 1 else [1] + [2] * (len(blocks) - 1)
            self.stages = nn.ModuleList()
            for source, target, count, stride in zip(channels[:-1], channels[1:], blocks, strides):
                self.stages.append(nn.Sequential(
                    ResidualBottleneck(dimension, source, target, stride, dropout),
                    *[ResidualBottleneck(dimension, target, target, 1, dropout) for _ in range(count - 1)]))
            self.attention = nn.MultiheadAttention(channels[-1], settings["heads"],
                                                   dropout=dropout, batch_first=True)
            self.attention_norm = nn.LayerNorm(channels[-1])
            self.head = nn.Sequential(
                nn.Linear(channels[-1], 2 * channels[-1]), nn.LayerNorm(2 * channels[-1]),
                nn.SiLU(), nn.Dropout(2 * dropout), nn.Linear(2 * channels[-1], 2 * native),
                nn.LayerNorm(2 * native), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * native, native))
        elif self.kind == "secs_c_nmr":
            self.input_bins = settings["input_bins"]
            self.input_norm = nn.LayerNorm(self.input_bins)
            self.first = nn.Linear(self.input_bins, self.token_width)
            self.mask_first = nn.Linear(self.input_bins, self.token_width, bias=False)
            self.last = nn.Linear(self.token_width, native)
        else:
            raise ValueError(f"Unknown SECS encoder: {self.kind}")
        self.project = nn.Sequential(nn.LayerNorm(native), nn.Linear(native, latent))

    def _run(self, module, x):
        if not self.activation_checkpointing or not torch.is_grad_enabled():
            return module(x)
        modes = [(child, child.training) for child in module.modules()]
        return checkpoint(module, x, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), _restore_module_modes(modes)))

    def forward(self, data, local_mask=None):
        from .model import Encoding
        raw = data["values"]
        x, mask = spectral_view(raw, local_mask, self.spec.get("normalization", "max"))
        if self.kind == "secs_c_nmr":
            # Fixed-axis max pooling preserves sparse carbon peaks. Masking occurs
            # BEFORE this resampling, so hidden values cannot enter pooled bins.
            x = F.adaptive_max_pool1d(x, self.input_bins).squeeze(1)
            x = self.input_norm(x)
            mask = F.adaptive_max_pool1d(mask, self.input_bins).squeeze(1)
            n = min(self.spec.get("tokens", 128), self.input_bins)
            if self.input_bins % n:
                raise ValueError("C-NMR local token count must divide the fixed MLP input bins")
            k = self.input_bins // n
            # Each token is a physical interval's contribution to the first MLP
            # layer; hidden-channel indices are never mislabelled as positions.
            tokens = (torch.einsum("bni,oni->bno", x.reshape(-1, n, k),
                                  self.first.weight.reshape(self.token_width, n, k))
                      + torch.einsum("bni,oni->bno", mask.reshape(-1, n, k),
                                     self.mask_first.weight.reshape(self.token_width, n, k))
                      + self.first.bias[None, None] / n)
            global_latent = self.last(F.leaky_relu(tokens.sum(1), .01))
            tokens = F.leaky_relu(tokens, .01)
            tokens = tokens + coordinates(n, self.token_width, x.device, tokens.dtype)
        else:
            x = torch.cat([x, mask], 1)
            if self.kind == "secs_ir":
                x = self._run(self.body, x)
                global_latent = self.head(x.flatten(1))
            else:
                x = self._run(self.stem, x)
                for stage in self.stages:
                    x = self._run(stage, x)
                shape = x.shape
                spatial = x.flatten(2).transpose(1, 2)
                attention, _ = self.attention(spatial, spatial, spatial, need_weights=False)
                spatial = self.attention_norm(spatial + attention)
                x = spatial.transpose(1, 2).reshape(shape)
                global_latent = self.head(spatial.mean(1))
            if self.name == "hsqc":
                grid = self.spec.get("token_grid", 16)
                x = F.adaptive_avg_pool2d(x, (grid, grid))
                d = x.size(1)
                row = coordinates(grid, d // 2, x.device, x.dtype)[:, None].expand(-1, grid, -1)
                col = coordinates(grid, d - d // 2, x.device, x.dtype)[None].expand(grid, -1, -1)
                tokens = x.flatten(2).transpose(1, 2) + torch.cat([row, col], -1).reshape(grid * grid, d)
            else:
                n = min(self.spec.get("tokens", 128), x.size(-1))
                tokens = F.adaptive_avg_pool1d(x, n).transpose(1, 2)
                tokens = tokens + coordinates(n, self.token_width, x.device, x.dtype)
        valid = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        return Encoding(tokens, valid, self.project(global_latent))
