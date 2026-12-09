"""DreaMS-capacity peak encoder, adapted for raw masks and whole-spectrum JEPA.

Architecture source: dreams/models/{dreams,layers} at DreaMS commit
dbec3a0b514a99e5056cfccde4559fda8cfe8129 (MIT; docs/licenses/DreaMS_MIT.txt).
No external model weights or DreaMS reconstruction head are used.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .extensions import CONDITION_DIM, select_peak_view


class MassFourierFeatures(nn.Module):
    """DreaMS lin_float_int frequencies in absolute m/z units, not peak rank."""
    def __init__(self, minimum, maximum):
        super().__init__()
        if not 0 < minimum < 1 or maximum <= 2:
            raise ValueError("Fourier limits require 0 < minimum < 1 and maximum > 2")
        frequencies = [1 / (minimum * i) for i in range(2, math.ceil(1 / minimum), 2)]
        frequencies += [1 / i for i in range(2, math.ceil(maximum))]
        self.register_buffer("frequencies", torch.tensor(frequencies))

    def forward(self, mz):
        # Keep high-frequency phase arithmetic in FP32 under mixed precision.
        with torch.autocast(mz.device.type, enabled=False):
            phase = 2 * math.pi * mz.float()[..., None] * self.frequencies.float()
            return torch.cat([phase.cos(), phase.sin()], -1)


class DreaMSAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.width, self.heads, self.dropout = width, heads, dropout
        self.weights = nn.Parameter(torch.empty(4 * width, width))
        nn.init.normal_(self.weights, std=math.sqrt(2 / (5 * width)))

    def forward(self, x, valid, pair_bias):
        batch, length, width = x.shape
        qkv = F.linear(x, self.weights[:3 * width]).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Correctly exclude padding keys; a locally masked valid peak remains a token.
        bias = pair_bias[:, None].to(q.dtype).masked_fill(~valid[:, None, None, :], -float("inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                             dropout_p=self.dropout if self.training else 0.)
        return F.linear(out.transpose(1, 2).reshape(batch, length, width), self.weights[3 * width:])


class DreaMSLayer(nn.Module):
    def __init__(self, width, heads, ffn_dim, dropout):
        super().__init__()
        self.attention = DreaMSAttention(width, heads, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ffn_dim, bias=False), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, width, bias=False))
        for module in self.ffn:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=math.sqrt(2 / (width + ffn_dim)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, pair_bias):
        x = x + self.dropout(self.attention(self.norm1(x), valid, pair_bias))
        return x + self.dropout(self.ffn(self.norm2(x)))


class DreaMSPeakEncoder(nn.Module):
    """Fourier MLP + peak MLP + bias-free pre-norm DreaMS Transformer.

    JEPA adaptations: explicit local mask token; condition-aware CLS; 512-D
    projection. Hidden m/z cannot enter Fourier features or pairwise attention.
    Existing raw-peak cap and visible-only intensity normalization are retained.
    """
    def __init__(self, spec, latent, settings):
        super().__init__()
        width, heads = settings["width"], settings["heads"]
        dropout = settings["dropout"]
        self.scale, self.max_peaks = spec.get("mz_scale", 1000.), spec.get("max_peaks")
        if self.scale <= 0 or (self.max_peaks is not None and self.max_peaks < 2):
            raise ValueError("Peak encoder requires positive m/z scale and cap >= 2")
        fourier_dim, peak_dim = settings["fourier_dim"], settings["peak_dim"]
        if width != fourier_dim + peak_dim or min(fourier_dim, peak_dim) <= 0:
            raise ValueError("DreaMS width must equal positive fourier_dim + peak_dim")
        self.fourier_bias_mode = settings.get("fourier_bias_mode", "legacy_sum")
        if self.fourier_bias_mode not in ("legacy_sum", "mean_v1"):
            raise ValueError("DreaMS fourier_bias_mode must be legacy_sum or mean_v1")
        self.fourier_dim = fourier_dim
        depth, hidden = settings["fourier_depth"], settings["fourier_hidden"]
        if depth < 1 or hidden < 1:
            raise ValueError("Fourier MLP depth and hidden width must be positive")
        self.fourier = MassFourierFeatures(settings["fourier_minimum"], settings["fourier_maximum"])
        dimensions = [2 * self.fourier.frequencies.numel()] + [hidden] * (depth - 1) + [fourier_dim]
        modules = []
        for i, (in_dim, out_dim) in enumerate(zip(dimensions, dimensions[1:])):
            modules.append(nn.Linear(in_dim, out_dim))
            if i < depth - 1:
                modules.append(nn.Dropout(dropout))
            modules.append(nn.ReLU())
        self.fourier_mlp = nn.Sequential(*modules)
        self.peak_mlp = nn.Sequential(nn.Linear(2, peak_dim), nn.ReLU())
        self.conditions = nn.Linear(CONDITION_DIM, width)
        self.mask = nn.Parameter(torch.randn(width) * .02)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DreaMSLayer(width, heads, settings["ffn_dim"], dropout)
                                     for _ in range(settings["layers"])])
        self.norm = nn.LayerNorm(width)
        self.project = nn.Linear(width, latent)

    def forward(self, data, local_mask=None):
        from .model import Encoding
        data, valid, mask = select_peak_view(data, local_mask, self.max_peaks)
        visible = valid & ~mask
        mz = data["mz"].masked_fill(~visible, 0)
        intensity = data["intensity"].masked_fill(~visible, 0).clamp_min(0)
        intensity = (intensity / intensity.amax(1, keepdim=True).clamp_min(1e-8)).sqrt()
        fourier = self.fourier_mlp(self.fourier(mz)).masked_fill(~visible[..., None], 0)
        peak = self.peak_mlp(torch.stack([mz / self.scale, intensity], -1))
        x = torch.where(mask[..., None], self.mask, torch.cat([peak, fourier], -1))
        x = x.masked_fill(~valid[..., None], 0)
        cls = self.cls + self.conditions(data["conditions"])[:, None]
        x = self.input_dropout(torch.cat([cls, x], 1))
        all_valid = F.pad(valid, (1, 0), value=True)
        # Preserve historical checkpoints' unscaled sum by default. Their added
        # zero-score CLS can dominate keys when 980 nonnegative Fourier features
        # are summed. The explicit JEPA mean_v1 adaptation reduces this bias scale
        # without changing parameters or revealing masked m/z values.
        # Compute the separable difference without a B x N x N x 980 tensor.
        mass_score = F.pad(fourier.sum(-1), (1, 0))
        if self.fourier_bias_mode == "mean_v1":
            mass_score = mass_score / self.fourier_dim
        pair_bias = mass_score[:, :, None] - mass_score[:, None, :]
        for block in self.blocks:
            x = block(x, all_valid, pair_bias)
        x = self.norm(x)
        return Encoding(x[:, 1:].masked_fill(~valid[..., None], 0), valid, self.project(x[:, 0]))
