"""MassFormer NEIMS prediction head adapted to JEPA CLS and known MS conditions.

Derived from Roestlab/massformer, commit 8eeb29b6defbc445f0e00816d122291ba471444d,
src/massformer/model.py. Copyright 2021 Adamo Young, University of Toronto.
BSD-2-Clause notice: docs/provenance/massformer_head/LICENSE.
No upstream pretrained weights or MassFormer runtime dependencies are required.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .extensions import CONDITION_DIM


class SingletonBatchNorm1d(nn.BatchNorm1d):
    """Official BatchNorm for B>=2; use saved statistics for a singleton tail.

    No fabricated duplicate samples or update of running statistics at B=1.
    Production NIST four-rank tail sizes are 11/11/11/12, so no fallback is used.
    """
    def forward(self, x):
        if self.training and len(x) == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0., self.eps)
        return super().forward(x)


class NeimsBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        bottleneck = int(round(.5 * width))
        self.in_batch_norm = SingletonBatchNorm1d(width)
        self.in_activation = nn.LeakyReLU()
        self.in_linear = nn.Linear(width, bottleneck)
        self.out_batch_norm = SingletonBatchNorm1d(bottleneck)
        self.out_linear = nn.Linear(bottleneck, width)
        self.out_activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.in_batch_norm(x)
        h = self.in_activation(h)
        h = self.dropout(h)
        h = self.in_linear(h)
        h = self.out_batch_norm(h)
        return self.out_linear(self.out_activation(h))


def reverse_prediction(raw, precursor_index, offset=0):
    bins = raw.shape[1]
    stop = (precursor_index + offset + 1).clamp_max(bins)
    shifts = -(bins - stop)
    indices = torch.arange(bins, device=raw.device)[None].expand(len(raw), -1)
    return raw.flip(1).gather(1, (indices - shifts[:, None]) % bins)


def mask_prediction_by_mass(raw, precursor_index, offset=0):
    keep = torch.arange(raw.shape[1], device=raw.device)[None] <= precursor_index[:, None] + offset
    return raw * keep.to(raw.dtype)


class MassFormerSpectrumDecoder(nn.Module):
    """Random NEIMS head; metadata concatenation, bidirectional gate, mass mask.

    Input metadata keeps JEPA's declared 16-D representation (including availability
    flags), not MassFormer's 5-D layout. Precursor index follows the shared round/sum
    grid, including clamping as in the existing fixed-split MassFormer integration.
    Output normalization is explicit; the head-only experiment retains unnormalized
    sqrt-intensity predictions and the existing MSE+cosine objective.
    """
    def __init__(self, latent, spec):
        super().__init__()
        self.shape = tuple(spec["shape"])
        if len(self.shape) != 1 or self.shape[0] < 2 or len(spec["axis"]) != 2:
            raise ValueError("MassFormer head requires a 1D increasing MS grid")
        self.start, self.stop = map(float, spec["axis"])
        if self.start != 0 or not math.isfinite(self.stop) or self.stop <= self.start or spec.get("unit") != "m/z":
            raise ValueError("MassFormer head requires a zero-origin m/z grid")
        settings = spec.get("decoder", {})
        width, layers = settings.get("width", 1000), settings.get("layers", 4)
        dropout = settings.get("dropout", .4)
        self.offset = settings.get("precursor_offset", 0)
        self.output_normalization = settings.get("output_normalization", "none")
        if (type(width) is not int or width < 2 or type(layers) is not int or layers < 1
                or not 0 <= dropout < 1 or type(self.offset) is not int or self.offset < 0
                or self.output_normalization not in {"none", "l1", "l2"}):
            raise ValueError("Invalid MassFormer decoder settings")
        self.ff_layers = nn.ModuleList([nn.Linear(latent + CONDITION_DIM, width)]
                                     + [NeimsBlock(width, dropout) for _ in range(layers)])
        bins = self.shape[0]
        self.forw_out_layer = nn.Linear(width, bins)
        self.rev_out_layer = nn.Linear(width, bins)
        self.out_gate = nn.Sequential(nn.Linear(width, bins), nn.Sigmoid())

    def precursor_indices(self, conditions):
        if (conditions.ndim != 2 or conditions.shape[1] != CONDITION_DIM
                or not bool(torch.isfinite(conditions).all())
                or not bool((conditions[:, 1] == 1).all())
                or not bool((conditions[:, 0] > 0).all())):
            raise ValueError("MassFormer head requires finite known positive precursor m/z for every row")
        mz = conditions[:, 0].float() * 1000.
        step = (self.stop - self.start) / (self.shape[0] - 1)
        return ((mz - self.start) / step).round().long().clamp(0, self.shape[0] - 1)

    def forward(self, latent, conditions):
        indices = self.precursor_indices(conditions)
        h = self.ff_layers[0](torch.cat([latent, conditions.to(latent.dtype)], dim=1))
        for block in self.ff_layers[1:]:
            h = h + block(h)
        forward = self.forw_out_layer(h)
        reverse = reverse_prediction(self.rev_out_layer(h), indices, self.offset)
        gate = self.out_gate(h)
        output = F.relu(mask_prediction_by_mass(forward * gate + reverse * (1 - gate), indices, self.offset))
        if self.output_normalization != "none":
            output = F.normalize(output, p=1 if self.output_normalization == "l1" else 2, dim=1)
        return output[:, None]


def make_spectrum_decoder(name, latent, spec):
    from .extensions import SpectrumDecoder
    kind = spec.get("decoder", {}).get("kind", "mlp_v1")
    if kind == "mlp_v1":
        return SpectrumDecoder(latent, spec)
    if kind == "massformer_neims_v1" and name == "ms":
        return MassFormerSpectrumDecoder(latent, spec)
    raise ValueError(f"Unsupported decoder {kind} for modality {name}")
