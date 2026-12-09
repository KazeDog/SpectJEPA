"""Raw peak encoding, equivariant PaiNN, and structure-conditioned spectrum decoding."""
import math
import torch
from torch import nn
from torch.nn import functional as F

STRUCTURES = {"molecule", "geometry"}
CONDITION_DIM = 16


def select_peak_view(data, local_mask, max_peaks):
    """Cap a peak view without using hidden values to select or rank peaks."""
    valid = data["valid"]
    mask = torch.zeros_like(valid) if local_mask is None else local_mask & valid
    if max_peaks is not None and valid.size(1) > max_peaks:
        indices, keeps = [], []
        for row in range(len(valid)):
            hidden = (valid[row] & mask[row]).nonzero().flatten()
            visible_ids = (valid[row] & ~mask[row]).nonzero().flatten()
            n = min(max_peaks, int(valid[row].sum()))
            hidden_n = min(len(hidden), max(1, round(n * len(hidden) / max(1, int(valid[row].sum()))))) if len(hidden) else 0
            hidden_n = min(hidden_n, n - 1) if len(visible_ids) else n
            visible_n = min(len(visible_ids), n - hidden_n)
            visible_ids = visible_ids[torch.argsort(data["mz"][row, visible_ids], stable=True)]
            order = torch.argsort(data["intensity"][row, visible_ids], descending=True, stable=True)[:visible_n]
            chosen = torch.cat([visible_ids[order], hidden[:hidden_n]])
            count = len(chosen)
            indices.append(F.pad(chosen, (0, max_peaks - count)))
            keeps.append(torch.arange(max_peaks, device=valid.device) < count)
        ids = torch.stack(indices)
        data = {**data, "mz": data["mz"].gather(1, ids), "intensity": data["intensity"].gather(1, ids)}
        valid = torch.stack(keeps)
        mask = mask.gather(1, ids) & valid
    return data, valid, mask


def stable_geometry_norm(x, norm):
    """Same LayerNorm/weights/epsilon, with FP64 variance and backward arithmetic.

    Late PaiNN scalar messages can exceed 1e20 while remaining finite in FP32.
    FP32 LayerNorm variance then overflows. Keep only this small reduction in
    FP64; return FP32 tokens and retain the original parameter/state layout.
    """
    with torch.autocast(x.device.type, enabled=False):
        return F.layer_norm(x.double(), norm.normalized_shape, norm.weight.double(),
                            norm.bias.double(), norm.eps).to(x.dtype)


def geometry_rms(x, dimensions):
    """Per-atom RMS; vector dimensions are reduced together for equivariance.

    FP64 reduction also handles large finite inputs during migration/replay.
    No clipping, detached statistics, or replacement of nonfinite inputs.
    """
    with torch.autocast(x.device.type, enabled=False):
        value = x.double()
        return (value * (value.square().mean(dimensions, keepdim=True) + 1e-8).rsqrt()).to(x.dtype)


class PeakEncoder(nn.Module):
    def __init__(self, spec, width, latent, layers, heads, dropout):
        super().__init__()
        from .model import transformer
        self.scale = spec.get("mz_scale", 1000.)
        self.max_peaks = spec.get("max_peaks")
        if self.max_peaks is not None and self.max_peaks < 2:
            raise ValueError("Peak encoder cap must retain at least two tokens")
        if self.scale <= 0:
            raise ValueError("m/z scale must be positive")
        self.features = nn.Linear(27, width)
        self.conditions = nn.Linear(CONDITION_DIM, width)
        self.mask = nn.Parameter(torch.randn(width) * .02)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.blocks = transformer(width, heads, layers, dropout)
        self.project = nn.Linear(width, latent)

    def forward(self, data, local_mask=None):
        from .model import Encoding
        data, valid, mask = select_peak_view(data, local_mask, self.max_peaks)
        visible = valid & ~mask
        mz = data["mz"].masked_fill(~visible, 0) / self.scale
        intensity = data["intensity"].masked_fill(~visible, 0).clamp_min(0)
        intensity = (intensity / intensity.amax(1, keepdim=True).clamp_min(1e-8)).sqrt()
        # No positional/rank embedding: sorting or masked peak rank is not a side channel.
        loss = ((data["conditions"][:, :1] * (1000. / self.scale) - mz) * data["conditions"][:, 1:2]).masked_fill(~visible, 0)
        base = torch.stack([mz, intensity, loss], -1)
        phase = base[..., [0, 2], None] * (2. ** torch.arange(6, device=mz.device)) * math.pi
        features = torch.cat([base, phase.sin().flatten(-2), phase.cos().flatten(-2)], -1)
        x = torch.where(mask[..., None], self.mask, self.features(features))
        cls = self.cls + self.conditions(data["conditions"])[:, None]
        x = self.blocks(torch.cat([cls, x], 1), src_key_padding_mask=~F.pad(valid, (1, 0), value=True))
        return Encoding(x[:, 1:], valid, self.project(x[:, 0]))


class PaiNNLayer(nn.Module):
    def __init__(self, width, radial, stability="legacy"):
        super().__init__()
        if stability not in {"legacy", "rms_v1"}:
            raise ValueError(f"Unknown geometry stability version: {stability}")
        self.stability = stability
        self.context = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3 * width))
        self.filter = nn.Linear(radial, 3 * width)
        self.vector = nn.Linear(width, 2 * width, bias=False)
        self.mix = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 3 * width))

    def forward(self, q, mu, radial, cutoff, unit):
        messages = self.context(q)[:, None] * (self.filter(radial) * cutoff[..., None])
        dq, dr, dm = messages.chunk(3, -1)
        q = q + dq.sum(2)
        mu = mu + (dr[..., None, :] * unit[..., None] + dm[..., None, :] * mu[:, None]).sum(2)
        if self.stability == "rms_v1":
            q, mu = geometry_rms(q, (-1,)), geometry_rms(mu, (-2, -1))
        v, w = self.vector(mu).chunk(2, -1)
        norm = (v.square().sum(-2) + 1e-8).sqrt()
        dq, dm, dv = self.mix(torch.cat([q, norm], -1)).chunk(3, -1)
        q, mu = q + dq + dv * (v * w).sum(-2), mu + dm[..., None, :] * w
        if self.stability == "rms_v1":
            q, mu = geometry_rms(q, (-1,)), geometry_rms(mu, (-2, -1))
        return q, mu


class PaiNNEncoder(nn.Module):
    """Scalar/vector message passing; masked atoms have neither attributes nor edges.

    Atom count stays visible, but every distance/direction involving a masked atom
    is removed. Scalar tokens and pooled embeddings are rotation invariant.
    """
    def __init__(self, spec, width, latent, layers):
        super().__init__()
        self.cutoff, self.radial = spec.get("cutoff", 5.), spec.get("radial", 20)
        if self.cutoff <= 0 or self.radial < 2:
            raise ValueError("PaiNN needs a positive cutoff and at least two radial functions")
        self.embedding = nn.Embedding(119, width, padding_idx=0)
        self.mask = nn.Parameter(torch.randn(width) * .02)
        self.stability = spec.get("stability", "legacy")
        self.layers = nn.ModuleList([PaiNNLayer(width, self.radial, self.stability) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.project = nn.Linear(width, latent)

    def forward(self, data, local_mask=None):
        from .model import Encoding
        valid = data["valid"]
        mask = torch.zeros_like(valid) if local_mask is None else local_mask & valid
        visible = valid & ~mask
        # Disable autocast for distances/vector norms; stable under FP16 training.
        with torch.autocast(valid.device.type, enabled=False):
            xyz = data["positions"].float().masked_fill(~visible[..., None], 0)
            delta = xyz[:, :, None] - xyz[:, None, :]
            distance = (delta.square().sum(-1) + 1e-8).sqrt()
            edges = visible[:, :, None] & visible[:, None, :] & ~torch.eye(valid.size(1), device=valid.device, dtype=torch.bool)[None]
            edges &= distance < self.cutoff
            unit = delta / distance[..., None]
            centers = torch.linspace(0, self.cutoff, self.radial, device=xyz.device)
            radial = torch.exp(-((distance[..., None] - centers) * self.radial / self.cutoff).square())
            cutoff = .5 * (1 + torch.cos(math.pi * distance / self.cutoff)) * edges
            q = torch.where(mask[..., None], self.mask, self.embedding(data["atomic_numbers"].masked_fill(~visible, 0)))
            if self.stability == "rms_v1":
                q = geometry_rms(q, (-1,))
            mu = q.new_zeros(*q.shape[:2], 3, q.size(-1))
            for layer in self.layers:
                q, mu = layer(q, mu, radial, cutoff, unit)
            q = stable_geometry_norm(q, self.norm).masked_fill(~valid[..., None], 0)
            pooled = q.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
            return Encoding(q, valid, self.project(pooled))


class SpectrumDecoder(nn.Module):
    def __init__(self, latent, spec):
        super().__init__()
        self.shape = tuple(spec["shape"])
        if len(self.shape) not in {1, 2} or min(self.shape) < 1:
            raise ValueError("Decoder requires a positive 1D/2D output shape")
        self.condition = nn.Linear(CONDITION_DIM, latent)
        if len(self.shape) == 1:
            self.net = nn.Sequential(nn.Linear(latent, latent), nn.GELU(), nn.Linear(latent, self.shape[0]))
        else:
            self.net = nn.Sequential(nn.Linear(latent, 32 * 16 * 16), nn.GELU())
            self.image = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, latent, conditions):
        x = self.net(latent + self.condition(conditions))
        if len(self.shape) == 2:
            x = self.image(x.reshape(-1, 32, 16, 16))
            x = F.interpolate(x, size=self.shape, mode="bilinear", align_corners=False)[:, 0]
        return F.softplus(x).unsqueeze(1)
