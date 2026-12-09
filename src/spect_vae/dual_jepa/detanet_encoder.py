"""DetaNet's radial and tensor-product attention, adapted to online JEPA.

The interaction equations and electronic embedding follow Wei Hu's MIT-licensed
implementation, commit 4f92e643ab64651b91c4a1392cf389ddfd0d89f0:
https://github.com/WeiHuQLU/DetaNet/tree/4f92e643ab64651b91c4a1392cf389ddfd0d89f0/detanet_model/modules
Copyright (c) 2024 Wei Hu. The complete license accompanies detanet/embedding.py.

The JEPA adapter adds raw-input masks, explicit-size torch index_add aggregation,
device-safe buffers, and invariant scalar pooling/projection. No property heads
or trained parameters are imported. Every l=1..max_degree tensor is represented
by genuine O(3) irreducible representations and spherical harmonics via e3nn.
"""
from __future__ import annotations

import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F


def detanet_o3():
    """Load the author e3nn version under PyTorch's safe-load defaults.

    e3nn 0.4.4 ships tensor constants with built-in slice indices. A scoped
    allowlist permits that harmless type without altering torch.load globally
    or allowing arbitrary checkpoint pickles.
    """
    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
    return o3


class Swish(nn.Module):
    """Author learnable swish; the parameters are per invariant channel."""
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(width))
        self.beta = nn.Parameter(torch.full((width,), 1.702))

    def forward(self, x):
        return x * self.alpha * torch.sigmoid(self.beta * x)


def _linear(in_features, out_features, bias=True):
    module = nn.Linear(in_features, out_features, bias=bias)
    nn.init.xavier_uniform_(module.weight)
    if bias:
        nn.init.zeros_(module.bias)
    return module


class TrainableBessel(nn.Module):
    """Author trainable Bessel basis with a finite analytic zero-distance limit.

    The author initializes frequencies at 0..R-1 and denominators at two.
    Positive denominators use an inverse-softplus parameterization to prevent a
    learned zero from making a finite geometry view nonfinite. Parameter count
    and initial basis values are unchanged; this stabilization is an adapter.
    """
    def __init__(self, radial, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.alpha = nn.Parameter(torch.arange(radial, dtype=torch.float32)[None])
        initial = 2. + math.log(-math.expm1(-2.))
        self.beta = nn.Parameter(torch.full((1, radial), initial))

    def forward(self, distance):
        argument = distance[:, None] * self.alpha / self.cutoff
        return ((2. / self.cutoff) ** .5 * math.pi / self.cutoff * self.alpha
                * torch.sinc(argument) / F.softplus(self.beta).clamp_min(1e-8))


class RadialAttention(nn.Module):
    """Author radial multihead attention over channel heads for each edge."""
    def __init__(self, width, radial, heads):
        super().__init__()
        self.width, self.heads = width, heads
        self.lq = _linear(width, width)
        self.lk = _linear(width, width)
        self.lv = _linear(width, 2 * width)
        self.la = _linear(2 * width, 2 * width)
        self.lrbf = _linear(radial, width, bias=False)
        self.lkrbf = _linear(width, width, bias=False)
        self.lvrbf = _linear(width, 2 * width, bias=False)
        self.actq, self.actk = Swish(width), Swish(width)
        self.actv, self.acta = Swish(2 * width), Swish(2 * width)

    def forward(self, scalar, radial, index):
        source, target = index
        weights = self.lrbf(radial)
        query = self.actq(self.lq(scalar))[source]
        key = self.actk(self.lk(scalar))[target] * self.lkrbf(weights)
        value = self.actv(self.lv(scalar))[target] * self.lvrbf(weights)
        query = query.reshape(-1, self.heads, self.width // self.heads)
        key = key.reshape(-1, self.heads, self.width // self.heads)
        value = value.reshape(-1, self.heads, 2 * self.width // self.heads)
        attention = (query @ key.transpose(-1, -2) / (self.width // self.heads) ** .5).softmax(-1)
        return self.acta(self.la((attention @ value).reshape(-1, 2 * self.width)))


class TensorProductAttention(nn.Module):
    """Feature-wise higher-order tensor products drive invariant/tensor updates."""
    def __init__(self, width, irreps):
        super().__init__()
        o3 = detanet_o3()
        self.width = width
        self.lq = o3.Linear(irreps, irreps, internal_weights=True, shared_weights=True)
        self.lk = o3.Linear(irreps, irreps, internal_weights=True, shared_weights=True)
        self.lv = o3.Linear(irreps, irreps, internal_weights=True, shared_weights=True)
        self.ls = _linear(width, 2 * width)
        self.lvs = _linear(width, width)
        self.actlvs = Swish(width)
        scalar_irreps = o3.Irreps([(width, (0, 1))])
        self.tp1 = o3.TensorProduct(irreps, irreps, scalar_irreps,
                                   instructions=[(i, i, 0, 'uuu', False) for i in range(len(irreps))])
        self.tp2 = o3.TensorProduct(scalar_irreps, irreps, irreps,
                                   instructions=[(0, i, i, 'uuu', True) for i in range(len(irreps))])

    def forward(self, tensor, scalar):
        invariant = self.tp1(self.lq(tensor), self.lk(tensor))
        scalar_weight, tensor_weight = self.ls(invariant).softmax(-1).chunk(2, -1)
        return self.tp2(tensor_weight, self.lv(tensor)), scalar_weight * self.actlvs(self.lvs(scalar))


class DetaNetInteraction(nn.Module):
    """One author message-plus-update interaction block, including tensor attention."""
    def __init__(self, width, radial, heads, irreps, spherical_irreps, dropout):
        super().__init__()
        o3 = detanet_o3()
        self.width = width
        self.attention = RadialAttention(width, radial, heads)
        # Preserve author scalar x spherical-harmonics weighted tensor product.
        message_irreps, instructions = [], []
        for i, (_, irrep) in enumerate(spherical_irreps):
            for output in o3.Irrep('0e') * irrep:
                instructions.append((0, i, len(message_irreps), 'uvu', True))
                message_irreps.append((width, output))
        self.tp = o3.TensorProduct(o3.Irreps([(width, (0, 1))]), spherical_irreps,
                                  message_irreps, instructions=instructions,
                                  shared_weights=True, internal_weights=True)
        self.outt = o3.Linear(self.tp.irreps_out, irreps, internal_weights=True, shared_weights=True)
        self.outs = _linear(width, width)
        self.actu = Swish(width)
        self.update_attention = TensorProductAttention(width, irreps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, scalar, tensor, radial, spherical, index):
        tensor_input, scalar_message = self.attention(scalar, radial, index).chunk(2, -1)
        tensor_message = self.tp(tensor_input, spherical)
        # Explicit node count includes isolated and masked atoms, unlike upstream
        # scatter's inferred size. Plain torch supports CPU/CUDA and sparse DDP.
        scalar_sum = scalar.new_zeros(scalar.shape).index_add(0, index[1], scalar_message)
        tensor_sum = tensor.new_zeros(tensor.shape).index_add(0, index[1], tensor_message)
        scalar = scalar + self.dropout(self.actu(self.outs(scalar_sum)))
        tensor = tensor + self.outt(tensor_sum)
        tensor_update, scalar_update = self.update_attention(tensor, scalar)
        return scalar + self.dropout(scalar_update), tensor + tensor_update


class DetaNetEncoder(nn.Module):
    """O(3)-equivariant DetaNet core with invariant scalar-token JEPA outputs.

    A hidden atom retains only a learned mask token: its element, coordinate,
    incident distances, directions and neighbor selection are all unavailable.
    Padding never participates in edges or the pooled representation. Atom count
    remains declared visible, matching the existing geometry mask contract.
    """
    def __init__(self, spec, latent, settings):
        super().__init__()
        try:
            o3 = detanet_o3()
        except ImportError as exc:
            raise ImportError('DetaNet requires the declared e3nn dependency in the spect environment') from exc
        from .detanet.embedding import Embedding
        self.width = settings.get('width', 128)
        self.depth = settings.get('layers', 3)
        self.heads = settings.get('heads', 8)
        self.max_degree = settings.get('max_degree', 3)
        self.radial = settings.get('radial', 32)
        self.cutoff = settings.get('cutoff', spec.get('cutoff', 5.))
        self.max_atomic_number = settings.get('max_atomic_number', 9)
        self.electronic_extension = settings.get('electronic_extension')
        dropout = settings.get('dropout', 0.)
        for name in ['width', 'depth', 'heads', 'max_degree', 'radial', 'max_atomic_number']:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'DetaNet {name} must be a positive integer')
        supported_elements = (self.electronic_extension is None and 1 <= self.max_atomic_number <= 36
                              or self.electronic_extension == 'iodine_53_v1' and self.max_atomic_number == 53)
        if self.width % self.heads or not 1 <= self.max_degree <= 3 or not supported_elements:
            raise ValueError('DetaNet requires divisible heads, degree 1..3, and supported electronic elements')
        if not math.isfinite(self.cutoff) or self.cutoff <= 0 or not 0 <= dropout < 1:
            raise ValueError('DetaNet requires positive finite cutoff and dropout in [0,1)')
        self.irreps = o3.Irreps((self.width, (degree, (-1) ** degree))
                                for degree in range(1, self.max_degree + 1))
        self.spherical_irreps = o3.Irreps.spherical_harmonics(self.max_degree, p=-1)[1:]
        self.embedding = Embedding(self.width, 'swish', self.max_atomic_number, device=torch.device('cpu'),
                                   extension=self.electronic_extension)
        self.basis = TrainableBessel(self.radial, self.cutoff)
        self.mask = nn.Parameter(torch.randn(self.width) * .02)
        with warnings.catch_warnings():
            # The author's e3nn 0.4.4 FX modules emit this known annotation
            # warning on PyTorch 2.8. Suppress only that exact constructor
            # warning, leaving numerical/runtime warnings visible.
            warnings.filterwarnings('ignore', category=UserWarning,
                                    message="The TorchScript type system doesn't support instance-level annotations.*",
                                    module=r'torch\.jit\._check')
            self.blocks = nn.ModuleList([DetaNetInteraction(self.width, self.radial, self.heads,
                                                           self.irreps, self.spherical_irreps, dropout)
                                         for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.width)
        self.project = nn.Linear(self.width, latent)

    def forward(self, data, local_mask=None):
        o3 = detanet_o3()
        from .model import Encoding
        valid = data['valid']
        mask = torch.zeros_like(valid) if local_mask is None else local_mask & valid
        visible = valid & ~mask
        atomic_numbers = data['atomic_numbers'].masked_fill(~visible, 0)
        if ((atomic_numbers < 0) | (atomic_numbers > self.max_atomic_number)).any():
            raise ValueError(f'Visible DetaNet atomic number outside 0..{self.max_atomic_number}')
        # Geometry, spherical harmonics and tensor products stay FP32 under AMP.
        # Neither hidden nor padding NaNs/large values can influence this path.
        with torch.autocast(valid.device.type, enabled=False):
            coordinates = data['positions'].float().masked_fill(~visible[..., None], 0)
            batch, atoms = valid.shape
            delta = coordinates[:, None, :, :] - coordinates[:, :, None, :]
            square_distance = delta.square().sum(-1)
            edge_valid = visible[:, :, None] & visible[:, None, :]
            edge_valid &= ~torch.eye(atoms, dtype=torch.bool, device=valid.device)[None]
            edge_valid &= square_distance < self.cutoff ** 2
            batch_index, source, target = edge_valid.nonzero(as_tuple=True)
            direction = delta[batch_index, source, target]
            # Analytic r=0 Bessel and normalized harmonics are finite for
            # coincident coordinates; no invented unit direction is injected.
            distance = direction.norm(dim=-1)
            spherical = o3.spherical_harmonics(self.spherical_irreps, direction,
                                               normalize=True, normalization='component')
            radial = self.basis(distance)
            index = (batch_index * atoms + source, batch_index * atoms + target)
            scalar = self.embedding(atomic_numbers.flatten())
            scalar = torch.where(mask.flatten()[:, None], self.mask, scalar)
            scalar = scalar.masked_fill(~valid.flatten()[:, None], 0)
            tensor = scalar.new_zeros(len(scalar), self.irreps.dim)
            for block in self.blocks:
                scalar, tensor = block(scalar, tensor, radial, spherical, index)
                scalar = scalar.masked_fill(~valid.flatten()[:, None], 0)
                tensor = tensor.masked_fill(~valid.flatten()[:, None], 0)
            tokens = self.norm(scalar).reshape(batch, atoms, self.width).masked_fill(~valid[..., None], 0)
            pooled = tokens.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
            return Encoding(tokens, valid, self.project(pooled))
