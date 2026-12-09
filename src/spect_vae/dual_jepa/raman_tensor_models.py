"""Optional joint equivariant Raman tensors, separate from energy derivatives.

Predict a complete mass-weighted PSD stiffness matrix and polarizability
derivatives. Rigid translations/rotations are projected out. This readout is
not the Hessian of a learned global potential, nor a DetaNet reproduction.
Known original 5-Angstrom blocks remain the supervised targets; unobserved
blocks are explicit model completion, never fabricated target labels.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .detanet_encoder import Swish, detanet_o3
from .optical_data import ATOM_MASSES
from .raman_physical_models import RamanPhysicalModel, dense_inputs, packed_inputs
from .raman_physical_synthesis import matrix_to_compact


FORMAT = "raman_joint_equivariant_psd_tensors_v1"


def rigid_projector(z, positions):
    """O(3)-covariant mass-weighted rigid subspace, FP64 small matrices."""
    xyz = positions.double()
    masses = torch.tensor([ATOM_MASSES[int(x)] for x in z.detach().cpu().tolist()],
                          dtype=torch.float64, device=xyz.device)
    center = (xyz*masses[:, None]).sum(0)/masses.sum()
    relative = xyz-center
    axes = torch.eye(3, dtype=xyz.dtype, device=xyz.device)
    translation = axes.expand(len(z), 3, 3).reshape(3*len(z), 3)
    rotation = torch.stack([torch.linalg.cross(axis.expand_as(relative), relative, dim=-1)
                            for axis in axes], dim=-1).reshape(3*len(z), 3)
    basis = torch.cat((translation, rotation), dim=-1)*masses.sqrt().repeat_interleave(3)[:, None]
    projector = torch.eye(3*len(z), dtype=xyz.dtype, device=xyz.device)-basis@torch.linalg.pinv(basis, rtol=1e-10)
    projector = (projector+projector.T)*.5
    rank = int(torch.linalg.matrix_rank(basis.detach(), rtol=1e-8))
    if rank not in (5, 6):
        raise ValueError("Unsupported Raman rigid-subspace rank")
    return projector, masses, rank


def calibration(records):
    """Train-only scalar output units; target RMS and identity-factor reference."""
    if not records:
        raise ValueError("Empty Raman tensor calibration")
    hi_square = depolar_square = identity_square = 0.
    hi_count = dp_count = 0
    for record in records:
        projector, masses, _ = rigid_projector(record.z, record.pos)
        weight = masses.sqrt().repeat_interleave(3)
        reference = (projector*weight[:, None]*weight[None, :]).reshape(len(masses), 3, len(masses), 3)
        indices = torch.arange(len(masses))
        diagonal = reference[indices, :, indices, :]
        identity_square += float(diagonal.square().sum())
        hi_square += float(record.Hi.double().square().sum())
        depolar_square += float(record.depolar.double().square().sum())
        hi_count += record.Hi.numel()
        dp_count += record.depolar.numel()
    return dict(hessian_scale=math.sqrt(hi_square/identity_square),
        depolar_scale=math.sqrt(depolar_square/dp_count),
        train_records=[r.record_id for r in records], split="train",
        Hi_RMS=math.sqrt(hi_square/hi_count),
        boundary="one scalar per physical property; no per-axis centering or label completion")


def _head(inputs, outputs, *, small=False):
    first, last = nn.Linear(inputs, 128), nn.Linear(128, outputs)
    nn.init.xavier_uniform_(first.weight);nn.init.zeros_(first.bias)
    nn.init.xavier_uniform_(last.weight);nn.init.zeros_(last.bias)
    if small:
        with torch.no_grad():last.weight.mul_(.01)
    return nn.Sequential(first, Swish(128), last)


class RamanTensorModel(nn.Module):
    def __init__(self, units, seed=42):
        super().__init__()
        # Same independently initialized geometric core; no author trained
        # parameters or energy-derivative probe weights enter this model.
        core = RamanPhysicalModel("jepa", "Hi", seed=seed)
        for name in ("molecule", "bridge", "radial", "blocks"):
            setattr(self, name, getattr(core, name))
        self.irreps, self.spherical_irreps = core.irreps, core.spherical_irreps
        self.molecule.gbf.distance_resolution_angstrom = .05
        self.units = copy.deepcopy(units)
        self.register_buffer("hessian_scale", torch.tensor(units["hessian_scale"], dtype=torch.float64))
        self.register_buffer("depolar_scale", torch.tensor(units["depolar_scale"], dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+1000)
            from e3nn.io import CartesianTensor
            o3 = detanet_o3()
            self.input_norm = nn.LayerNorm(128)
            self.readout_norm = nn.LayerNorm(128)
            self.node_vector = o3.Linear(self.irreps, "8x1o")
            self.node_tensor = o3.Linear(self.irreps, "8x2e")
            self.tensor_trace = _head(128, 8)
            self.diagonal_trace = _head(128, 1, small=True)
            self.edge_coefficients = _head(288, 6, small=True)
            self.cartesian = CartesianTensor("ij=ji")
        self.seed = seed

    def features(self, data):
        z, pos, edges, batch, counts, local = packed_inputs(data)
        atom_inputs = dense_inputs(z, pos, batch, counts, local)
        encoding = self.molecule(atom_inputs, native_only=True)
        scalar = self.input_norm(self.bridge(encoding.tokens[atom_inputs["valid"]]))
        tensor = scalar.new_zeros((len(z), self.irreps.dim))
        source, target = edges
        direction = pos[target]-pos[source]
        distance = direction.square().sum(-1).sqrt()
        spherical = detanet_o3().spherical_harmonics(self.spherical_irreps, direction,
            normalize=True, normalization="component")
        radial = self.radial(distance)
        for block in self.blocks:
            scalar, tensor = block(scalar, tensor, radial, spherical, (source, target))
        scalar = self.readout_norm(scalar)
        tensor = tensor/(tensor.square().mean(-1, keepdim=True)+1e-6).sqrt()
        return scalar, tensor, z, pos, edges, batch, counts

    def forward(self, data):
        scalar, tensor, z, pos, edges, batch, counts = self.features(data)
        vectors = self.node_vector(tensor).reshape(len(z), 8, 3)
        traceless = self.node_tensor(tensor).reshape(len(z), 8, 5)
        trace = self.tensor_trace(scalar)
        matrices = self.cartesian.to_cartesian(torch.cat((trace[..., None], traceless), -1))
        full_dp = torch.einsum("nca,ncuv->nauv", vectors, matrices)/math.sqrt(8)*self.depolar_scale
        mean = full_dp.new_zeros((len(counts), 3, 3, 3)).index_add(0, batch, full_dp)/counts[:, None, None, None]
        full_dp = full_dp-mean[batch]
        depolar = matrix_to_compact(full_dp)
        diagonal = self.diagonal_trace(scalar).squeeze(-1)
        hessians, hi, hij = [], [], []
        offset = 0
        for graph, size in enumerate(counts.tolist()):
            sl = slice(offset, offset+size)
            xyz, numbers = pos[sl], z[sl]
            pair = (~torch.eye(size, dtype=torch.bool, device=pos.device)).nonzero().T
            i, j = pair
            delta = xyz[j]-xyz[i]
            distance = delta.square().sum(-1).sqrt()
            unit = delta/distance[:, None]
            coeff = self.edge_coefficients(torch.cat((scalar[sl][i], scalar[sl][j], self.radial(distance)), -1))
            identity = torch.eye(3, dtype=scalar.dtype, device=scalar.device)
            vi, vj = vectors[sl][i, 0], vectors[sl][j, 0]
            outer = lambda a,b:a[..., :, None]*b[..., None, :]
            blocks = (coeff[:, 0, None, None]*identity + coeff[:, 1, None, None]*outer(unit, unit)
                + coeff[:, 2, None, None]*matrices[sl][i, 0] + coeff[:, 3, None, None]*matrices[sl][j, 0]
                + coeff[:, 4, None, None]*outer(vi, unit) + coeff[:, 5, None, None]*outer(unit, vj))
            factor = torch.eye(3*size, dtype=scalar.dtype, device=scalar.device).reshape(size, 3, size, 3).clone()
            ids = torch.arange(size, device=scalar.device)
            factor[ids, :, ids, :] = identity + .1*(matrices[sl][:, 1]+diagonal[sl, None, None]*identity)
            factor[j, :, i, :] = .1*blocks/math.sqrt(size)
            factor = factor.reshape(3*size, 3*size).double()
            projector, masses, _ = rigid_projector(numbers, xyz)
            projected = projector@factor
            dynamical = projected@projected.T+1e-3*projector
            weight = masses.sqrt().repeat_interleave(3)
            hessian = dynamical*weight[:, None]*weight[None, :]*self.hessian_scale
            hessian = (hessian+hessian.T)*.5
            hessians.append(hessian)
            views = hessian.reshape(size, 3, size, 3)
            hi.append(views[ids, :, ids, :])
            mask = batch[edges[0]]==graph
            source, target = edges[:, mask]-offset
            hij.append(views[target, :, source, :])
            offset += size
        return dict(Hi=torch.cat(hi), Hij=torch.cat(hij), depolar=depolar, full_hessian=hessians)

    def metadata(self):
        return dict(format=FORMAT, source="verified best8257 native Uni-Mol; new joint tensor readout",
            units=copy.deepcopy(self.units), seed=self.seed, global_energy_Hessian=False,
            physical_matrix="D=P A A^T P + 1e-3 P; H=sqrt(M) D sqrt(M) * train_scalar",
            rigid_projection="mass-weighted translation and rotation span from observed geometry",
            properties="joint Hi/Hij from SAME complete matrix; rank-3 depolar with sum over atoms zero",
            labels="original 5A blocks supervised unchanged; missing blocks are predictions, never labels",
            function_changes=["0.05A radial resolution", "invariant feature normalization", "direct joint tensor heads"],
            boundary="new downstream method, not original DetaNet derivative flow or evidence of test performance")
