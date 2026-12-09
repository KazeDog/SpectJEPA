"""Audited physical Raman assembly on the pinned CodeOcean v3 example grid.

Only SHA-authenticated numerical author functions are executed.  In particular,
the upstream model factories (which implicitly load weights) are never imported.
Hessian assembly/eigendecomposition uses float64, the declared adaptation already
used for our Raman labels.  No coordinate derivatives are needed in this module;
the three independently supervised property models supply those derivatives.
"""
from __future__ import annotations

import ast
from functools import lru_cache

import numpy as np
import torch

from .detanet_raman_protocol import (
    AXIS_START, AXIS_STOP, BINS, FREQUENCY_SCALE, LASER_WAVELENGTH_NM,
    LORENTZ_WIDTH, TEMPERATURE_K, author_constants, label_spec,
)
from .optical_data import ATOM_MASSES, HESSIAN_TO_SI, RAMAN_COEFFICIENT

FORMAT = "detanet_codeocean_v3_physical_raman_v1"
COMPONENTS = ("Hi", "Hij", "depolar")


class RamanSynthesisError(FloatingPointError):
    """An invalid predicted molecule, retained in evaluation denominators."""

    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def _chain_rule_raman(dp, modes):
    return (modes[..., None] * dp[None, :, :, :]).reshape(modes.shape[0], -1, 6).sum(dim=1)


def _get_raman_act(raman_tensor):
    xx, xy, yy, xz, zy, zz = (raman_tensor[:, k] for k in range(6))
    alpha = (xx + yy + zz) / 3.0
    gamma_sq = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy ** 2 + xz ** 2 + zy ** 2)
    return (45.0 * (alpha ** 2) + 7.0 * gamma_sq) * RAMAN_COEFFICIENT


def _get_raman_intensity(freq, raman_act, temp=298.0, init_wl=532.0):
    cst = author_constants()
    init_freq_si = cst["cm_hz"] / (init_wl * 1e-7)
    freq_si = freq.to(torch.float64) * cst["cm_hz"]
    act_si = raman_act.to(torch.float64) * (cst["A_m"] ** 4) / 45.0
    pop = 1.0 / (1.0 - torch.exp(-cst["hp"] * cst["c"] * freq_si / (cst["Kb"] * temp)))
    dv = ((init_freq_si - freq_si) ** 4) / freq_si
    return act_si * dv * pop


def _lorentz_broadening(x0, y0, c, sigma=12.0):
    lx = x0[:, None] - c[None, :]
    ly = (sigma / (2.0 * 3.1415926)) / (lx ** 2 + 0.25 * (sigma ** 2))
    return (y0[:, None] * ly).sum(dim=0).view(-1)


@lru_cache(maxsize=1)
def author_primitives():
    return {
        "chain_rule_raman": _chain_rule_raman,
        "get_raman_act": _get_raman_act,
        "get_raman_intensity": _get_raman_intensity,
        "Lorenz_broadening": _lorentz_broadening,
    }


def synthesis_provenance():
    return {"format": FORMAT, "label": label_spec(),
            "eigensystem_dtype": "float64", "physical_mode_policy":
            "reject_whole_prediction_if_any_remaining_mode_nonpositive_or_nonfinite; retain_record_in_denominator",
            "rigid_mode_policy": "author_sorted_eigenvalue_first_5_linear_or_6_nonlinear",
            "frequency_scale_application": "once_after_eigendecomposition",
            "molecular_batching": "one_molecule_per_synthesis_call",
            "upstream_model_factory_imported": False}


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise RamanSynthesisError("raman_nonfinite_" + name)


def assemble_hessian(Hi, Hij, edge_index):
    """Return the author's symmetrized [3N,3N] Hessian in float64.

    Directed edge ``i -> j`` denotes the block H[j,:,i,:].  Missing edges are
    zeros exactly as in the source.  Duplicates and self edges are rejected so
    indexed writes cannot silently overwrite different predicted quantities.
    """
    if Hi.ndim != 3 or Hi.shape[-2:] != (3, 3):
        raise ValueError("raman_Hi_shape")
    n = len(Hi)
    if n < 2 or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("raman_edge_or_atom_shape")
    e = edge_index.shape[1]
    if Hij.shape != (e, 3, 3) or edge_index.dtype != torch.int64:
        raise ValueError("raman_Hij_shape_or_edge_dtype")
    if edge_index.device != Hi.device or Hij.device != Hi.device:
        raise ValueError("raman_property_device_mismatch")
    if e and ((edge_index < 0).any() or (edge_index >= n).any()):
        raise ValueError("raman_edge_index_out_of_range")
    i, j = edge_index
    if e and ((i == j).any() or torch.unique(i * n + j).numel() != e):
        raise ValueError("raman_duplicate_or_self_edge")
    _finite(Hi, "Hi")
    _finite(Hij, "Hij")
    hessian = torch.zeros((n, 3, n, 3), dtype=torch.float64, device=Hi.device)
    hessian[j, :, i, :] = Hij.double()
    diagonal = torch.arange(n, device=Hi.device)
    hessian[diagonal, :, diagonal, :] = Hi.double()
    hessian = hessian.reshape(3 * n, 3 * n)
    return (hessian + hessian.T) * .5


def is_linear(pos, z):
    """Match the label protocol's mass-centered rank tolerance exactly."""
    xyz = pos.detach().double().cpu().numpy()
    numbers = z.detach().cpu().tolist()
    try:
        masses = np.asarray([ATOM_MASSES[int(v)] for v in numbers], dtype=np.float64)
    except KeyError as exc:
        raise ValueError("raman_unsupported_atomic_number") from exc
    if xyz.shape != (len(numbers), 3) or not np.isfinite(xyz).all():
        raise ValueError("raman_geometry_shape_or_nonfinite")
    centered = xyz - np.average(xyz, axis=0, weights=masses)
    return bool(np.linalg.matrix_rank(centered, tol=1e-4) <= 1)


def vibrational_modes(Hi, Hij, data, *, linear=None):
    """Audited author mode ordering/conventions, with one frequency scaling."""
    if getattr(data, "num_graphs", 1) != 1:
        raise ValueError("raman_synthesis_requires_one_molecule")
    z, pos = data.z, data.pos
    if z.shape != (len(Hi),) or pos.shape != (len(Hi), 3):
        raise ValueError("raman_geometry_property_atom_mismatch")
    try:
        masses = torch.tensor([ATOM_MASSES[int(v)] for v in z.detach().cpu().tolist()],
                              dtype=torch.float64, device=Hi.device)
    except KeyError as exc:
        raise ValueError("raman_unsupported_atomic_number") from exc
    linear = is_linear(pos, z) if linear is None else bool(linear)
    rigid = 5 if linear else 6
    diagnostics = {"linear": linear, "rigid_modes_removed": rigid,
                   "frequency_scale": FREQUENCY_SCALE, "frequency_scale_applications": 1,
                   "invalid_modes": 0, "modes": 3 * len(z) - rigid,
                   "eigensystem_dtype": "float64"}
    if 3 * len(z) <= rigid:
        raise RamanSynthesisError("raman_no_vibrational_modes", diagnostics)
    hessian = assemble_hessian(Hi, Hij, data.edge_index)
    weights = masses.rsqrt().repeat_interleave(3)
    weighted = hessian * weights[:, None] * weights[None, :]
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(weighted)
    except torch.linalg.LinAlgError as exc:
        raise RamanSynthesisError("raman_eigensystem_failed", diagnostics) from exc
    _finite(eigenvalues, "eigenvalues")
    constants = author_constants()
    signed = eigenvalues.sign() * (eigenvalues.abs() * HESSIAN_TO_SI).sqrt()
    signed = signed / (2 * torch.pi * constants["cm_hz"])
    physical = torch.argsort(eigenvalues.abs())[rigid:]
    minimum = float(signed[physical].min().detach().cpu())
    diagnostics["minimum_physical_frequency_cm-1"] = minimum
    remaining = eigenvalues[rigid:]
    invalid = (~torch.isfinite(remaining)) | (remaining <= 0)
    diagnostics["invalid_modes"] = int(invalid.sum().item())
    if minimum < -20.:
        raise RamanSynthesisError("raman_unstable_vibrational_mode_below_minus20_cm-1", diagnostics)
    if invalid.any():
        raise RamanSynthesisError("raman_nonpositive_vibrational_eigenvalue", diagnostics)
    frequencies = (remaining * HESSIAN_TO_SI).sqrt()
    frequencies = frequencies / (2 * torch.pi * constants["cm_hz"]) * FREQUENCY_SCALE
    modes = (-eigenvectors[:, rigid:].T * weights).reshape(-1, len(z), 3)
    _finite(frequencies, "frequencies")
    _finite(modes, "normal_coordinates")
    return frequencies, modes, diagnostics


def simulate_raman(Hi, Hij, depolar, data, *, linear=None):
    """Hessian -> modes -> Raman activity -> broaden -> intensity -> max1.

    This is an evaluation operation; do not include it in property training.
    Unlike the convenience class upstream, it never removes a final graph or
    filters out invalid modes.  One invalid prediction rejects that molecule;
    evaluators must score its zero-spectrum fallback using the full denominator.
    """
    if depolar.shape != (len(Hi), 3, 6) or depolar.device != Hi.device:
        raise ValueError("raman_depolar_shape_or_device")
    _finite(depolar, "depolar")
    frequency, modes, diagnostics = vibrational_modes(Hi, Hij, data, linear=linear)
    author = author_primitives()
    tensor = author["chain_rule_raman"](dp=depolar.double(), modes=modes)
    activity = author["get_raman_act"](tensor)
    _finite(activity, "activity")
    if (activity < 0).any() or float(activity.max()) <= 0:
        raise RamanSynthesisError("raman_invalid_or_empty_activity", diagnostics)
    axis = torch.linspace(AXIS_START, AXIS_STOP, BINS, dtype=torch.float64, device=Hi.device)
    broadened = author["Lorenz_broadening"](frequency, activity, c=axis, sigma=LORENTZ_WIDTH)
    intensity = author["get_raman_intensity"](
        axis, broadened, temp=TEMPERATURE_K, init_wl=LASER_WAVELENGTH_NM)
    _finite(intensity, "intensity")
    maximum = intensity.max()
    if (intensity < 0).any() or float(maximum) <= 0:
        raise RamanSynthesisError("raman_invalid_or_empty_intensity", diagnostics)
    spectrum = intensity / maximum
    diagnostics.update({"axis_start_cm-1": AXIS_START, "axis_stop_cm-1": AXIS_STOP,
                        "bins": BINS, "lorentz_width_argument": LORENTZ_WIDTH,
                        "temperature_K": TEMPERATURE_K, "laser_wavelength_nm": LASER_WAVELENGTH_NM,
                        "max_normalization": float(maximum.detach().cpu()),
                        "mode_filtering": False})
    return spectrum, diagnostics


def compact_to_matrix(value):
    """Author lower-triangle order [xx,yx,yy,zx,zy,zz]."""
    if value.shape[-1] != 6:
        raise ValueError("raman_compact_tensor_shape")
    xx, xy, yy, xz, yz, zz = value.unbind(-1)
    return torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), -1).reshape(*value.shape[:-1], 3, 3)


def matrix_to_compact(value):
    if value.shape[-2:] != (3, 3):
        raise ValueError("raman_matrix_tensor_shape")
    return torch.stack((value[..., 0, 0], value[..., 1, 0], value[..., 1, 1],
                        value[..., 2, 0], value[..., 2, 1], value[..., 2, 2]), -1)


def rotate_property_targets(Hi, Hij, depolar, rotation):
    """Active rigid rotation: pos' = pos @ rotation.T; derivative rank 2/3.

    Polarizability derivatives carry one coordinate axis and two symmetric
    polarizability axes.  Rotating just their last six compact values is wrong.
    Translation has no effect on any property target.
    """
    rotation = torch.as_tensor(rotation, dtype=Hi.dtype, device=Hi.device)
    if rotation.shape != (3, 3) or not torch.allclose(rotation @ rotation.T,
            torch.eye(3, dtype=rotation.dtype, device=rotation.device), atol=2e-6, rtol=2e-6):
        raise ValueError("raman_rotation_not_orthogonal")
    transformed_hi = rotation @ Hi @ rotation.T
    transformed_hij = rotation @ Hij @ rotation.T
    full = compact_to_matrix(depolar)
    transformed_dp = torch.einsum("ab,uc,vd,nbcd->nauv", rotation, rotation, rotation, full)
    return transformed_hi, transformed_hij, matrix_to_compact(transformed_dp)


def spectrum_metrics(prediction, target):
    """Per-molecule scores. ``None`` is a failed prediction, never a dropped row."""
    from scipy.stats import spearmanr
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    if t.shape != (BINS,) or not np.isfinite(t).all():
        raise ValueError("raman_metric_target_invalid")
    p = np.zeros_like(t) if prediction is None else np.asarray(prediction, dtype=np.float64).reshape(-1)
    if p.shape != t.shape or not np.isfinite(p).all():
        raise ValueError("raman_metric_prediction_invalid")
    denominator = float(np.linalg.norm(p) * np.linalg.norm(t))
    correlation = float(spearmanr(p, t).statistic) if np.ptp(p) and np.ptp(t) else 0.
    return {"cosine": float(p @ t / denominator) if denominator else 0.,
            "mse": float(np.mean((p - t) ** 2)), "mae": float(np.mean(np.abs(p - t))),
            "spearman": correlation if np.isfinite(correlation) else 0.}
