"""Separate local corruption, observed availability, and whole-modality hiding."""
from __future__ import annotations

import torch

from .sparse_nmr_mask import sample_peak_cluster_mask, validate_local_mask_policy


def sample_local(name, data, fraction, spec, policy=None):
    """Sample a versioned raw-input mask; an omitted policy is legacy exact.

    The policy is a training setting, separate from the input/encoder spec.  A
    legacy checkpoint therefore keeps both its model spec and random draws.
    """
    resolved = validate_local_mask_policy(name, policy)
    if resolved["kind"] == "legacy_v1":
        return _sample_local_legacy(name, data, fraction, spec)
    mask, eligible, _ = sample_peak_cluster_mask(name, data, fraction, spec, resolved)
    return mask, eligible


def sample_local_with_diagnostics(name, data, fraction, spec, policy=None):
    """Return mask, eligibility and per-sample sparse-policy diagnostics.

    Legacy masks return an empty diagnostic mapping and consume exactly the
    same RNG calls as :func:`sample_local` in the original implementation.
    """
    resolved = validate_local_mask_policy(name, policy)
    if resolved["kind"] == "legacy_v1":
        mask, eligible = _sample_local_legacy(name, data, fraction, spec)
        return mask, eligible, {}
    return sample_peak_cluster_mask(name, data, fraction, spec, resolved)


def _sample_local_legacy(name, data, fraction, spec):
    """Return raw-position mask and eligibility; never use a clean residual path.

    Spectrum masks mix random spans/patches with signal-centred regions. Reject
    views lacking either hidden or visible signal; single-peak cases may skip A.
    """
    if not 0 < fraction < 1:
        raise ValueError("Local mask fraction must be strictly between zero and one")
    if name in {"molecule", "geometry", "ms"}:
        valid = data["valid"]
        mask = torch.zeros_like(valid)
        eligible = valid.sum(1) >= 2
        for i in range(len(valid)):
            ids = valid[i].nonzero().flatten()
            if len(ids) >= 2:
                n = max(1, min(len(ids) - 1, round(len(ids) * fraction)))
                mask[i, ids[torch.randperm(len(ids), device=ids.device)[:n]]] = True
        return mask, eligible
    values = data["values"]
    mask = torch.zeros_like(values, dtype=torch.bool)
    eligible = torch.zeros(len(values), dtype=torch.bool, device=values.device)
    for i in range(len(values)):
        signal = values[i, 0].abs()
        # IR offset/baseline should not make every bin count as a peak.
        signal = signal - signal.min()
        active = signal > signal.max() * spec.get("signal_threshold", .05)
        points = active.nonzero()
        if len(points) < 2:
            continue
        for _ in range(12):
            current = torch.zeros_like(active)
            span = spec.get("patch", 32) if active.ndim == 2 else spec.get("span", 32)
            n_regions = max(1, round(fraction * active.numel() / (span ** active.ndim)))
            for k in range(n_regions):
                if k == 0 or torch.rand((), device=values.device) < spec.get("peak_probability", .5):
                    center = points[torch.randint(len(points), (), device=values.device)]
                else:
                    center = [torch.randint(s, (), device=values.device) for s in active.shape]
                slices = []
                for axis, size in enumerate(active.shape):
                    start = max(0, min(size - span, int(center[axis]) - span // 2))
                    slices.append(slice(start, min(size, start + span)))
                current[tuple(slices)] = True
            if (active & current).any() and (active & ~current).any():
                mask[i, 0], eligible[i] = current, True
                break
    return mask, eligible


def sample_modalities(available, molecule_index, weights=(1., 1., 1., 1.), structure_indices=None):
    """Molecule-only / single-spectrum / multispectrum / random subset contexts."""
    if structure_indices is not None and len(structure_indices) > 1:
        grouped = available.clone()
        grouped[:, molecule_index] = available[:, structure_indices].any(1)
        others = [j for j in structure_indices if j != molecule_index]
        grouped[:, others] = False
        visible, targets, categories = sample_modalities(grouped, molecule_index, weights)
        hide_structure = targets[:, molecule_index].clone()
        for j in structure_indices:
            visible[:, j] = available[:, j] & ~hide_structure
        targets = available & ~visible
        return visible & available, targets, categories
    targets = torch.zeros_like(available)
    categories = torch.full((len(available),), -1, device=available.device, dtype=torch.long)
    for i, row in enumerate(available):
        observed = row.nonzero().flatten()
        if len(observed) < 2:
            continue
        spectra = observed[observed != molecule_index]
        possible = torch.tensor([bool(row[molecule_index]), len(spectra) > 0,
                                 len(spectra) >= 2 and bool(row[molecule_index]), True],
                                device=row.device)
        probabilities = torch.tensor(weights, device=row.device, dtype=torch.float32) * possible
        if not (probabilities >= 0).all() or probabilities.sum() <= 0:
            raise ValueError("Task B sampling weights must enable a valid context")
        category = int(torch.multinomial(probabilities, 1))
        context = torch.zeros_like(row)
        if category == 0:
            context[molecule_index] = True
        elif category == 1:
            context[spectra[torch.randint(len(spectra), (), device=row.device)]] = True
        elif category == 2:
            count = int(torch.randint(2, len(spectra) + 1, (), device=row.device))
            context[spectra[torch.randperm(len(spectra), device=row.device)[:count]]] = True
        else:
            count = int(torch.randint(1, len(observed), (), device=row.device))
            context[observed[torch.randperm(len(observed), device=row.device)[:count]]] = True
        targets[i] = row & ~context
        categories[i] = category
    return available & ~targets, targets, categories
