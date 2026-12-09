"""Small internal-monitor diagnostics; these are not retrieval metrics or losses."""
from __future__ import annotations

from contextlib import contextmanager
import math
import random

import numpy as np
import torch

from .data import JointCollator, to_device


@contextmanager
def _preserve_evaluation_state(model):
    """Diagnostics must not change future corruption, dropout, or training modes."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state:
            torch.cuda.set_rng_state_all(cuda_state)
        for module, training in modes:
            module.training = training


def geometry_metrics(values):
    """Population statistics on raw globals; only cosine uses normalized copies."""
    values = torch.as_tensor(values).detach().to(device="cpu", dtype=torch.float64)
    if values.ndim != 2:
        raise ValueError("Representation diagnostics need a samples-by-features matrix")
    n, dimension = values.shape
    result = {"samples": n, "dimensions": dimension,
              "finite": bool(torch.isfinite(values).all()),
              "nonfinite_values": int((~torch.isfinite(values)).sum())}
    result.update(std_rms=None, mean_pairwise_cosine=None, relative_variance=None,
                  effective_rank=None, nonzero_norm_samples=None)
    if not n or not dimension or not result["finite"]:
        return result
    result["nonzero_norm_samples"] = int((values.norm(dim=-1) > 0).sum())
    if n < 2:
        return result
    # Subtract an actual sample before centering, so exact repeated vectors have
    # strictly zero variance/rank instead of floating-point mean-roundoff noise.
    centered = values - values[0]
    centered = centered - centered.mean(0)
    centered_energy = float(centered.square().sum())
    total_energy = float(values.square().sum())
    result["std_rms"] = math.sqrt(centered_energy / (n * dimension))
    result["relative_variance"] = centered_energy / total_energy if total_energy else 0.
    norms = values.norm(dim=-1)
    nonzero = values[norms > 0] / norms[norms > 0, None]
    result["nonzero_norm_samples"] = len(nonzero)
    if len(nonzero) > 1:
        similarities = nonzero @ nonzero.T
        off_diagonal = ~torch.eye(len(nonzero), dtype=torch.bool)
        result["mean_pairwise_cosine"] = float(similarities[off_diagonal].mean())
    if centered_energy:
        eigenvalues = torch.linalg.svdvals(centered).square()
        probabilities = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
        result["effective_rank"] = float(torch.exp(-(probabilities * probabilities.log()).sum()))
    else:
        result["effective_rank"] = 0.
    return result


def same_condition_metrics(values, conditions, condition_ids=None):
    """Group by the exact known condition vector actually passed to the MS encoder."""
    values = torch.as_tensor(values).detach().cpu().double()
    conditions = torch.as_tensor(conditions).detach().cpu()
    if values.ndim != 2 or conditions.ndim != 2 or len(values) != len(conditions):
        raise ValueError("MS diagnostics need aligned globals and condition vectors")
    if not bool(torch.isfinite(conditions).all()):
        raise ValueError("Nonfinite MS conditions in representation monitor")
    groups = {}
    for i, condition in enumerate(conditions):
        groups.setdefault(tuple(condition.tolist()), []).append(i)
    reports, cosine_sum, pairs, centered_energy, total_energy, comparable_samples = [], 0., 0, 0., 0., 0
    for condition, indices in groups.items():
        matrix = values[indices]
        report = {"condition_vector": list(condition), **geometry_metrics(matrix)}
        if condition_ids is not None:
            report["condition_ids"] = sorted(set(int(condition_ids[i]) for i in indices))
        reports.append(report)
        if len(indices) > 1 and report["finite"]:
            comparable_samples += len(indices)
            centered = matrix - matrix[0]
            centered -= centered.mean(0)
            centered_energy += float(centered.square().sum())
            total_energy += float(matrix.square().sum())
            count = report["nonzero_norm_samples"]
            if count > 1:
                group_pairs = count * (count - 1) // 2
                cosine_sum += report["mean_pairwise_cosine"] * group_pairs
                pairs += group_pairs
    return {"condition_groups": len(groups), "groups": reports,
            "groups_with_multiple_molecules": sum(len(indices) > 1 for indices in groups.values()),
            "comparable_samples": comparable_samples, "comparable_pairs": pairs,
            "within_condition_mean_pairwise_cosine": cosine_sum / pairs if pairs else None,
            "within_condition_std_rms": (math.sqrt(centered_energy / (comparable_samples * values.size(1)))
                                         if comparable_samples and values.size(1) else None),
            "within_condition_relative_variance": (centered_energy / total_energy if total_energy else
                                                    0. if comparable_samples else None)}


def _metadata_groups(dataset):
    if hasattr(dataset, "rows"):
        return [row[2] for row in dataset.rows]
    if hasattr(dataset, "datasets") and hasattr(dataset, "offsets"):
        members = [_metadata_groups(child) for child in dataset.datasets]
        if all(member is not None for member in members):
            return [group for member in members for group in member]
    return None


def monitor_representations(model, dataset, samples, batch_size, device, *, seed=42):
    """Rank-zero-only clean encoding; no objective, EMA forward, or collectives."""
    if type(samples) is not int or not 1 <= samples <= 64:
        raise ValueError("representation_monitor_samples must be an integer from 1 to 64")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Representation monitor batch size must be positive")
    if getattr(dataset, "split", "val") != "val":
        raise ValueError("Representation diagnostics require the internal-monitor split")
    metadata = _metadata_groups(dataset)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    indices, rows, groups = [], [], set()
    globals_by_name, conditions, condition_ids = {name: [] for name in model.names}, [], []
    ids_by_name = {name: [] for name in model.names}
    with _preserve_evaluation_state(model):
        for index in order:
            # Use immutable index metadata to avoid loading repeated molecules.
            if metadata is not None and metadata[index] in groups:
                continue
            row = dataset[index]
            group = metadata[index] if metadata is not None else row["group_id"]
            if group in groups:
                continue
            groups.add(group)
            indices.append(index)
            rows.append(row)
            if len(rows) == samples:
                break
        collator = JointCollator(model.names)
        for start in range(0, len(rows), batch_size):
            batch = collator(rows[start:start + batch_size])
            full = model.encode_clean(to_device(batch, device)).detach().cpu()
            for j, name in enumerate(model.names):
                available = batch["available"][:, j]
                globals_by_name[name].append(full[available, j])
                ids_by_name[name].extend(identifier for identifier, keep in zip(batch["ids"], available) if keep)
                if name == "ms" and available.any():
                    conditions.append(batch["inputs"]["ms"]["conditions"].cpu())
                    condition_ids.extend(batch.get("ms_condition_ids", torch.full((len(available),), -1))[available].tolist())
    report = {"version": "clean_online_geometry_v1", "selection_seed": seed,
              "requested_samples": samples, "samples": len(rows), "unique_molecules": len(groups),
              "sample_indices": indices, "sample_ids": [row["id"] for row in rows],
              "scope": "internal monitor only; raw online globals; not retrieval evaluation", "modalities": {}}
    for name, chunks in globals_by_name.items():
        matrix = torch.cat(chunks) if chunks else torch.empty(0, model.config.get("latent", 512))
        report["modalities"][name] = {**geometry_metrics(matrix), "unique_molecules": len(ids_by_name[name])}
        if name == "ms" and conditions:
            report["modalities"][name]["same_condition"] = same_condition_metrics(
                matrix, torch.cat(conditions), condition_ids)
    return report


def console_geometry_text(report):
    parts = []
    for name, geometry in report["modalities"].items():
        def number(value):
            return "n/a" if value is None else format(value, ".5g")
        text = (f"{name}[n={geometry['samples']} std={number(geometry['std_rms'])} "
                f"cos={number(geometry['mean_pairwise_cosine'])} rank={number(geometry['effective_rank'])}")
        if "same_condition" in geometry:
            within = geometry["same_condition"]
            text += (f" same_cond_std={number(within['within_condition_std_rms'])} "
                     f"same_cond_cos={number(within['within_condition_mean_pairwise_cosine'])}")
        parts.append(text + "]")
    return " ".join(parts)
