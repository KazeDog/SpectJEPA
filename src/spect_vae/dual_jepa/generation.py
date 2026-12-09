"""Supervised raw-spectrum targets, losses and complete-split evaluation.

MassFormer transform/loss helpers adapt Roestlab/massformer, commit
8eeb29b6defbc445f0e00816d122291ba471444d; Copyright 2021 Adamo Young,
University of Toronto. BSD-2-Clause: docs/provenance/massformer_head/LICENSE.
"""
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .extensions import STRUCTURES


def massformer_log_target(sqrt_max):
    """Official process_spec on the existing common sqrt-max target squared.

    Matches the fixed-split MassFormer integration, including FP32 EPS and
    its 1000-intensity base-peak scaling. No change to bins or data assignment.
    """
    raw = sqrt_max.float().square()
    raw = raw / (raw.amax(-1, keepdim=True) + torch.finfo(torch.float32).eps) * 1000.
    return F.normalize(torch.log10(raw + 1.) / 3., p=1, dim=-1, eps=torch.finfo(torch.float32).eps)


def prediction_sqrt_max(prediction, spec):
    """Decode log/L1 output to the fixed common metric space, without targets."""
    if spec.get("normalization") != "massformer_log10over3_l1":
        return prediction
    p = prediction.float()
    maximum = p.new_tensor(1001.).log10() / 3.
    scaled = p / (p.amax(-1, keepdim=True) + torch.finfo(torch.float32).eps) * maximum
    raw = (10. ** (3. * scaled) - 1.).clamp_min(0)
    return (raw / raw.amax(-1, keepdim=True).clamp_min(1e-8)).sqrt()


def massformer_cosine_loss(prediction, target):
    """Official cosine criterion (L2-normalize with default eps=1e-12)."""
    p = F.normalize(prediction.float().flatten(1), p=2, dim=1).unsqueeze(1)
    t = F.normalize(target.float().flatten(1), p=2, dim=1).unsqueeze(2)
    return 1. - torch.matmul(p, t).squeeze(-1).squeeze(-1)


def validate_generation_data(model, provenance):
    """Equal array lengths alone do not certify equal physical spectral axes."""
    if provenance.get("family") != "qm9s":
        return
    stored = {**provenance.get("generation", {}), **provenance.get("config", {}).get("quantum_spectra", {})}
    for name, spec in model.config.get("generation", {}).items():
        if name not in stored:
            raise ValueError(f"No indexed quantum target: {name}")
        for key in ["shape", "axis", "unit", "fwhm", "frequency_scale", "quantity"]:
            if stored[name].get(key) != spec.get(key):
                raise ValueError(f"Quantum target protocol differs: {name}/{key}; rebuild an appropriate index")


def target_spectrum(name, data, spec):
    if name == "ms":
        start, stop = spec["axis"]
        bins = spec["shape"][0]
        if stop <= start or bins < 2:
            raise ValueError("MS output needs an increasing axis and at least two bins")
        mz, intensity = data["mz"], data["intensity"].clamp_min(0)
        index = ((mz - start) / (stop - start) * (bins - 1)).round().long()
        valid = data["valid"] & (mz >= start) & (mz <= stop)
        values = intensity.new_zeros(len(mz), bins)
        values.scatter_add_(1, index.clamp(0, bins - 1), intensity * valid)
        values = values[:, None]
    else:
        values = data["values"].float()
    if tuple(values.shape[2:]) != tuple(spec["shape"]):
        raise ValueError(f"{name} target grid {tuple(values.shape)} differs from decoder {spec['shape']}")
    mode = spec.get("normalization", "max")
    dims = tuple(range(1, values.ndim))
    if mode == "minmax":
        low = values.amin(dims, keepdim=True)
        values = (values - low) / (values.amax(dims, keepdim=True) - low).clamp_min(1e-8)
    elif mode in {"max", "sqrt_max", "massformer_log10over3_l1"}:
        values = values.clamp_min(0)
        values = values / values.amax(dims, keepdim=True).clamp_min(1e-8)
        if mode in {"sqrt_max", "massformer_log10over3_l1"}:
            values = values.sqrt()
        if mode == "massformer_log10over3_l1":
            if name != "ms":
                raise ValueError("MassFormer target transform is MS-only")
            values = massformer_log_target(values)
    elif mode != "none":
        raise ValueError(f"Unknown target normalization {mode}")
    return values


def spectrum_errors(prediction, target):
    p, t = prediction.float().flatten(1), target.float().flatten(1)
    return {"mse": (p - t).square().mean(1), "mae": (p - t).abs().mean(1),
            "cosine": F.cosine_similarity(p, t, dim=1)}


def generation_loss(model, batch, zero, cosine_weight=1., *, molecule_perturbation=None):
    from .objective import global_mean
    predictions, structural = model.generate(batch, molecule_perturbation=molecule_perturbation)
    losses, metrics = [], {}
    for name, pred in predictions.items():
        observed = batch["available"][:, model.names.index(name)]
        eligible = observed & structural
        values = zero.new_empty(0)
        if eligible.any():
            truth = target_spectrum(name, batch["inputs"][name], model.config["generation"][name])
            truth = truth[structural[observed]]
            kind = model.config["generation"][name].get("loss", "mse_cosine")
            if kind == "massformer_cosine":
                values = massformer_cosine_loss(pred[eligible], truth)
            elif kind == "mse_cosine":
                errors = spectrum_errors(pred[eligible], truth)
                values = errors["mse"] + cosine_weight * (1 - errors["cosine"])
            else:
                raise ValueError(f"Unknown generation loss {kind}")
        loss, count = global_mean(values, zero)
        if count:
            losses.append(loss)
        metrics[f"generation/{name}"], metrics[f"generation_count/{name}"] = loss.detach(), count
    return (torch.stack(losses).mean() if losses else zero), metrics


@torch.no_grad()
def evaluate_generation(model, dataset, batch_size, device):
    from .data import JointCollator, to_device
    if not model.decoders:
        raise ValueError("Checkpoint has no spectrum decoders")
    validate_generation_data(model, dataset.provenance)
    was_training = model.training
    model.eval()
    groups = {name: {} for name in model.decoders}
    records = {name: 0 for name in model.decoders}
    native_groups = {name: {} for name in model.decoders}
    try:
        loader = DataLoader(dataset, batch_size=batch_size, collate_fn=JointCollator(model.names),
                            generator=torch.Generator().manual_seed(1729))
        for batch in loader:
            batch = to_device(batch, device)
            predictions, structural = model.generate(batch)
            for name, pred in predictions.items():
                observed = batch["available"][:, model.names.index(name)]
                keep = observed & structural
                if not keep.any():
                    continue
                spec = model.config["generation"][name]
                target = target_spectrum(name, batch["inputs"][name], spec)[structural[observed]]
                log_space = spec.get("normalization") == "massformer_log10over3_l1"
                if log_space:
                    log_cosine = 1. - massformer_cosine_loss(pred[keep], target)
                    target = target_spectrum(name, batch["inputs"][name], {**spec, "normalization": "sqrt_max"})[structural[observed]]
                errors = spectrum_errors(prediction_sqrt_max(pred[keep], spec), target)
                for i, group in enumerate(batch["group_ids"][keep].tolist()):
                    acc = groups[name].setdefault(group, [0., 0., 0., 0])
                    for j, metric in enumerate(["mse", "mae", "cosine"]):
                        acc[j] += float(errors[metric][i])
                    acc[3] += 1
                    records[name] += 1
                    if log_space:
                        acc_native = native_groups[name].setdefault(group, [0., 0])
                        acc_native[0] += float(log_cosine[i])
                        acc_native[1] += 1
    finally:
        model.train(was_training)
    result = {}
    for name, rows in groups.items():
        result[name] = {"records": records[name], "molecules": len(rows),
                        "target": model.config["generation"][name]}
        for j, metric in enumerate(["mse", "mae", "cosine"]):
            result[name][metric] = sum(v[j] / v[3] for v in rows.values()) / len(rows) if rows else None
        if model.config["generation"][name].get("normalization") == "massformer_log10over3_l1":
            native = native_groups[name]
            result[name].update(metric_space="sqrt_max", prediction_conversion="inverse log10over3 then sqrt-max",
                                training_target=model.config["generation"][name],
                                target={**model.config["generation"][name], "normalization": "sqrt_max"},
                                log_cosine=sum(v[0] / v[1] for v in native.values()) / len(native) if native else None)
    return {"modalities": result, "aggregation": "mean observations per InChIKey14, then mean molecules; energies are not merged"}
