"""Opt-in optimizer for Raman physical labels; no pretraining/global changes.

Loss scaling uses one train-only scalar RMS per physical tensor, preserving
rotation symmetry and original-unit reporting. Warmup is a learning-rate
schedule, distinct from discarding timing samples. All coordinate derivatives
remain connected through Uni-Mol, including when its learning rate is smaller.
"""
from __future__ import annotations

import copy
import math

import torch

from .raman_physical_models import iter_component_chunks


FORMAT = "raman_scaled_mse_warmup_clip_v1"


def validate_settings(value):
    expected = {"format", "learning_rate", "backbone_lr_ratio", "warmup_updates", "gradient_clip_norm"}
    if not isinstance(value, dict) or set(value) != expected or value["format"] != FORMAT:
        raise ValueError("Versioned explicit Raman optimizer settings required")
    for name in ("learning_rate", "backbone_lr_ratio", "gradient_clip_norm"):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number) or number <= 0:
            raise ValueError("Invalid Raman optimizer " + name)
    if value["backbone_lr_ratio"] > 1 or value["learning_rate"] > .01:
        raise ValueError("Invalid Raman optimizer rate")
    warmup = value["warmup_updates"]
    if type(warmup) is not int or warmup < 1:
        raise ValueError("Raman optimizer needs positive, explicit LR warmup")
    return copy.deepcopy(value)


def target_rms(records, component):
    """One scalar over all selected TRAIN target elements, with no mean shift."""
    if not records:
        raise ValueError("Cannot scale empty Raman train targets")
    total = sum(float(getattr(row, component).double().square().sum()) for row in records)
    count = sum(getattr(row, component).numel() for row in records)
    result = math.sqrt(total / count)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid train-only physical RMS")
    return dict(rms=result, elements=count, records=len(records), component=component,
        split="train", operation="one_scalar_RMS_without_centering", original_units_preserved=True)


def make_optimizer(model, settings):
    settings = validate_settings(settings)
    native, heads = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (native if name.startswith("molecule.") else heads).append(parameter)
    if not native or not heads:
        raise ValueError("Expected trainable native encoder and new property modules")
    return torch.optim.Adam([
        dict(params=native, name="native", base_lr=settings["learning_rate"] * settings["backbone_lr_ratio"]),
        dict(params=heads, name="property", base_lr=settings["learning_rate"]),
    ], lr=settings["learning_rate"], amsgrad=True, weight_decay=0.)


def gradient_groups(model):
    squared = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError("Nonfinite Raman gradient: " + name)
        if name.startswith("molecule.gbf"):
            group = "native_distance"
        elif name.startswith("molecule."):
            group = "native_transformer"
        elif name.startswith("blocks."):
            group = "equivariant_blocks"
        elif name.startswith("bridge."):
            group = "bridge"
        else:
            group = "property_readout"
        value = parameter.grad.detach().double().square().sum()
        squared[group] = value if group not in squared else squared[group] + value
    return {name: math.sqrt(float(value)) for name, value in squared.items()}


def train_step(model, optimizer, batch, component, scale, settings, completed_updates):
    settings = validate_settings(settings)
    if type(completed_updates) is not int or completed_updates < 0 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid Raman training clock or scale")
    multiplier = min(1., (completed_updates + 1) / settings["warmup_updates"])
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * multiplier
    model.train()
    optimizer.zero_grad(set_to_none=True)
    target = getattr(batch, component)
    elements, raw_mse = 0, 0.
    for chunk in iter_component_chunks(model, batch, create_graph=True):
        prediction = chunk["prediction"]
        expected = target if chunk["axis"] is None else target[chunk["indices"], chunk["axis"], :]
        error = (prediction - expected) / scale
        loss = error.square().sum() / target.numel()
        if prediction.shape != expected.shape or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite or misaligned Raman scaled loss")
        loss.backward(retain_graph=bool(chunk["retain_graph"]))
        raw_mse += float(loss.detach()) * scale ** 2
        elements += expected.numel()
        del error, loss, prediction, expected, chunk
    if elements != target.numel():
        raise AssertionError("Incomplete physical tensor in Raman backward")
    norms = gradient_groups(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    return dict(update=completed_updates + 1, total_loss=raw_mse / scale ** 2,
        scaled_mse=raw_mse / scale ** 2, property_mse_original_units=raw_mse,
        target_rms=scale, elements=elements, records=batch.num_graphs,
        gradient_norm_before_clip=float(norm), gradient_norm_by_module_before_clip=norms,
        gradient_clip_norm=settings["gradient_clip_norm"],
        learning_rates={group["name"]: group["lr"] for group in optimizer.param_groups},
        record_ids=list(batch.record_id), successful_optimizer_update=True)


def evaluate_records(model, records, component, device):
    """Small train-only diagnostic macro and elementwise metrics, no selection."""
    from torch_geometric.data import Batch
    model.eval()
    rows, total_squared, total_absolute, total_count = [], 0., 0., 0
    for start in range(0, len(records), 8):
        current = records[start:start+8]
        batch = Batch.from_data_list(current).to(device)
        prediction = model(batch, create_graph=False).double()
        target = getattr(batch, component).double()
        for number, record in enumerate(current):
            left, right = (int(x) for x in batch._slice_dict[component][number:number+2])
            observed, expected = prediction[left:right], target[left:right]
            difference = observed-expected
            squared = float(difference.square().sum())
            absolute = float(difference.abs().sum())
            rows.append(dict(id=str(record.record_id), mse=squared/expected.numel(),
                mae=absolute/expected.numel(), predicted_max_abs=float(observed.abs().max()),
                finite=bool(torch.isfinite(observed).all())))
            total_squared += squared
            total_absolute += absolute
            total_count += expected.numel()
    return dict(records=len(rows), elements=total_count, mse=total_squared/total_count,
        mae=total_absolute/total_count, per_record=rows, split="train", diagnostic_only=True)
