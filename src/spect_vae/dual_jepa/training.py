from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
import random
import copy
from collections import deque
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
import yaml
from tqdm.auto import tqdm

from .data import JointDataset, JointCollator, to_device, sha256, expanded
from .model import DualJEPA
from .objective import Objective, local_only
from .mask_diagnostics import summarize_mask_diagnostics, DIAGNOSTIC_FIELDS
from .evaluation import evaluate
from .generation import evaluate_generation, validate_generation_data
from .extensions import STRUCTURES
from .mixture import MixedDataset, MixtureBatches, FullEpochBatches
from .finetuning import backward_retrieval_gradcache, evaluate_retrieval_loss, slice_joint_batch
from .representation_monitor import monitor_representations, console_geometry_text
from .monitor_control import MonitorControl
from .massformer_recipe import validate_flag, backward_flag
from .initialization import validate_external_initialization, initialize_official_dreams
from .dreams_encoder import DREAMS_LEGACY_PRECISION, DREAMS_FP32_PRECISION
from .staged_pretraining import (validate_staged_pretraining, prepare_staged_parameters,
                                staged_parameter_groups, apply_staged_phase, set_training_learning_rates)


NUMERICS_POLICY = {"geometry_layernorm": "fp64_reduction_v1",
                   "geometry_message_stability": "versioned_by_model.geometry_stability",
                   "nonfinite_guard": "more_than_20_in_last_200_attempts_by_default"}


def numerics_policy(config):
    policy = dict(NUMERICS_POLICY)
    ms = config["model"].get("encoder_configs", {}).get("ms", {})
    if ms.get("kind") == "dreams_pretrained_v1":
        policy["dreams_precision"] = ms.get("precision_policy", DREAMS_LEGACY_PRECISION)
    return policy

CONSOLE_LOSSES = (("loss", "loss"), ("A", "loss_a"), ("B", "loss_b"),
                  ("reg", "loss_reg"), ("ret", "loss_retrieval"), ("gen", "loss_generation"))


class EarlyStopping:
    """Epoch validation only; scores use the trainer's lower-is-better convention."""
    def __init__(self, config=None):
        config = config or {}
        self.patience = config.get("patience", 0)
        self.min_delta = float(config.get("min_delta", 0.))
        if (type(self.patience) is not int or self.patience < 0
                or not math.isfinite(self.min_delta) or self.min_delta < 0):
            raise ValueError("Early stopping needs nonnegative integer patience and finite min_delta >= 0")
        self.best = float("inf")
        self.bad_epochs = 0
        self.last_epoch = 0
        self.stopped = False

    def observe(self, score, epoch):
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation selection score")
        if epoch <= self.last_epoch:
            raise ValueError("Early stopping must observe each completed epoch only once")
        self.last_epoch = epoch
        if score < self.best - self.min_delta:
            self.best, self.bad_epochs = score, 0
        else:
            self.bad_epochs += 1
        self.stopped = bool(self.patience and self.bad_epochs >= self.patience)
        return self.stopped

    def state_dict(self):
        return dict(best=self.best, bad_epochs=self.bad_epochs,
                    last_epoch=self.last_epoch, stopped=self.stopped)

    def load_state_dict(self, state):
        self.best = state["best"]
        self.bad_epochs = state["bad_epochs"]
        self.last_epoch = state["last_epoch"]
        self.stopped = state["stopped"]


def validate_resume_config(config, saved, upgrade_geometry=False, update_checkpoint_interval=False,
                           upgrade_dreams_precision=False, extend_successful_updates=False,
                           saved_updates=None):
    if sum(map(bool, (upgrade_geometry, update_checkpoint_interval, upgrade_dreams_precision,
                      extend_successful_updates))) > 1:
        raise ValueError("Resume migrations cannot be combined")
    if extend_successful_updates:
        expected = copy.deepcopy(saved)
        previous = expected["training"].get("max_successful_updates")
        requested = config["training"].get("max_successful_updates")
        if (saved["data"]["purpose"] != "pretrain" or config["data"]["purpose"] != "pretrain"
                or expected["training"].get("epoch_mode") != "full_pass"
                or config["training"].get("epoch_mode") != "full_pass"
                or type(expected["training"].get("epochs")) is not int
                or expected["training"]["epochs"] <= 0):
            raise ValueError("Successful-update extension requires full-pass epoch pretraining")
        if (type(previous) is not int or previous <= 0
                or (requested is not None and (type(requested) is not int or requested <= previous))
                or type(saved_updates) is not int or not 0 <= saved_updates <= previous):
            raise ValueError("Successful-update extension requires removing or increasing the old positive cap >= saved updates")
        if requested is None and "max_successful_updates" not in config["training"]:
            expected["training"].pop("max_successful_updates")
        else:
            expected["training"]["max_successful_updates"] = requested
        # Descriptive contribution metadata must agree with the removed cap.
        # No model, data, loss, optimizer, or schedule setting may change.
        if expected["training"].get("contribution_ablation") and requested is None:
            uncapped = copy.deepcopy(expected)
            uncapped["experiment"]["budget_successful_updates"] = None
            uncapped["experiment"]["comparison_selection"] = "matched_periodic_checkpoints_10000_steps"
            if config == uncapped:
                return
        if config != expected:
            raise ValueError("Successful-update extension permits only training.max_successful_updates")
        return
    if upgrade_dreams_precision:
        expected = copy.deepcopy(saved)
        ms = expected["model"].get("encoder_configs", {}).get("ms", {})
        if (ms.get("kind") != "dreams_pretrained_v1"
                or ms.get("precision_policy", DREAMS_LEGACY_PRECISION) != DREAMS_LEGACY_PRECISION
                or saved["data"]["purpose"] != "pretrain"
                or saved["training"].get("epoch_mode") != "full_pass"
                or saved["training"].get("selection_metric", "monitor_loss") != "monitor_loss"):
            raise ValueError("DreaMS precision migration requires legacy native full-pass pretraining")
        ms["precision_policy"] = DREAMS_FP32_PRECISION
        if config != expected:
            raise ValueError("DreaMS precision migration permits only ms.precision_policy=local_fp32_v1")
        return
    if update_checkpoint_interval:
        if upgrade_geometry:
            raise ValueError("Cannot combine checkpoint interval and geometry migrations")
        expected = copy.deepcopy(saved)
        if (expected["training"].get("epoch_mode") != "full_pass"
                or config["training"].get("epoch_mode") != "full_pass"):
            raise ValueError("Checkpoint interval migration requires full-pass training")
        expected["training"]["step_checkpoint_interval"] = config["training"].get("step_checkpoint_interval", 0)
        if config != expected:
            raise ValueError("Checkpoint interval migration permits only training.step_checkpoint_interval")
        return
    if not upgrade_geometry:
        if config != saved:
            raise ValueError("Resume requires identical config")
        return
    expected = copy.deepcopy(saved)
    if expected["model"].get("geometry_stability", "legacy") != "legacy":
        raise ValueError("Geometry upgrade requires a legacy source checkpoint")
    if "geometry" not in expected["model"]["modalities"]:
        raise ValueError("Geometry upgrade requires a geometry encoder")
    expected["model"]["geometry_stability"] = "rms_v1"
    if config != expected:
        raise ValueError("Geometry migration permits only model.geometry_stability= rms_v1")


def preserve_dreams_resume_best(source_checkpoint, output, payload, config):
    """Carry historical validation-best; tensor/optimizer/RNG state is unchanged.

    Selection used FP32 eval, where the precision policies are equivalent. If
    the best predates migration, upgrade its metadata explicitly in a NEW file.
    Subsequent ordinary resumes of this experiment also carry the same best.
    """
    if not math.isfinite(payload["best_monitor"]):
        return None
    source = expanded(source_checkpoint).parent / "checkpoint_best.pt"
    if not source.is_file():
        raise ValueError("DreaMS continuation requires the source checkpoint_best.pt")
    prior = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if (prior.get("format") != payload["format"] or prior["best_monitor"] != payload["best_monitor"]
            or prior["data_sha256"] != payload["data_sha256"] or prior["world_size"] != payload["world_size"]):
        raise ValueError("Source best does not match the resumed run")
    legacy = prior["config"] != config
    validate_resume_config(config, prior["config"], upgrade_dreams_precision=legacy)
    report = {"source": str(source), "source_sha256": sha256(source),
              "score": prior["best_monitor"], "cursor": list(prior["cursor"]),
              "update": int(prior["model"]["updates"]), "selection_precision": "fp32_eval",
              "weights_optimizer_rng_unchanged": True, "metadata_upgraded": legacy}
    destination = output / "checkpoint_best.pt"
    if legacy:
        prior["config"] = copy.deepcopy(config)
        prior["numerics_policy"] = numerics_policy(config)
        prior.setdefault("checkpoint_metadata_migrations", []).append({
            "kind": "dreams_precision_legacy_to_local_fp32_v1", **report})
        prior.setdefault("training_control", {}).setdefault("resume_policy_changes", []).append({
            "kind": "dreams_precision_legacy_to_local_fp32_v1",
            "from": DREAMS_LEGACY_PRECISION, "to": DREAMS_FP32_PRECISION,
            "source_checkpoint_sha256": report["source_sha256"], "cursor": report["cursor"],
            "update": report["update"], "best_metadata_only": True,
            "cleared_nonfinite_history": {"attempts": len(prior.get("nonfinite_history", [])),
                                          "skips": sum(prior.get("nonfinite_history", []))}})
        prior["nonfinite_history"] = []
        temporary = destination.with_suffix(".tmp")
        torch.save(prior, temporary)
        os.replace(temporary, destination)
    else:
        shutil.copy2(source, destination)
    return report


def preserve_successful_updates_resume_best(source_checkpoint, output, payload, config):
    """Carry the existing best into a new budget continuation without changing its state.

    Only the explicit budget metadata changes. The saved selection score, model,
    EMA, Adam/scaler, per-rank RNG, cursor, and early-stopping state stay intact.
    A later ordinary resume sees the new cap in both last and best checkpoints.
    """
    validate_resume_config(config, payload["config"], extend_successful_updates=True,
                           saved_updates=int(payload["model"]["updates"]))
    if not math.isfinite(payload["best_monitor"]):
        return None
    source = expanded(source_checkpoint).parent / "checkpoint_best.pt"
    if not source.is_file():
        raise ValueError("Successful-update extension requires the source checkpoint_best.pt")
    prior = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if (prior.get("format") != payload["format"] or prior["best_monitor"] != payload["best_monitor"]
            or prior["data_sha256"] != payload["data_sha256"] or prior["world_size"] != payload["world_size"]
            or prior["config"] != payload["config"]
            or int(prior["model"]["updates"]) > int(payload["model"]["updates"])
            or tuple(prior["cursor"]) > tuple(payload["cursor"])):
        raise ValueError("Source best does not match the resumed pretraining run")
    previous = payload["config"]["training"]["max_successful_updates"]
    requested = config["training"].get("max_successful_updates")
    report = {"source": str(source), "source_sha256": sha256(source),
              "source_checkpoint_sha256": sha256(source_checkpoint),
              "from": previous, "to": requested,
              "score": prior["best_monitor"], "cursor": list(prior["cursor"]),
              "update": int(prior["model"]["updates"]),
              "weights_optimizer_rng_unchanged": True, "metadata_upgraded": True}
    prior["config"] = copy.deepcopy(config)
    prior.setdefault("checkpoint_metadata_migrations", []).append({
        "kind": "max_successful_updates_extension", **report})
    prior.setdefault("training_control", {}).setdefault("resume_policy_changes", []).append({
        "kind": "max_successful_updates_extension", **report, "best_metadata_only": True})
    destination = output / "checkpoint_best.pt"
    if destination.exists():
        raise FileExistsError(f"Refusing to replace inherited best: {destination}")
    temporary = destination.with_suffix(".tmp")
    torch.save(prior, temporary)
    os.replace(temporary, destination)
    return report


def reset_geometry_optimizer(model, optimizer):
    removed = 0
    for name, parameter in model.named_parameters():
        if name.startswith("online.geometry.") and parameter in optimizer.state:
            del optimizer.state[parameter]
            removed += 1
    return removed


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EpochBatches:
    """Deterministic disjoint global batches; no DistributedSampler padding duplicates.

    Optionally retain a ragged global tail. Distributed empty-rank placeholders
    must be removed from supervision by the pure-generation trainer. Resume starts
    at the saved global batch offset; preprocessing is deterministic.
    """
    def __init__(self, size, batch_size, rank, world, seed, epoch, offset=0, drop_last=True):
        order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        global_size = batch_size * world
        end = size - global_size + 1 if drop_last else size
        self.batches = []
        for start in range(0, end, global_size):
            group = order[start:start + global_size]
            # Balanced tail shards. Empty ranks load one transport placeholder;
            # the generation trainer removes its availability before forward.
            shard = group[len(group) * rank // world:len(group) * (rank + 1) // world]
            self.batches.append(shard or [group[0]])
        self.batches = self.batches[offset:]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def generation_batch_counts(size, batch_size, world, rank, offset):
    total = min(batch_size * world, size - offset * batch_size * world)
    local = total * (rank + 1) // world - total * rank // world
    return local, total


def validate_generation_redistribution(config, saved, old_world, world):
    """Only redistribute the same global generation batches, never reset training."""
    cfg, old = config["training"], saved["training"]
    if old_world == world or world < 1 or old_world < 1:
        raise ValueError("Redistribution requires a changed positive world size")
    for candidate in (config, saved):
        t = candidate["training"]
        if (candidate["data"]["purpose"] != "finetune" or not t.get("epochs")
                or t.get("epoch_mode", "sampled") != "sampled" or t.get("drop_last", True)
                or not t.get("generation_weight", 0) or t.get("gradient_cache", False)
                or any(t.get(k, d) for k, d in [("a_weight", 1), ("b_weight", 1),
                                               ("reg_weight", .01), ("retrieval_weight", 0)])):
            raise ValueError("Redistribution requires pure generation with complete downstream epochs")
    if old["batch_size"] * old_world != cfg["batch_size"] * world:
        raise ValueError("Redistribution must preserve the effective global batch")
    if world > 1 and cfg.get("microbatch_size", cfg["batch_size"]) != cfg["batch_size"]:
        raise ValueError("Distributed generation uses one forward per local batch")
    expected = copy.deepcopy(saved)
    for key in ("batch_size", "microbatch_size"):
        if key in cfg:
            expected["training"][key] = cfg[key]
        else:
            expected["training"].pop(key, None)
    # Pin the old effective validation batch explicitly when training shards
    # change. Adding this key preserves behavior; changing its value is rejected.
    old_evaluation = old.get("evaluation_batch_size", old.get("microbatch_size", old["batch_size"]))
    if "evaluation_batch_size" in cfg and cfg["evaluation_batch_size"] == old_evaluation:
        expected["training"]["evaluation_batch_size"] = old_evaluation
    if expected != config:
        raise ValueError("Redistribution permits only training batch changes and an equivalent explicit validation batch")
    if old.get("evaluation_batch_size", old.get("microbatch_size", old["batch_size"])) != cfg.get(
            "evaluation_batch_size", cfg.get("microbatch_size", cfg["batch_size"])):
        raise ValueError("Redistribution must preserve validation batch layout")


def serial_metrics(metrics):
    return {key: float(value) if isinstance(value, torch.Tensor) else value for key, value in metrics.items()}


def optimizer_from_config(model, cfg):
    kind = cfg.get("optimizer", "adamw")
    if kind not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    decay = cfg.get("weight_decay", .01)
    if cfg.get("encoder_schedule"):
        groups = staged_parameter_groups(model, cfg)
    elif "encoder_weight_decay" in cfg or "head_weight_decay" in cfg:
        groups = [dict(params=[p for n, p in model.named_parameters()
                               if p.requires_grad and n.startswith("online.")],
                       weight_decay=cfg.get("encoder_weight_decay", decay), name="online_encoders"),
                  dict(params=[p for n, p in model.named_parameters()
                               if p.requires_grad and not n.startswith("online.")],
                       weight_decay=cfg.get("head_weight_decay", decay), name="other_trainable_parameters")]
        groups = [group for group in groups if group["params"]]
    else:
        groups = [p for p in model.parameters() if p.requires_grad]
    optimizer_type = torch.optim.Adam if kind == "adam" else torch.optim.AdamW
    return optimizer_type(groups, lr=cfg.get("lr", 1e-4), weight_decay=decay)


def scheduled_learning_rate(cfg, step, total):
    """Clock advances only after successful updates; legacy defaults stay exact."""
    base = float(cfg.get("lr", 1e-4))
    schedule = cfg.get("lr_schedule", "cosine")
    if schedule == "cosine":
        warmup = cfg.get("warmup_updates", 1000)
        factor = min(1., (step + 1) / max(1, warmup)) * .5 * (1 + math.cos(math.pi * min(1., step / max(1, total))))
        return base * factor
    if schedule == "constant":
        return base
    if schedule != "linear":
        raise ValueError("lr_schedule must be cosine, linear or constant")
    fraction = float(cfg.get("warmup_fraction", 0.))
    if not 0 <= fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    warmup = int(total * fraction) if fraction else int(cfg.get("warmup_updates", 0))
    if not 0 <= warmup < total:
        raise ValueError("Linear warmup must be shorter than the complete training budget")
    end = float(cfg.get("lr_end", 0.))
    if not 0 <= end <= base:
        raise ValueError("lr_end must be between zero and the peak learning rate")
    current = step + 1
    if warmup and current <= warmup:
        return base * current / warmup
    remaining = max(0., (total - current) / max(1, total - warmup))
    return end + (base - end) * remaining


def training_amp_dtype(cfg, device):
    precision = cfg.get("precision")
    if precision is None:
        return torch.float16 if cfg.get("amp", True) and device.type == "cuda" else None
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16")
    if device.type != "cuda":
        return None
    return {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def backward_generation_microbatches(objective, batch, device, microbatch_size, scaler, amp_dtype):
    """Sample-weighted generation gradient, with a complete eligible logical batch.

    Unlike contrastive loss, one-modality per-record generation has no negative
    set. Reject partially paired or multi-head data instead of silently changing
    loss denominators when splitting a batch.
    """
    model, cfg = objective.model, objective.config
    if len(model.decoders) != 1:
        raise ValueError("Generation microbatching requires exactly one generation head")
    name = next(iter(model.decoders))
    available = batch["available"]
    structural = available[:, [j for j, n in enumerate(model.names) if n in STRUCTURES]].any(1)
    if not bool((structural & available[:, model.names.index(name)]).all()):
        raise ValueError("Generation logical batch must be completely structure/target paired")
    size, aggregate = len(available), {}
    for start in range(0, size, microbatch_size):
        stop = min(size, start + microbatch_size)
        micro = to_device(slice_joint_batch(batch, start, stop, model.names), device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, metrics = objective(micro)
        scaler.scale(loss * ((stop - start) / size)).backward()
        for key, value in serial_metrics(metrics).items():
            weight = 1. if key.startswith("generation_count/") else (stop - start) / size
            aggregate[key] = aggregate.get(key, 0.) + value * weight
        del micro, loss
    aggregate.update(generation_microbatches=math.ceil(size / microbatch_size),
                     generation_logical_records=size, generation_microbatch_size=microbatch_size)
    return torch.tensor(aggregate["loss"], device=device), aggregate


def console_losses(metrics):
    """Unweighted loss terms; `loss` is the objective's weighted total."""
    return {label: format(metrics.get(key, 0.), ".6g") for label, key in CONSOLE_LOSSES}


def console_loss_text(metrics):
    text = " ".join(f"{label}={value}" for label, value in console_losses(metrics).items())
    if "a_weight_effective" in metrics:
        text += f" Aw={float(metrics['a_weight_effective']):.6g} weighted_A={float(metrics['loss_a_weighted']):.6g}"
    return text


def step_tag(epoch, offset):
    """Human-readable one-based epoch, exact attempted step within the epoch."""
    suffix = f"{offset // 1000}k" if offset and offset % 1000 == 0 else f"{offset}step"
    return f"{epoch + 1}e_{suffix}"


def training_progress(epoch, offset, batches_per_epoch):
    return {"epoch": epoch + 1, "epoch_index": epoch, "epoch_step": offset,
            "global_step": epoch * batches_per_epoch + offset,
            "steps_per_epoch": batches_per_epoch, "step_tag": step_tag(epoch, offset),
            "epoch_complete": offset == batches_per_epoch}


def checkpoint_alias(source, destination):
    """Atomically replace an alias; saves never write through existing hardlinks."""
    temporary = destination.with_suffix(".link.tmp")
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def validation(objective, dataset, batch_size, max_batches, device, phase_trace=None):
    if isinstance(dataset, MixedDataset):
        reports = []
        # Subsets retain the parent's physical-axis adapter and source identity.
        from torch.utils.data import Subset
        for j, child in enumerate(dataset.datasets):
            order = torch.randperm(len(child), generator=torch.Generator().manual_seed(1729+j))
            subset = Subset(dataset, (order+dataset.offsets[j]).tolist())
            reports.append(validation(objective, subset, batch_size, max_batches, device, phase_trace))
        result = {}
        for name, weight, report in zip(dataset.names, dataset.weights, reports):
            for key, value in report.items():
                # Source-specific mask distributions cannot be combined by
                # averaging their quantiles or counts with source weights.
                if not key.startswith("mask_global/"):
                    result[key] = result.get(key, 0.) + float(weight)*value
                result[f"source/{name}/{key}"] = value
        return result
    # Rank zero alone, complete monitor subset, fixed corruption RNG; no DDP collectives.
    saved = rng_state()
    was_training = objective.training
    objective.eval()
    seed_all(1729)
    sums, batches, mask_batches = {}, 0, {}
    generator = torch.Generator().manual_seed(1729)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=JointCollator(objective.model.names),
                        generator=generator)
    try:
        with torch.no_grad(), local_only():
            iterator = iter(loader)
            while True:
                with (phase_trace.phase("validation_fetch", batch=batches + 1) if phase_trace else nullcontext()):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break
                with (phase_trace.phase("validation_forward", batch=batches + 1) if phase_trace else nullcontext()):
                    _, metrics = objective(to_device(batch, device))
                    for key, value in serial_metrics(metrics).items():
                        if not key.startswith("mask_global/"):
                            sums[key] = sums.get(key, 0.) + value
                    for name, diagnostics in objective.last_mask_diagnostics.items():
                        entries = mask_batches.setdefault(name, [])
                        if diagnostics is not None:
                            entries.append({key: diagnostics[key].detach().cpu() for key in DIAGNOSTIC_FIELDS})
                batches += 1
                if max_batches and batches >= max_batches:
                    break
    finally:
        restore_rng(saved)
        objective.train(was_training)
    # Fixed batch layout is part of config. This is an internal monitor, not retrieval evaluation.
    result = {key: value / max(1, batches) for key, value in sums.items()}
    for name, entries in mask_batches.items():
        combined = ({key: torch.cat([entry[key] for entry in entries]) for key in DIAGNOSTIC_FIELDS}
                    if entries else None)
        summary = summarize_mask_diagnostics(combined, torch.device("cpu"), distributed=False)
        result.update({f"mask_global/{name}/{key}": value for key, value in summary.items()})
    return result


def save_checkpoint(path, model, optimizer, scaler, config, data_hash, cursor, best, states, world, initialization,
                    nonfinite_history=(), training_control=None):
    payload = {"format": model.format_version, "model": model.state_dict(), "config": config,
               "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
               "data_sha256": data_hash, "cursor": cursor, "best_monitor": best,
               "rng_by_rank": states, "world_size": world, "initialization": initialization,
               "torch_version": torch.__version__, "numerics_policy": numerics_policy(config),
               "nonfinite_history": list(nonfinite_history)}
    if training_control is not None:
        payload["training_control"] = training_control
        if "progress" in training_control:
            payload["training_progress"] = training_control["progress"]
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != DualJEPA.format_version:
        raise ValueError("Not a dual JEPA first-version checkpoint")
    model = DualJEPA(payload["config"]["model"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


def initialize_backbone(model, source, *, replace_molecule=False, native_molecule_only=False):
    """Keep existing modalities/backbone exact; new encoders/heads explicitly random."""
    if native_molecule_only:
        if (replace_molecule or model.generation_readout != 'molecule_native_v1'
                or source.encoder_settings['molecule'] != model.encoder_settings['molecule']
                or source.config['modalities']['molecule'] != model.config['modalities']['molecule']):
            raise ValueError('Native molecule transfer requires identical Uni-Mol inputs/architecture and native readout')
        # Other pretrained modalities do not participate in this downstream path.
        # Keep destination construction identical across the paired experiments.
        loaded = 0
        for destination, origin in ((model.online['molecule'], source.online['molecule']),
                                    (model.teacher['molecule'], source.teacher['molecule'])):
            state = origin.state_dict()
            if not all(torch.isfinite(v).all() for v in state.values()):
                raise ValueError('Nonfinite pretrained molecule encoder')
            destination.load_state_dict(state, strict=True)
            loaded += len(state)
        return dict(loaded_tensors=loaded, replaced_molecule=False,
                    new_generation_heads=list(model.decoders), new_modalities=[],
                    policy='native_molecule_only_v1', transferred_modalities=['molecule'],
                    ignored_source_modalities=[n for n in source.names if n != 'molecule'],
                    decoder_policy='random independent downstream heads')
    for key in ["width", "latent", "heads", "layers", "local_layers", "cross_layers", "dropout"]:
        if source.config.get(key) != model.config.get(key):
            raise ValueError(f"Pretraining backbone mismatch: {key}")
    if source.config.get("geometry_stability", "legacy") != model.config.get("geometry_stability", "legacy"):
        raise ValueError("Pretrained geometry stability version differs")
    if source.cross_conditioning != model.cross_conditioning:
        raise ValueError("Pretrained cross-modality condition protocol differs")
    if not set(source.names).issubset(model.names):
        raise ValueError("Do not remove pretrained modalities during independent fine-tuning")
    if replace_molecule and (model.encoder_settings['molecule']['kind']!='unimol_v1'
                             or source.encoder_settings['molecule']['kind']!='graph'):
        raise ValueError('Explicit molecule replacement supports graph -> Uni-Mol only')
    for name in source.names:
        if replace_molecule and name=='molecule':
            continue
        if source.config["modalities"][name] != model.config["modalities"][name]:
            raise ValueError(f"Pretrained modality preprocessing differs: {name}")
        if source.encoder_settings[name] != model.encoder_settings[name]:
            raise ValueError(f"Pretrained encoder architecture differs: {name}")
    target = model.state_dict()
    loaded = []
    for key, value in source.state_dict().items():
        if replace_molecule and key.startswith(('online.molecule.','teacher.molecule.','local_predictors.molecule.')):
            continue
        if key.startswith("decoders.") or key == "updates":
            continue
        if key in {"modality_embedding", "hidden_embedding"}:
            for j, name in enumerate(source.names):
                target[key][model.names.index(name)] = value[j]
        else:
            destination = key
            if key.startswith("cross_out."):
                _, index, suffix = key.split(".", 2)
                destination = f"cross_out.{model.names.index(source.names[int(index)])}.{suffix}"
            if destination not in target or target[destination].shape != value.shape:
                raise ValueError(f"Incompatible pretrained tensor: {key}")
            target[destination] = value
        loaded.append(key)
    model.load_state_dict(target)
    return {"loaded_tensors": len(loaded), "replaced_molecule": replace_molecule,
            "new_modalities": sorted(set(model.names) - set(source.names)),
            "new_generation_heads": list(model.decoders), "decoder_policy": "random independent downstream heads"}


def main():
    parser = argparse.ArgumentParser(description="First-version online dual JEPA training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True, help="Must be a NEW run directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", help="Resume all state into a new run directory")
    parser.add_argument("--redistribute-generation", action="store_true",
                        help="Explicit generation resume on a new world size with the same global batch")
    parser.add_argument("--update-checkpoint-interval", action="store_true",
                        help="Explicit full-pass resume: permit only the permanent snapshot interval to change")
    parser.add_argument("--upgrade-geometry-stability", action="store_true",
                        help="Explicit legacy->rms_v1 migration; reset geometry optimizer moments and best score")
    parser.add_argument("--upgrade-dreams-precision", action="store_true",
                        help="Explicit DreaMS local FP32 migration; preserve training state and carry FP32-eval best")
    parser.add_argument("--extend-successful-updates", action="store_true",
                        help="Explicit full-pass pretraining resume: increase or remove only the successful-update cap, preserving epoch schedules and best")
    parser.add_argument("--initialize", help="New independent fine-tuning run from a pretraining checkpoint")
    parser.add_argument("--initialize-unimol", help="Official Uni-Mol weights; optionally replace molecule encoder from --initialize")
    parser.add_argument("--initialize-dreams", help="Official DreaMS SSL weights for dreams_pretrained_v1; fresh run only")
    parser.add_argument("--stop-after", type=int, default=0, help="Bounded execution check; does not change schedules")
    parser.add_argument("--monitor-control-timeout-seconds", type=float, default=0.,
                        help="Opt-in execution-only CPU/Gloo deadline for rank-zero monitor work; 0 preserves legacy control")
    parser.add_argument("--monitor-heartbeat-seconds", type=float, default=60.,
                        help="Execution-only plain monitor heartbeat interval; no periodic stack traversal")
    args = parser.parse_args()
    if args.stop_after < 0:
        parser.error("--stop-after must be nonnegative")
    if (not math.isfinite(args.monitor_control_timeout_seconds) or args.monitor_control_timeout_seconds < 0
            or not math.isfinite(args.monitor_heartbeat_seconds) or args.monitor_heartbeat_seconds <= 0):
        parser.error("Monitor timeout must be finite/nonnegative and heartbeat finite/positive")
    if args.resume and args.initialize:
        parser.error("--resume and --initialize are mutually exclusive")
    if args.initialize_unimol and args.resume:
        parser.error('--initialize-unimol cannot be combined with --resume')
    if args.redistribute_generation and (not args.resume or args.upgrade_geometry_stability
                                        or args.update_checkpoint_interval or args.upgrade_dreams_precision
                                        or args.extend_successful_updates):
        parser.error("--redistribute-generation requires --resume and cannot combine with other migrations")
    if args.upgrade_geometry_stability and not args.resume:
        parser.error("--upgrade-geometry-stability requires --resume")
    if args.update_checkpoint_interval and (not args.resume or args.upgrade_geometry_stability):
        parser.error("--update-checkpoint-interval requires --resume and cannot combine with geometry migration")
    if args.upgrade_dreams_precision and (not args.resume or args.upgrade_geometry_stability
                                         or args.update_checkpoint_interval):
        parser.error("--upgrade-dreams-precision requires --resume and cannot combine with other migrations")
    if args.extend_successful_updates and (not args.resume or args.upgrade_geometry_stability
                                           or args.update_checkpoint_interval or args.upgrade_dreams_precision):
        parser.error("--extend-successful-updates requires --resume and cannot combine with other migrations")
    config = yaml.safe_load(Path(args.config).read_text())
    if config['training'].get('molecule_initialization')=='official_unimol_v1' and not (args.initialize_unimol or args.resume):
        parser.error('This experiment requires explicit official Uni-Mol initialization or its own resume')
    cfg = config["training"]
    encoder_schedule = validate_staged_pretraining(config)
    save_initial = cfg.get("save_initial_checkpoint", False)
    if type(save_initial) is not bool or (save_initial and encoder_schedule is None):
        raise ValueError("save_initial_checkpoint is an opt-in protected B-only baseline")
    initialization_policy = validate_external_initialization(
        config, unimol=args.initialize_unimol, dreams=args.initialize_dreams,
        resume=args.resume, local_checkpoint=args.initialize)
    representation_samples = cfg.get("representation_monitor_samples", 0)
    if type(representation_samples) is not int or not 0 <= representation_samples <= 64:
        raise ValueError("representation_monitor_samples must be an integer from 0 to 64")
    if representation_samples and config["data"]["purpose"] != "pretrain":
        raise ValueError("Representation monitoring is restricted to pretraining internal-monitor data")
    epoch_mode = cfg.get("epoch_mode", "sampled")
    if epoch_mode not in {"sampled", "full_pass"}:
        raise ValueError("training.epoch_mode must be sampled or full_pass")
    full_pass = epoch_mode == "full_pass"
    validation_interval = cfg.get("validation_interval_steps", 1000)
    if full_pass and (type(validation_interval) is not int or validation_interval <= 0):
        raise ValueError("validation_interval_steps must be a positive integer")
    if full_pass and "mixture_steps_per_epoch" in cfg:
        raise ValueError("Full-pass epochs cannot specify mixture_steps_per_epoch")
    step_checkpoint_interval = cfg.get("step_checkpoint_interval", 0)
    if type(step_checkpoint_interval) is not int or step_checkpoint_interval < 0:
        raise ValueError("step_checkpoint_interval must be a nonnegative integer")
    if not full_pass and ("validation_interval_steps" in cfg or step_checkpoint_interval):
        raise ValueError("Step validation/snapshots require epoch_mode=full_pass")
    max_epochs = cfg.get("epochs")
    max_successful_updates = cfg.get('max_successful_updates')
    if max_successful_updates is not None and (type(max_successful_updates) is not int or max_successful_updates <= 0
                                              or max_epochs is None or not full_pass):
        raise ValueError('max_successful_updates requires positive cap with full-pass epochs')
    if max_epochs is not None and (type(max_epochs) is not int or max_epochs <= 0 or "updates" in cfg):
        raise ValueError("Use positive training.epochs OR training.updates, never both")
    early = EarlyStopping(cfg.get("early_stopping"))
    if early.patience and max_epochs is None:
        raise ValueError("Early stopping requires epoch training and complete epoch validation")
    recovery_interval = cfg.get("last_save_interval_updates", 0)
    if type(recovery_interval) is not int or recovery_interval < 0:
        raise ValueError("last_save_interval_updates must be a nonnegative integer")
    snapshot_interval = cfg.get("checkpoint_every_epochs", 0)
    if not isinstance(snapshot_interval, int) or snapshot_interval < 0:
        raise ValueError("checkpoint_every_epochs must be a nonnegative integer")
    last_filename = cfg.get("last_checkpoint_name", "checkpoint_latest.pt")
    if last_filename not in {"checkpoint_latest.pt", "checkpoint_last.pt"}:
        raise ValueError("Unsupported last checkpoint filename")
    selection = cfg.get("selection_metric", "retrieval_top1" if config["data"]["purpose"] == "finetune" and cfg.get("retrieval_weight", 0) > 0 else "monitor_loss")
    if selection not in {"monitor_loss", "validation_loss", "retrieval_top1", "retrieval_mrr", "generation_cosine", "generation_mse"}:
        raise ValueError("Unknown checkpoint selection metric")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    batch_size = cfg.get("batch_size", 16)
    microbatch_size = cfg.get("microbatch_size", batch_size)
    gradient_cache = cfg.get("gradient_cache", False)
    drop_last = cfg.get("drop_last", True)
    if (type(batch_size) is not int or batch_size <= 0 or type(microbatch_size) is not int
            or not 0 < microbatch_size <= batch_size or type(drop_last) is not bool
            or type(gradient_cache) is not bool):
        raise ValueError("Invalid logical/microbatch size, gradient_cache or drop_last")
    microbatched = microbatch_size < batch_size
    pure_retrieval = bool(cfg.get("retrieval_weight", 0) > 0 and
        not any(cfg.get(k, d) for k, d in [("a_weight", 1), ("b_weight", 1), ("reg_weight", .01), ("generation_weight", 0)]))
    pure_generation = bool(cfg.get("generation_weight", 0) > 0 and
        not any(cfg.get(k, d) for k, d in [("a_weight", 1), ("b_weight", 1), ("reg_weight", .01), ("retrieval_weight", 0)]))
    generation_readout = config["model"].get("generation_readout", "cross_cls_v1")
    transfer_policy = cfg.get('pretrained_transfer', 'all_backbone_v1')
    if transfer_policy not in {'all_backbone_v1', 'native_molecule_only_v1'}:
        raise ValueError('Unknown pretrained transfer policy')
    if transfer_policy == 'native_molecule_only_v1' and (
            generation_readout != 'molecule_native_v1' or config['data']['purpose'] != 'finetune'
            or not pure_generation):
        raise ValueError('Native-only transfer is restricted to supervised native molecule fine-tuning')
    if generation_readout in {"molecule_global_v1", "molecule_native_v1"}:
        if config["data"]["purpose"] != "finetune" or not pure_generation:
            raise ValueError("Direct molecule readout is restricted to pure supervised generation fine-tuning")
        if generation_readout == "molecule_global_v1" and args.initialize:
            raise ValueError("Direct Uni-Mol ablation cannot initialize from a local JEPA checkpoint")
        if generation_readout == "molecule_native_v1" and (
                not (args.initialize or args.resume) or args.initialize_unimol or args.initialize_dreams):
            raise ValueError("Adapted Uni-Mol native readout requires local pretraining transfer or its own resume")
    distributed_generation = (world > 1 and pure_generation and not microbatched and not gradient_cache
                             and not full_pass and config["data"]["purpose"] == "finetune"
                             and max_epochs is not None)
    if microbatched or gradient_cache or not drop_last or selection == "validation_loss":
        if (world != 1 and not distributed_generation) or full_pass or config["data"]["purpose"] != "finetune" or max_epochs is None:
            raise ValueError("Logical microbatches/tail/full validation loss require single-process downstream epoch training")
        if not (pure_generation or pure_retrieval):
            raise ValueError("Logical microbatches require a pure generation or pure retrieval objective")
    if (gradient_cache and not pure_retrieval) or (microbatched and pure_retrieval and not gradient_cache):
        raise ValueError("Contrastive microbatches require GradCache to retain the complete negative set")
    if selection == "validation_loss" and not pure_retrieval:
        raise ValueError("Complete validation_loss selection currently supports pure retrieval only")
    amp_dtype = training_amp_dtype(cfg, device)
    flag_settings = validate_flag(config, pure_generation=pure_generation, microbatched=microbatched,
                                  gradient_cache=gradient_cache, amp_dtype=amp_dtype)
    evaluation_batch_size = cfg.get("evaluation_batch_size", microbatch_size)
    if type(evaluation_batch_size) is not int or evaluation_batch_size <= 0:
        raise ValueError("evaluation_batch_size must be a positive integer")
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    output = expanded(args.output)
    # Check on every rank before any rank creates the directory.
    exists = [output.exists() if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(exists, src=0)
    if exists[0]:
        raise FileExistsError(f"Refusing existing run directory: {output}")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    seed_all(cfg.get("seed", 42))
    modalities = config["model"]["modalities"]
    train_data = JointDataset(args.index, "train", modalities, source_root=config["data"].get("source_root"))
    val_data = JointDataset(args.index, "val", modalities, source_root=config["data"].get("source_root")) if rank == 0 else None
    if isinstance(train_data, MixedDataset):
        declared = config["data"].get("members", [])
        bound = train_data.provenance["members"]
        if len(declared) != len(bound) or any(any(saved.get(k) != v for k,v in item.items())
                                           for item,saved in zip(declared,bound)):
            raise ValueError("Mixture members/weights differ from bound index; build a new mixture manifest")
        if config["data"].get("ir_alignment") != train_data.provenance["ir_alignment"]:
            raise ValueError("Mixture physical-axis policy differs from index")
    if full_pass and config["data"]["purpose"] != "pretrain":
        raise ValueError("full_pass mode is for pretraining; downstream epoch semantics are unchanged")
    if max_epochs is not None and not full_pass and (isinstance(train_data, MixedDataset) or config["data"]["purpose"] != "finetune"):
        raise ValueError("Full-epoch mode requires a single-source downstream training index")
    if early.patience and selection == "monitor_loss":
        raise ValueError("Downstream early stopping requires a complete validation task metric")
    if train_data.provenance["purpose"] != config["data"]["purpose"]:
        raise ValueError("Index purpose differs from config")
    if config["data"]["purpose"] == "pretrain" and args.initialize:
        raise ValueError("Strict pretraining is randomly initialized; use --resume only for its own continuation")
    data_hash = sha256(expanded(args.index) / "provenance.json")
    model = DualJEPA(config["model"]).to(device)
    prepare_staged_parameters(model, cfg)
    validate_generation_data(model, train_data.provenance)
    if val_data is not None:
        validate_generation_data(model, val_data.provenance)
    initialization = {"kind": "random_online_encoders"}
    if args.initialize:
        # Keep the large source model/optimizer on CPU and release immediately.
        # Only the independently initialized destination needs GPU residency.
        source, source_state = load_model(args.initialize, "cpu")
        if source_state["config"]["data"]["purpose"] != "pretrain":
            raise ValueError("Independent downstream adaptation must initialize from pretraining, not another fine-tuning task")
        transfer = initialize_backbone(model, source, replace_molecule=bool(args.initialize_unimol),
                                      native_molecule_only=transfer_policy == 'native_molecule_only_v1')
        model.updates.zero_()
        initialization = {"kind": "local_dual_jepa_pretraining", "checkpoint_sha256": sha256(args.initialize),
                          "pretraining_data_sha256": source_state["data_sha256"],
                          "pretraining_updates": int(source.updates),
                          "source_initialization": source_state["initialization"], "transfer": transfer}
        del source, source_state
    if args.initialize_unimol:
        report=model.online['molecule'].load_official(args.initialize_unimol,cfg.get('unimol_pretrained_sha256'))
        model.teacher['molecule'].load_state_dict(model.online['molecule'].state_dict(),strict=True)
        initialization.update(kind=('official_unimol_direct_ms_generation' if generation_readout == 'molecule_global_v1'
                                    else 'local_jepa_with_official_unimol_molecule' if args.initialize
                                    else 'official_unimol_with_random_jepa'),unimol=report,
                              molecular_pretraining_overlap='not audited; not a strict clean JEPA pretraining comparison')
    if args.initialize_dreams:
        report = initialize_official_dreams(model, args.initialize_dreams, cfg.get('dreams_pretrained_sha256'))
        initialization.update(kind=('official_unimol_and_dreams_with_random_jepa' if args.initialize_unimol
                                    else 'official_dreams_with_random_jepa'), dreams=report,
                              ms_pretraining_overlap='External DreaMS pretraining pool has not been audited against downstream molecules')
    if config['data']['purpose'] == 'pretrain' and initialization_policy == 'external_encoders_v1':
        initialization.update(pretraining_policy=initialization_policy,
                              external_pretraining_overlap_audited=False)
    objective = Objective(model, cfg).to(device)
    optimizer = optimizer_from_config(model, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    epoch, offset, best = 0, 0, float("inf")
    saved_rng = None
    nonfinite_history = deque(maxlen=cfg.get("nonfinite_window", 200))
    resume_policy_changes = []
    inherited_best = None
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if payload.get("format") != model.format_version:
            raise ValueError("Resume requires identical format")
        if args.redistribute_generation:
            validate_generation_redistribution(config, payload["config"], payload["world_size"], world)
        else:
            validate_resume_config(config, payload["config"], args.upgrade_geometry_stability,
                                   args.update_checkpoint_interval, args.upgrade_dreams_precision,
                                   extend_successful_updates=args.extend_successful_updates,
                                   saved_updates=int(payload["model"]["updates"]))
        if payload["data_sha256"] != data_hash or (payload["world_size"] != world and not args.redistribute_generation):
            raise ValueError("Resume requires unchanged data provenance and world size")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        epoch, offset = payload["cursor"]
        best = payload["best_monitor"]
        saved_rng = None if args.redistribute_generation else payload["rng_by_rank"][rank]
        initialization = payload["initialization"]
        nonfinite_history.extend(payload.get("nonfinite_history", []))
        resume_policy_changes = list(payload.get("training_control", {}).get("resume_policy_changes", []))
        if args.extend_successful_updates:
            resume_policy_changes.append({"kind": "max_successful_updates_extension",
                "from": payload["config"]["training"]["max_successful_updates"],
                "to": max_successful_updates, "cursor": [epoch, offset], "update": int(model.updates),
                "source_checkpoint_sha256": sha256(args.resume),
                "best_policy": "carry_historical_monitor_best_with_explicit_budget_metadata_migration",
                "preserved": ["model", "optimizer", "scaler", "EMA", "cursor", "per-rank RNG", "LR clock",
                              "EMA clock", "A/mask schedules", "best", "early_stopping", "nonfinite history",
                              "data provenance", "world size", "epoch budget"]})
            if rank == 0:
                inherited_best = preserve_successful_updates_resume_best(args.resume, output, payload, config)
        if args.upgrade_dreams_precision:
            resume_policy_changes.append({"kind": "dreams_precision_legacy_to_local_fp32_v1",
                "from": DREAMS_LEGACY_PRECISION, "to": DREAMS_FP32_PRECISION,
                "cursor": [epoch, offset], "update": int(model.updates),
                "source_checkpoint_sha256": sha256(args.resume),
                "cleared_nonfinite_history": {"attempts": len(nonfinite_history), "skips": sum(nonfinite_history)},
                "best_policy": "carry_historical_fp32_eval_best_with_explicit_metadata_migration",
                "preserved": ["model", "optimizer", "scaler", "EMA", "cursor", "per-rank RNG", "LR clock",
                              "best", "early_stopping", "data provenance", "epoch budget"]})
            # Old failures describe the old arithmetic. Retain their count in
            # provenance; start the same guard afresh for the new precision.
            nonfinite_history.clear()
        if rank == 0 and inherited_best is None and any(
                p.get("kind") in {"dreams_precision_legacy_to_local_fp32_v1", "max_successful_updates_extension"}
                for p in resume_policy_changes):
            inherited_best = preserve_dreams_resume_best(args.resume, output, payload, config)
        if rank == 0 and encoder_schedule and inherited_best is None:
            inherited_best = preserve_dreams_resume_best(args.resume, output, payload, config)
        if args.redistribute_generation:
            resume_policy_changes.append({"kind": "generation_world_size", "from": payload["world_size"],
                "to": world, "global_batch_size": batch_size * world, "cursor": [epoch, offset],
                "update": int(model.updates), "source_checkpoint_sha256": sha256(args.resume),
                "rng_policy": "new per-rank streams: config seed + successful updates + rank; not bitwise single-GPU continuation",
                "preserved": ["model", "optimizer", "scaler", "EMA", "cursor", "LR clock", "best", "early_stopping"]})
            # Preserve the earlier task best even if no subsequent epoch improves it.
            if rank == 0 and math.isfinite(best):
                prior_best = expanded(args.resume).parent / "checkpoint_best.pt"
                if not prior_best.is_file():
                    raise ValueError("Migration requires the source run's existing checkpoint_best.pt")
                prior = torch.load(prior_best, map_location="cpu", weights_only=False)
                if (prior["best_monitor"] != best or prior["data_sha256"] != data_hash
                        or prior["config"] != payload["config"]):
                    raise ValueError("Source best checkpoint does not match the resumed run")
                del prior
                shutil.copy2(prior_best, output / "checkpoint_best.pt")
        if args.update_checkpoint_interval:
            previous = payload["config"]["training"].get("step_checkpoint_interval", 0)
            if previous != step_checkpoint_interval:
                resume_policy_changes.append({"kind": "step_checkpoint_interval", "from": previous,
                                              "to": step_checkpoint_interval, "cursor": [epoch, offset],
                                              "update": int(model.updates), "source_checkpoint_sha256": sha256(args.resume)})
        if max_epochs is not None:
            if "training_control" not in payload:
                raise ValueError("Epoch resume checkpoint lacks training control state")
            early.load_state_dict(payload["training_control"]["early_stopping"])
            if early.stopped:
                raise ValueError("Checkpoint has already early-stopped")
        if args.upgrade_geometry_stability:
            migration = {"kind": "geometry_legacy_to_rms_v1", "update": int(model.updates),
                         "source_checkpoint_sha256": sha256(args.resume),
                         "reset_optimizer_tensors": reset_geometry_optimizer(model, optimizer),
                         "previous_best_monitor": best, "best_policy": "reset_for_new_architecture"}
            initialization = {**initialization,
                              "architecture_migrations": initialization.get("architecture_migrations", []) + [migration]}
            best = float("inf")
            nonfinite_history.clear()
    wrapped = DistributedDataParallel(objective, device_ids=[device.index] if device.type == "cuda" else None,
                                      find_unused_parameters=True,
                                      broadcast_buffers=any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                                                            for m in model.decoders.modules())) if world > 1 else objective
    # Encoders use no batch running statistics. Fixed Fourier/equivariant constants
    # are buffers; DDP initializes parameters and copies, EMA updates are deterministic.
    # The opt-in NEIMS head has BatchNorm: use standard DDP rank-0 buffer broadcast.
    # Its normalization uses each rank's actual local batch, not SyncBatchNorm.
    if saved_rng is not None:
        restore_rng(saved_rng)
    else:
        seed_all(cfg.get("seed", 42) + rank + (int(model.updates) if args.redistribute_generation else 0))
    sizes = [len(d) for d in train_data.datasets] if isinstance(train_data, MixedDataset) else [len(train_data)]
    source_names = (train_data.names if isinstance(train_data, MixedDataset)
                    else [train_data.provenance.get("family", "single")])
    batches_per_epoch = (len(FullEpochBatches(sizes, batch_size, rank, world, cfg.get("seed", 42), 0))
                         if full_pass else cfg.get("mixture_steps_per_epoch", 1000)
                         if isinstance(train_data, MixedDataset) else
                         len(EpochBatches(len(train_data), batch_size, rank, world, cfg.get("seed", 42), 0,
                                          drop_last=drop_last)))
    if batches_per_epoch < 1:
        raise ValueError("Not enough rows for one disjoint global batch")
    if args.resume and full_pass:
        saved_control = payload.get("training_control", {})
        if (saved_control.get("sampler_version") != FullEpochBatches.version
                or saved_control.get("progress") != training_progress(epoch, offset, batches_per_epoch)):
            raise ValueError("Full-pass resume requires matching sampler version and exact epoch/step cursor")
    total = max_epochs * batches_per_epoch if max_epochs is not None else cfg.get("updates", 100000)
    scheduled_learning_rate(cfg, 0, total)  # Validate schedule before starting.
    if encoder_schedule and encoder_schedule["freeze_updates"] >= total:
        raise ValueError("The encoder freeze phase must be shorter than the full training budget")
    encoder_phase = apply_staged_phase(model, cfg, int(model.updates))
    set_training_learning_rates(optimizer, cfg, int(model.updates), total, scheduled_learning_rate)
    if rank == 0:
        run = {"config": config, "data_provenance": train_data.provenance, "data_sha256": data_hash,
               "world_size": world, "resume": args.resume, "initialize": args.initialize,
               "initialize_dreams": args.initialize_dreams, "initialize_unimol": args.initialize_unimol,
               "source_checkpoint_sha256": sha256(args.resume or args.initialize) if args.resume or args.initialize else None,
               "bounded_execution_check": bool(args.stop_after), "selection": selection,
               "initialization": initialization,
               "clean_encoder_mode": objective.clean_encoder_mode,
               "local_mask_policies": objective.local_mask_policies,
               "generation_readout": generation_readout,
               "encoder_schedule": encoder_schedule,
               "initial_encoder_phase": encoder_phase,
               "model_parameters": {"total": sum(p.numel() for p in model.parameters()),
                                    "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                                    "trainable_modules": {name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                                                          for name, module in model.named_children()
                                                          if any(p.requires_grad for p in module.parameters())}},
               "resume_policy_changes": resume_policy_changes,
               "inherited_best": inherited_best,
               "training_budget": {"unit": "epochs" if max_epochs is not None else "updates",
                                   "max_epochs": max_epochs, "schedule_updates": total,
                                   "max_successful_updates": max_successful_updates,
                                   "batches_per_epoch": batches_per_epoch,
                                   "drop_last_global_batch": drop_last if not full_pass else False,
                                   "epoch_mode": epoch_mode,
                                   "records_per_epoch": len(train_data) if full_pass or not drop_last else None,
                                   "global_batch_size": batch_size * world,
                                   "microbatch_size": microbatch_size,
                                   "gradient_cache": gradient_cache,
                                   "evaluation_batch_size": evaluation_batch_size,
                                   "validation_interval_steps": validation_interval if full_pass else None,
                                   "step_checkpoint_interval": step_checkpoint_interval},
               "sampler": {"version": FullEpochBatches.version if full_pass else "legacy",
                           "training_source_fractions": dict(zip(source_names, [n / sum(sizes) for n in sizes])) if full_pass else None,
                           "source_weights_usage": "internal_monitor_only" if full_pass else "training_and_internal_monitor",
                           "coverage_unit": "indexed_record", "no_cross_source_join": True},
               "log_epoch_base": 1 if full_pass or (config["data"]["purpose"] == "finetune" and max_epochs is not None) else 0,
               "numerics_policy": numerics_policy(config),
               "optimization": {"optimizer": cfg.get("optimizer", "adamw"),
                                "precision": cfg.get("precision", "fp16" if amp_dtype else "fp32"),
                                "lr_schedule": cfg.get("lr_schedule", "cosine"),
                                "parameter_groups": [{k: v for k, v in g.items() if k != "params"}
                                                     for g in optimizer.param_groups]},
               "source_code_sha256": {name: sha256(Path(__file__).parent / name)
                                      for name in ["training.py", "model.py", "graph.py", "paper_encoders.py",
                                                   "secs_encoders.py", "detanet_encoder.py", "detanet/embedding.py",
                                                   "extensions.py", "objective.py", "masking.py", "sparse_nmr_mask.py", "mask_diagnostics.py",
                                                   "mixture.py", "finetuning.py",
                                                   "massformer_head.py", "massformer_recipe.py", "generation.py",
                                                   "unimol_encoder.py", "unimol_data.py", "unimol_conformers.py", "data.py",
                                                   "unimol_vendor/transformers.py", "unimol_vendor/gaussian.py",
                                                   "initialization.py"]}}
        if objective.local_mask_policies:
            run["mask_diagnostics"] = {
                "version": "peak_mask_exact_global_v1",
                "training_scope": "all observed rows across all DDP ranks in each batch",
                "internal_monitor_scope": "all observed rows pooled across actual monitor batches; per-source for mixtures",
                "conditional_statistics": "eligible A observations only; eligible_count=0 marks zero placeholders undefined",
                "signal": "abs(raw)-min(abs(raw)); signal budget includes values below grouping threshold",
                "fractions": "sample arithmetic mean and signal-weighted ratio are recorded separately",
                "quantiles": "exact pooled observations, not means of per-rank or per-batch quantiles",
                "legacy_local_metrics": "mask_fraction_local/hidden_signal_local remain historical rank-local diagnostics",
                "selection_usage": "diagnostics only; mask changes also change internal-monitor A difficulty"}
        if args.monitor_control_timeout_seconds:
            run["monitor_execution"] = {
                "enabled": True, "control_backend": "gloo" if world > 1 else "local",
                "timeout_seconds": args.monitor_control_timeout_seconds,
                "heartbeat_seconds": args.monitor_heartbeat_seconds,
                "trace_directory": str(output / "monitor_control"),
                "diagnostics_version": "heartbeat_only_v2",
                "periodic_stack_dump": False,
                "scope": "execution_only; scientific config and checkpoint state unchanged"}
            run["source_code_sha256"]["monitor_control.py"] = sha256(Path(__file__).with_name("monitor_control.py"))
        if encoder_schedule:
            for name in ("staged_pretraining.py", "global_adapter.py"):
                run["source_code_sha256"][name] = sha256(Path(__file__).with_name(name))
            if cfg.get('contribution_ablation'):
                for name in ('contribution_ablation.py', 'ir_ablation.py', 'activation_recompute.py'):
                    run['source_code_sha256'][name] = sha256(Path(__file__).with_name(name))
                run['contribution_ablation'] = {
                    'variant': cfg['contribution_ablation'],
                    'comparison_checkpoint': ('final_10000_successful_updates' if max_successful_updates == 10000
                                              else 'matched_periodic_checkpoints_10000_steps'),
                    'monitor_best_scope': 'within-run diagnostic, not cross-variant selection',
                    'initialization': 'same retained tensors from the declared two/six-modality reference',
                }
            run["gradient_diagnostics"] = {
                "interval_successful_updates": cfg.get("gradient_diagnostic_interval_updates", 0),
                "node": "clean unnormalized online global latents before cross",
                "scope": "global Frobenius norms of B and weighted SIGReg gradients; not parameter norms",
                "selection_usage": "diagnostic only"}
        if model.encoder_settings.get("ms", {}).get("kind") == "dreams_pretrained_v1":
            run["source_code_sha256"]["dreams_encoder.py"] = sha256(Path(__file__).with_name("dreams_encoder.py"))
        if representation_samples:
            run["source_code_sha256"]["representation_monitor.py"] = sha256(
                Path(__file__).with_name("representation_monitor.py"))
            run["representation_monitor"] = {
                "version": "clean_online_geometry_v1", "samples": representation_samples,
                "sample_policy": "fixed seed permutation; one row per molecule group; internal monitor only",
                "seed": 42, "sample_limit": 64, "node": "raw clean online encoder global_latent",
                "same_condition_policy": "MS grouped by exact encoder-input 16-D known condition vector",
                "selection_usage": "diagnostic only; does not affect checkpoint selection",
                "state_policy": "eval/no-grad; restore module modes and Python/NumPy/CPU/CUDA RNG"}
        if train_data.provenance.get("format") in {"dual_jepa_secs_paired_v1", "dual_jepa_unimol_secs_paired_v1"}:
            run["source_code_sha256"]["secs_paired.py"] = sha256(Path(__file__).with_name("secs_paired.py"))
            if train_data.provenance["format"] == "dual_jepa_unimol_secs_paired_v1":
                for name in ("unimol_secs.py", "secs_protection.py"):
                    run["source_code_sha256"][name] = sha256(Path(__file__).with_name(name))
            run["ms_condition_selection"] = {
                key: train_data.provenance[key]
                for key in ("ms_sampling_version", "ms_selection", "ms_selection_seed", "ms_conditions")
            }
        if train_data.provenance.get("graph_tensor_cache"):
            for name in ("records.py", "graph_inputs.py"):
                run["source_code_sha256"][name] = sha256(Path(__file__).with_name(name))
        (output / "run_config.json").write_text(json.dumps(run, indent=2) + "\n")
    if save_initial and not args.resume:
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, rng_state())
        else:
            states[0] = rng_state()
        if rank == 0:
            initial_control = {"budget_unit": "epochs", "early_stopping": early.state_dict(),
                               "encoder_phase": encoder_phase, "bounded_execution_check": bool(args.stop_after)}
            if full_pass:
                initial_control.update(sampler_version=FullEpochBatches.version,
                                       progress=training_progress(epoch, offset, batches_per_epoch))
            save_checkpoint(output / "checkpoint_initial.pt", model, optimizer, scaler, config, data_hash,
                            (epoch, offset), best, states, world, initialization,
                            training_control=initial_control)
        if world > 1:
            dist.barrier()
    with MonitorControl(output, enabled=bool(args.monitor_control_timeout_seconds),
                        timeout_seconds=args.monitor_control_timeout_seconds or 3600.,
                        heartbeat_seconds=args.monitor_heartbeat_seconds) as monitor_control:
        completed_here, attempts = 0, 0
        if (max_epochs is not None or full_pass) and offset == batches_per_epoch:
            epoch, offset = epoch + 1, 0
        if (max_epochs is None and total <= int(model.updates)) or (max_epochs is not None and epoch >= max_epochs):
            raise ValueError("Checkpoint already reached the configured update limit")
        target = (int(model.updates) + args.stop_after if max_epochs is not None else min(total, int(model.updates) + args.stop_after)) if args.stop_after else (None if max_epochs is not None else total)
        if max_successful_updates is not None:
            if int(model.updates) >= max_successful_updates:
                raise ValueError('Checkpoint already reached the successful-update cap')
            target = min(target, max_successful_updates) if target is not None else max_successful_updates
        stop_training = False
        manual_stop = False
        final_cursor = (epoch, offset)
        while (epoch < max_epochs if max_epochs is not None else int(model.updates) < target):
            last = False
            if hasattr(train_data, "set_epoch"):
                # Set before workers are created. Condition selection is a pure
                # function of molecule identity and epoch, including after resume.
                train_data.set_epoch(epoch)
            sampler = (FullEpochBatches(sizes, batch_size, rank, world, cfg.get("seed", 42), epoch, offset)
                       if full_pass else MixtureBatches([len(d) for d in train_data.datasets], train_data.weights,
                       batch_size, rank, world, cfg.get("seed", 42), epoch, offset,
                       steps=cfg.get("mixture_steps_per_epoch", 1000)) if isinstance(train_data, MixedDataset)
                       else EpochBatches(len(train_data), batch_size, rank, world, cfg.get("seed", 42), epoch, offset,
                                         drop_last=drop_last))
            loader = DataLoader(train_data, batch_sampler=sampler, collate_fn=JointCollator(model.names),
                                num_workers=cfg.get("num_workers", 0),
                                generator=torch.Generator().manual_seed(cfg.get("seed", 42) + epoch))
            epoch_batches = offset + len(sampler)
            progress = tqdm(total=epoch_batches, initial=offset, desc=f"Epoch {epoch + 1}",
                            disable=rank != 0 or not cfg.get("progress", False), dynamic_ncols=True, mininterval=2.)
            for batch in loader:
                attempts += 1
                local_records, global_records = len(batch["available"]), len(batch["available"]) * world
                if distributed_generation and not drop_last:
                    local_records, global_records = generation_batch_counts(len(train_data), batch_size, world, rank, offset)
                    if local_records == 0:
                        batch["available"].zero_()
                        batch["inputs"] = {}
                step = int(model.updates)
                encoder_phase = apply_staged_phase(model, cfg, step)
                set_training_learning_rates(optimizer, cfg, step, total, scheduled_learning_rate)
                optimizer.zero_grad(set_to_none=True)
                if flag_settings:
                    loss, metrics = backward_flag(wrapped, objective, to_device(batch, device), flag_settings)
                elif gradient_cache:
                    loss, metrics = backward_retrieval_gradcache(
                        model, objective, batch, device, microbatch_size=microbatch_size,
                        scaler=scaler, amp_dtype=amp_dtype)
                elif microbatched:
                    loss, metrics = backward_generation_microbatches(
                        objective, batch, device, microbatch_size, scaler, amp_dtype)
                else:
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss, metrics = wrapped(to_device(batch, device))
                    scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                finite = torch.tensor(int(torch.isfinite(loss) and all(torch.isfinite(p.grad).all()
                                      for p in model.parameters() if p.grad is not None)), device=device)
                if full_pass or max_epochs is not None:
                    # `touch RUN/STOP` requests a checkpoint and coordinated exit at
                    # the next batch boundary; do not terminate torchrun mid-save.
                    checks = torch.stack([finite, finite.new_tensor(int(not (rank == 0 and (output / "STOP").exists())))])
                    if world > 1:
                        dist.all_reduce(checks, op=dist.ReduceOp.MIN)
                    finite, manual_stop = checks[0], not bool(checks[1])
                elif world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                nonfinite_history.append(not bool(finite))
                offset += 1
                if finite:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.))
                    scaler.step(optimizer)
                    scaler.update()
                    tau = 1 - (1 - cfg.get("ema_tau", .996)) * .5 * (1 + math.cos(math.pi * step / max(1, total)))
                    model.update_teacher(tau)
                    completed_here += 1
                else:
                    if scaler.is_enabled():
                        scaler.update(new_scale=max(1., scaler.get_scale() / 2))
                report = serial_metrics(metrics)
                if "ms_condition_ids" in batch:
                    condition_counts = torch.bincount(batch["ms_condition_ids"][batch["ms_condition_ids"] >= 0],
                                                      minlength=6).to(device)
                    if world > 1:
                        dist.all_reduce(condition_counts)
                    report["ms_condition_counts"] = condition_counts.cpu().tolist()
                report["data_source"] = batch.get("sources", ["single"])[0]
                report["global_records"] = global_records
                report.update(update=int(model.updates), epoch=epoch, batch_offset=offset,
                              optimizer_updated=bool(finite), learning_rate=optimizer.param_groups[-1 if encoder_schedule else 0]["lr"],
                              amp_scale=scaler.get_scale(), nonfinite_in_window=sum(nonfinite_history))
                if encoder_schedule:
                    report.update(encoder_phase=encoder_phase,
                                  learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups})
                if config["data"]["purpose"] == "finetune" and max_epochs is not None:
                    report.update(training_progress(epoch, offset, batches_per_epoch))
                    report.update(logical_batch_size=global_records, local_batch_size=local_records, microbatch_size=microbatch_size)
                if full_pass:
                    source_counts = {source_names[j]: n for j, n in sampler.source_counts(offset - 1).items()}
                    report.update(training_progress(epoch, offset, batches_per_epoch))
                    report.update(source_records=source_counts, global_records=sum(source_counts.values()),
                                  data_source=next(iter(source_counts)) if len(source_counts) == 1 else "mixed")
                if not finite:
                    diagnostic = {"rank": rank, "loss_finite": bool(torch.isfinite(loss)),
                                  "bad_gradients": [name for name, p in model.named_parameters()
                                                    if p.grad is not None and not torch.isfinite(p.grad).all()]}
                    diagnostics = [None] * world
                    if world > 1:
                        dist.all_gather_object(diagnostics, diagnostic)
                    else:
                        diagnostics[0] = diagnostic
                    report["nonfinite_diagnostics"] = diagnostics
                if rank == 0:
                    with (output / "metrics.jsonl").open("a") as handle:
                        handle.write(json.dumps(report) + "\n")
                    if cfg.get("progress", False):
                        postfix = {"update": int(model.updates), **console_losses(report), "source": report["data_source"]}
                        if "a_weight_effective" in report:
                            postfix["Aw"] = f"{report['a_weight_effective']:.4g}"
                        if encoder_schedule:
                            postfix["phase"] = encoder_phase
                        if full_pass or (config["data"]["purpose"] == "finetune" and max_epochs is not None):
                            postfix.update(step=report["step_tag"], global_step=report["global_step"])
                        progress.set_postfix(postfix, refresh=False)
                    else:
                        print(json.dumps({key: report[key] for key in ["update", *[key for _, key in CONSOLE_LOSSES], "optimizer_updated"]
                                          + (["epoch", "epoch_step", "global_step", "step_tag"] if full_pass else [])}), flush=True)
                progress.update(1)
                if sum(nonfinite_history) > cfg.get("max_skipped_updates", 20):
                    raise RuntimeError("Too many nonfinite updates in recent window; see metrics.jsonl diagnostics")
                epoch_end = offset == epoch_batches
                last = bool((target is not None and int(model.updates) >= target)
                            or (max_epochs is not None and epoch_end and epoch + 1 >= max_epochs)
                            or manual_stop)
                final_cursor = (epoch, offset)
                snapshot_due = bool(snapshot_interval and epoch_end
                                    and (epoch + 1) % snapshot_interval == 0)
                step_snapshot_due = bool(full_pass and step_checkpoint_interval
                                         and (epoch * batches_per_epoch + offset) % step_checkpoint_interval == 0)
                checkpoint_due = ((offset % validation_interval == 0 or epoch_end or last) if full_pass else
                                  (epoch_end or last) if max_epochs is not None else
                                  snapshot_due or (bool(finite) and (last or int(model.updates) % cfg.get("checkpoint_interval", 1000) == 0)))
                freeze_end = bool(encoder_schedule and finite
                                  and int(model.updates) == encoder_schedule["freeze_updates"])
                checkpoint_due = checkpoint_due or freeze_end
                recovery_due = step_snapshot_due or bool(recovery_interval and finite and int(model.updates) % recovery_interval == 0)
                def control():
                    state = {"budget_unit": "epochs", "early_stopping": early.state_dict()} if max_epochs is not None else {}
                    if full_pass:
                        state.update(sampler_version=FullEpochBatches.version, progress=training_progress(epoch, offset, batches_per_epoch))
                    if resume_policy_changes:
                        state["resume_policy_changes"] = resume_policy_changes
                    if encoder_schedule:
                        state["encoder_phase"] = ("adapters_only" if int(model.updates) < encoder_schedule["freeze_updates"]
                                                  else "joint_low_lr")
                        state["bounded_execution_check"] = bool(args.stop_after)
                    return state or None
                if checkpoint_due:
                    states = [None] * world
                    if world > 1:
                        dist.all_gather_object(states, rng_state())
                    else:
                        states[0] = rng_state()
                    with monitor_control.rank_zero_work("validation_checkpoint", update=int(model.updates),
                                                        epoch=epoch + 1, epoch_step=offset):
                        if rank == 0:
                            with monitor_control.phase("validation"):
                                monitor = validation(objective, val_data, evaluation_batch_size, cfg.get("monitor_batches", 32), device,
                                                     phase_trace=monitor_control if monitor_control.enabled else None)
                            if representation_samples:
                                with monitor_control.phase("representation"):
                                    geometry = monitor_representations(model, val_data, representation_samples,
                                                                       evaluation_batch_size, device)
                                geometry.update(update=int(model.updates), epoch=epoch + 1,
                                                epoch_step=offset, global_step=epoch * batches_per_epoch + offset,
                                                step_tag=step_tag(epoch, offset))
                                with monitor_control.phase("representation_write"), (output / "representation_metrics.jsonl").open("a") as handle:
                                    handle.write(json.dumps(geometry, allow_nan=False) + "\n")
                                progress.write(f"Representations update={int(model.updates)} "
                                               f"step={step_tag(epoch, offset)} {console_geometry_text(geometry)}")
                            score = (cfg.get("a_weight", 1) * monitor["loss_a"] + cfg.get("b_weight", 1) * monitor["loss_b"]
                                     + cfg.get("retrieval_weight", 0) * monitor["loss_retrieval"]
                                     + cfg.get("generation_weight", 0) * monitor.get("loss_generation", 0))
                            if selection.startswith("generation_"):
                                with local_only():
                                    generation = evaluate_generation(model, val_data, evaluation_batch_size, device)
                                metric = selection.removeprefix("generation_")
                                scores = [r[metric] for r in generation["modalities"].values() if r["molecules"]]
                                if not scores:
                                    raise ValueError("No eligible validation generation records")
                                score = sum(scores) / len(scores) * (-1 if metric == "cosine" else 1)
                                monitor["full_generation"] = generation
                            elif selection != "monitor_loss":
                                if selection == "validation_loss":
                                    report_loss = evaluate_retrieval_loss(
                                        model, val_data, batch_size, device, microbatch_size=microbatch_size,
                                        temperature=cfg.get("temperature", .07), amp_dtype=amp_dtype)
                                    monitor["full_validation_loss"] = report_loss
                                    score = report_loss["loss_retrieval"] * cfg.get("retrieval_weight", 0)
                                    monitor.update(loss=score, loss_retrieval=report_loss["loss_retrieval"])
                                combinations = cfg.get("validation_retrieval_modalities", [n for n in model.names if n not in STRUCTURES])
                                model.eval()
                                with torch.no_grad(), local_only():
                                    retrieval = evaluate(model, args.index, args.index, "val", combinations, evaluation_batch_size, device)
                                model.train()
                                if not retrieval["queries"]:
                                    raise ValueError("No eligible validation retrieval queries; choose a supported combination")
                                if selection != "validation_loss":
                                    score = -retrieval["top1" if selection == "retrieval_top1" else "mrr"]
                                monitor["full_retrieval"] = retrieval
                            if not math.isfinite(score):
                                raise ValueError("Nonfinite validation selection score")
                            if max_epochs is not None and epoch_end:
                                stop_training = early.observe(score, epoch + 1)
                            improved = score < best
                            if improved:
                                best = score
                            with monitor_control.phase("monitor_write"), (output / "monitor.jsonl").open("a") as handle:
                                event = dict(update=int(model.updates), epoch=epoch + 1,
                                             epoch_complete=epoch_end, score=score,
                                             early_stopping=early.state_dict() if max_epochs is not None else None, **monitor)
                                if full_pass:
                                    event.update(training_progress(epoch, offset, batches_per_epoch))
                                handle.write(json.dumps(event) + "\n")
                            filenames = [last_filename] + (["checkpoint_best.pt"] if improved else [])
                            if freeze_end:
                                filenames.append("checkpoint_adapter_warmup.pt")
                            if snapshot_due:
                                filenames.append(f"checkpoint_epoch_{epoch + 1:04d}.pt")
                            with monitor_control.phase("checkpoint_save"):
                                if full_pass:
                                    primary = f"checkpoint_{step_tag(epoch, offset)}.pt" if step_snapshot_due else last_filename
                                    save_checkpoint(output / primary, model, optimizer, scaler, config, data_hash,
                                                    (epoch, offset), best, states, world, initialization, nonfinite_history, control())
                                    for filename in filenames:
                                        if filename != primary:
                                            checkpoint_alias(output / primary, output / filename)
                                    if primary not in filenames:
                                        filenames.insert(0, primary)
                                    with (output / "checkpoints.jsonl").open("a") as handle:
                                        handle.write(json.dumps({**training_progress(epoch, offset, batches_per_epoch),
                                                                 "update": int(model.updates), "files": filenames,
                                                                 "validation_performed": True, "best_improved": improved,
                                                                 "score": score, "best_score": best,
                                                                 "manual_stop": manual_stop}) + "\n")
                                else:
                                    for filename in filenames:
                                        save_checkpoint(output / filename, model, optimizer, scaler, config, data_hash,
                                                        (epoch, offset), best, states, world, initialization, nonfinite_history, control())
                            progress.write(f"Checkpoint update={int(model.updates)} epoch={epoch + 1} "
                                           + (f"step={step_tag(epoch, offset)} global_step={epoch * batches_per_epoch + offset} " if max_epochs is not None else "")
                                           + f"train[{console_loss_text(report)}] valid[{console_loss_text(monitor)}] "
                                           + f"score={score:.6g} best_score={best:.6g}: {', '.join(filenames)}")
                    if world > 1:
                        if monitor_control.enabled:
                            stop_training = monitor_control.broadcast_object(stop_training)
                        else:
                            decision = [stop_training]
                            dist.broadcast_object_list(decision, src=0)
                            stop_training = decision[0]
                    if stop_training and rank == 0:
                        progress.write(f"Early stopping at epoch {epoch + 1}: {early.bad_epochs} epochs without sufficient improvement")
                elif recovery_due:
                    states = [None] * world
                    if world > 1:
                        dist.all_gather_object(states, rng_state())
                    else:
                        states[0] = rng_state()
                    with monitor_control.rank_zero_work("recovery_checkpoint", update=int(model.updates),
                                                        epoch=epoch + 1, epoch_step=offset):
                        if rank == 0:
                            primary = f"checkpoint_{step_tag(epoch, offset)}.pt" if step_snapshot_due else last_filename
                            save_checkpoint(output / primary, model, optimizer, scaler, config, data_hash,
                                            (epoch, offset), best, states, world, initialization, nonfinite_history, control())
                            if step_snapshot_due:
                                checkpoint_alias(output / primary, output / last_filename)
                            if full_pass:
                                filenames = [primary] + ([last_filename] if primary != last_filename else [])
                                with (output / "checkpoints.jsonl").open("a") as handle:
                                    handle.write(json.dumps({**training_progress(epoch, offset, batches_per_epoch),
                                                             "update": int(model.updates), "files": filenames,
                                                             "validation_performed": False, "best_score": best}) + "\n")
                            else:
                                filenames = [last_filename]
                            kind = "Snapshot" if step_snapshot_due else "Recovery checkpoint"
                            progress.write(f"{kind} update={int(model.updates)} epoch={epoch + 1} "
                                           + (f"step={step_tag(epoch, offset)} global_step={epoch * batches_per_epoch + offset} " if max_epochs is not None else "")
                                           + f"train[{console_loss_text(report)}] valid=not_run "
                                           + f"best_score={best:.6g}: {', '.join(filenames)}")
                    if world > 1 and not monitor_control.enabled:
                        dist.barrier()
                if last or stop_training:
                    break
            progress.close()
            if last or stop_training:
                break
            epoch, offset = epoch + 1, 0
        if rank == 0:
            summary = {"update": int(model.updates), "cursor": final_cursor,
                       "reason": "manual_stop" if manual_stop else "early_stopping" if stop_training else ("bounded_check" if args.stop_after else "budget_complete"),
                       "best_score": best, "early_stopping": early.state_dict() if max_epochs is not None else None}
            if full_pass or (config["data"]["purpose"] == "finetune" and max_epochs is not None):
                summary.update(training_progress(*final_cursor, batches_per_epoch))
            (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
