"""Explicit C-NMR continuation with identical science and shared raw RAM inputs.

The legacy trainer and its bound files stay unchanged. Migration accepts a legacy
checkpoint only after its complete scientific binding and explicit file SHA256
match. Model, Adam, RNG, cursor, best selection and stopping controls are resumed.
"""
from __future__ import annotations

import copy
import datetime as dt
import os
from pathlib import Path
import random
import shutil
import json

import numpy as np
import torch
from tqdm.auto import tqdm

from .data import sha256
from .optical_training import atomic_json, append_json, move, _rng, _restore_rng, _save, _loader
from .forward_spectra_training import (FORMAT as LEGACY_FORMAT, TASKS, METHODS,
                                      validate_settings, spectrum_terms, evaluate)

FORMAT = "forward_spectra_memory_training_v1"
LEGACY_SOURCE_FILES = (
    "forward_spectra_training.py", "forward_spectra_models.py", "forward_spectra_data.py",
    "optical_training.py", "optical_models.py", "unimol_encoder.py", "detanet_encoder.py",
)
MEMORY_SOURCE_FILES = ("forward_spectra_memory_training.py", "forward_spectra_memory_data.py")


def make_legacy_binding(config, task, method, train_limit, val_limit, data_provenance_sha256):
    return dict(config=copy.deepcopy(config), task=task, method=method,
                train_limit=train_limit, val_limit=val_limit,
                data_provenance_sha256=data_provenance_sha256,
                source_code_sha256={name: sha256(Path(__file__).parent/name)
                                    for name in LEGACY_SOURCE_FILES})


def make_memory_binding(legacy_binding, memory_runtime):
    binding = copy.deepcopy(legacy_binding)
    binding["source_code_sha256"].update(
        {name: sha256(Path(__file__).parent/name) for name in MEMORY_SOURCE_FILES})
    binding["memory_runtime"] = copy.deepcopy(memory_runtime)
    return binding


def checkpoint_kind(saved, binding, legacy_binding, *, bounded):
    """Validate exact legacy migration or exact memory resume; no loose fallback."""
    if saved.get("bounded") and not bounded:
        raise ValueError("A bounded check checkpoint cannot initialize formal continuation")
    if saved.get("format") == LEGACY_FORMAT:
        if saved.get("binding") != legacy_binding:
            raise ValueError("Legacy resume scientific binding changed")
        return "legacy_scientific_binding"
    if (saved.get("format") == FORMAT and saved.get("binding") == binding
            and saved.get("legacy_binding") == legacy_binding):
        return "memory_runtime_binding"
    raise ValueError("Resume source, data, limits, runtime cache or protocol changed")


def train(config, task, method, output, *, cache_root, resume=None, resume_sha256=None,
          stop_after=0, train_limit=0, val_limit=0, device="cuda", control_root=None):
    from .forward_spectra_data import ForwardSpectrumCollator
    from .forward_spectra_memory_data import MemoryForwardSpectrumDataset
    if task != "c_nmr":
        raise ValueError("This explicit memory continuation is limited to C-NMR")
    bounded = bool(train_limit or val_limit or stop_after)
    if not resume or not resume_sha256:
        raise ValueError("Memory continuation requires an explicit resume and its verified SHA256")
    resume = Path(resume).resolve()
    source_resume_sha256 = sha256(resume)
    if source_resume_sha256 != resume_sha256:
        raise ValueError("Resume checkpoint SHA256 mismatch")
    ForwardSpectrumDataset = lambda root, split, task, group, limit=0: MemoryForwardSpectrumDataset(
        root, split, task, group=group, limit=limit, cache_root=cache_root)
    from .forward_spectra_models import build_forward_model
    if task not in TASKS or method not in METHODS:
        raise ValueError("Unknown spectrum task or method")
    if min(stop_after, train_limit, val_limit) < 0:
        raise ValueError("Limits cannot be negative")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed = int(config["seed"])
    torch.set_num_threads(int(config.get("cpu_threads", 2)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    root = Path(config["data_index"])
    if not (root/"COMPLETE.json").is_file():
        raise ValueError("Data preparation has not completed")
    provenance = json.loads((root/"provenance.json").read_text())
    audit_name = "qm9s" if task == "ir" else "secs"
    audit = provenance.get("pretraining_overlap", {}).get(audit_name, {})
    if not audit and train_limit and provenance.get("bounded"):
        inherited = provenance.get("pretraining_overlap", {})
        if inherited.get("scope") == "inherited_bounded_parent_audits; not_fresh_full_certification":
            audit = inherited
    if (audit.get("index_sha256") != config["pretraining_index_sha256"]
            or audit.get("eval_overlap_count") != 0):
        raise ValueError("Selected pretraining pool vs evaluation identity isolation is not certified")
    train_data = ForwardSpectrumDataset(root, "train", task, group=method, limit=train_limit)
    val_data = ForwardSpectrumDataset(root, "val", task, group=method, limit=val_limit)
    atomic_json(output/"cache_preload_report.json", dict(
        memory_provenance=train_data.memory_provenance,
        runtime=train_data.memory_runtime_report))
    collator = ForwardSpectrumCollator(method)
    settings = {**config["training"], **config["task_specs"][task].get("training", {})}
    validate_settings(task, settings)
    deterministic = settings.get("deterministic", True)
    if type(deterministic) is not bool:
        raise ValueError("deterministic must be a boolean")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    if list(config["task_specs"][task]["target_shape"]) != list(provenance["task_specs"][task]["target_shape"]):
        raise ValueError("Configured target shape differs from certified data")
    if not train_limit and provenance.get("bounded"):
        raise ValueError("Bounded data cannot start a formal run")
    model = build_forward_model(config, task, method, initialize=resume is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["lr"]),
                                 betas=tuple(settings.get("betas", [.9, .999])),
                                 weight_decay=float(settings.get("weight_decay", 0.)),
                                 amsgrad=bool(settings.get("amsgrad", True)))
    state = dict(epoch=0, offset=0, updates=0, best_loss=None, best_epoch=None, stale=0,
                 epoch_sums={}, epoch_records=0)
    legacy_binding = make_legacy_binding(config, task, method, train_limit, val_limit,
                                         sha256(root/"provenance.json"))
    memory_runtime = copy.deepcopy(train_data.memory_provenance)
    if val_data.memory_provenance != memory_runtime:
        raise ValueError("Train and validation memory cache identities differ")
    binding = make_memory_binding(legacy_binding, memory_runtime)
    best_path, best_sha = None, None
    migration_provenance = None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
        kind = checkpoint_kind(saved, binding, legacy_binding, bounded=bounded)
        history = copy.deepcopy(saved.get("migration_provenance", {}).get("history", []))
        history.append(dict(source_resume=str(resume), source_resume_sha256=source_resume_sha256,
                            source_format=saved["format"], source_binding_kind=kind,
                            legacy_scientific_binding_exact_match=True))
        migration_provenance = dict(format="forward_spectra_memory_migration_v1", history=history,
                                    model_optimizer_rng_cursor_best_preserved=True,
                                    original_scientific_binding=copy.deepcopy(legacy_binding))
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        state = copy.deepcopy(saved["training_state"])
        transfer = copy.deepcopy(saved["transfer_provenance"])
        if hasattr(model, "restore_checkpoint_metadata"):
            model.restore_checkpoint_metadata(transfer)
        _restore_rng(saved["rng"])
        inherited, best_sha = saved.get("best_path"), saved.get("best_sha256")
        del saved
        if inherited:
            inherited = Path(inherited)
            if best_sha is None:
                if sha256(resume) != sha256(inherited) or state["stale"] != 0 or state["best_epoch"] != state["epoch"]:
                    raise ValueError("Unverifiable inherited best")
                best_sha = sha256(inherited)
            if sha256(inherited) != best_sha:
                raise ValueError("Inherited best changed")
            selected = torch.load(inherited, map_location="cpu", weights_only=False, mmap=True)
            checkpoint_kind(selected, binding, legacy_binding, bounded=bounded)
            if selected["training_state"]["best_epoch"] != state["best_epoch"]:
                raise ValueError("Inherited best has another selection protocol")
            del selected
            best_path = output/"checkpoint_best.pt"
            try:
                os.link(inherited, best_path)
            except OSError:
                shutil.copyfile(inherited, best_path)
    else:
        provenance_fn = getattr(model, "provenance", None)
        transfer = provenance_fn() if callable(provenance_fn) else copy.deepcopy(model.transfer_provenance)
    run = dict(format=FORMAT, **binding, legacy_binding=legacy_binding,
               migration_provenance=migration_provenance,
               source_resume_sha256=source_resume_sha256, transfer_provenance=transfer, bounded=bounded,
               source_resume=str(resume), full_split_counts={"train": len(train_data), "val": len(val_data)},
               model_parameters=sum(p.numel() for p in model.parameters()),
               selection_rule="minimum_full_validation_record_macro_task_loss",
               evaluation_input="structure_and_coordinates_only; no_spectrum_or_target_features",
               deterministic_algorithms=deterministic, cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    atomic_json(output/"run_config.json", run)
    batch_size, workers = int(settings["batch_size"]), int(config.get("workers", 2))
    evaluation_batch = int(settings.get("evaluation_batch_size", batch_size))
    val_loader = _loader(val_data, collator, evaluation_batch, workers, seed)
    start_updates, reason = state["updates"], "budget_complete"

    def stopped():
        return (output/"STOP").exists() or bool(control_root and (Path(control_root)/"STOP").exists())

    def save(name):
        path = output/name
        _save(path, dict(format=FORMAT, binding=binding, legacy_binding=legacy_binding,
                         migration_provenance=migration_provenance, source_resume_sha256=source_resume_sha256,
                         model=model.state_dict(), optimizer=optimizer.state_dict(),
                         training_state=copy.deepcopy(state), rng=_rng(), transfer_provenance=transfer,
                         bounded=bounded, best_path=str(best_path) if best_path else None, best_sha256=best_sha))
        return path

    if state["stale"] >= int(settings["patience"]):
        raise ValueError("An early-stopped experiment cannot silently restart")
    phase, optimizer_step_complete = "before_first_batch", False
    try:
        while state["epoch"] < int(settings["max_epochs"]):
            if stopped():
                reason = "manual_stop"; break
            epoch = state["epoch"]
            loader = _loader(train_data, collator, batch_size, workers, seed, epoch, True, state["offset"])
            model.train()
            running, examples, interrupted = state["epoch_sums"], state["epoch_records"], False
            progress = tqdm(loader, desc=f"{method}/{task} epoch {epoch+1}",
                            total=(len(train_data)+batch_size-1)//batch_size, initial=state["offset"]//batch_size)
            for batch in progress:
                phase, optimizer_step_complete = "forward_backward", False
                optimizer.zero_grad(set_to_none=True)
                target = batch["targets"].to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and settings.get("precision") == "bf16"):
                    prediction = model(move(batch["inputs"], device))
                terms = spectrum_terms(prediction, target, task, settings)
                loss = terms["loss"].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss before optimizer update")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings.get("grad_clip", 1.)),
                                                     error_if_nonfinite=True)
                phase = "optimizer_step"
                optimizer.step()
                optimizer_step_complete = True
                state["updates"] += 1; state["offset"] += len(target)
                phase = "after_successful_update"
                entry = dict(epoch=epoch+1, step=(state["offset"]+batch_size-1)//batch_size,
                             global_step=state["updates"], successful_updates=state["updates"],
                             **{key: float(value.mean().detach()) for key, value in terms.items()},
                             gradient_norm=float(norm), utc=dt.datetime.now(dt.timezone.utc).isoformat())
                append_json(output/"metrics.jsonl", entry)
                for key in ("loss", "mse", "balanced_mse", "cosine_loss", "cosine"):
                    running[key] = running.get(key, 0.) + entry[key]*len(target)
                examples += len(target)
                state["epoch_records"] = examples
                progress.set_postfix(loss=f"{entry['loss']:.5g}", mse=f"{entry['mse']:.4g}",
                                     balanced=f"{entry['balanced_mse']:.4g}", cosloss=f"{entry['cosine_loss']:.4g}",
                                     update=state["updates"])
                if state["updates"] % int(settings.get("last_save_interval", 1000)) == 0:
                    save("checkpoint_last.pt")
                if stopped() or (stop_after and state["updates"]-start_updates >= stop_after):
                    reason = "manual_stop" if stopped() else "bounded_stop_after"
                    interrupted = True; break
            if interrupted:
                break
            phase = "validation_and_checkpoint"
            result = evaluate(model, val_loader, device, task, settings)
            improved = state["best_loss"] is None or result["loss"] < state["best_loss"]-float(settings.get("min_delta", 1e-8))
            state["epoch"] += 1; state["offset"] = 0
            state.update(epoch_sums={}, epoch_records=0)
            if improved:
                state.update(best_loss=result["loss"], best_epoch=epoch+1, stale=0)
                best_path, best_sha = output/"checkpoint_best.pt", None
                save("checkpoint_best.pt"); best_sha = sha256(best_path)
            else:
                state["stale"] += 1
            save("checkpoint_last.pt")
            record = dict(epoch=epoch+1, global_step=state["updates"], train={key: value/max(1, examples) for key, value in running.items()},
                          validation=result, best=improved, best_epoch=state["best_epoch"], stale=state["stale"])
            append_json(output/"epoch_metrics.jsonl", record)
            print(json.dumps({"checkpoint": "best/last" if improved else "last", **record}, allow_nan=False), flush=True)
            if state["stale"] >= int(settings["patience"]):
                reason = "early_stopping"; break
    except Exception as error:
        if phase != "optimizer_step":
            save("checkpoint_last.pt")
        atomic_json(output/"failure.json", dict(error=repr(error), training_state=state, phase=phase,
            last_batch_optimizer_step_completed=optimizer_step_complete,
            optimizer_state_after_exception_certified=phase != "optimizer_step"))
        raise
    if stopped():
        reason = "manual_stop"
    save("checkpoint_last.pt")
    summary = dict(format=FORMAT, reason=reason, **state, bounded=bounded,
                   checkpoint_last=str(output/"checkpoint_last.pt"), checkpoint_best=str(best_path) if best_path else None,
                   finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    atomic_json(output/"summary.json", summary)
    if reason in {"budget_complete", "early_stopping"} and not bounded:
        if best_path is None or sha256(best_path) != best_sha:
            raise ValueError("Full test requires the unmodified validation-selected best")
        selected = torch.load(best_path, map_location="cpu", mmap=True, weights_only=False)
        model.load_state_dict(selected["model"], strict=True); del selected
        test_data = ForwardSpectrumDataset(root, "test", task, group=method)
        if test_data.memory_provenance != memory_runtime:
            raise ValueError("Test memory cache identity differs from train/validation")
        test_loader = _loader(test_data, collator, evaluation_batch, workers, seed)
        metrics = evaluate(model, test_loader, device, task, settings, output=output, final=True)
        report = dict(format="forward_spectra_test_v1", task=task, method=method, split="test",
                      checkpoint=str(best_path), checkpoint_sha256=best_sha, selected_epoch=state["best_epoch"],
                      selection=run["selection_rule"], metrics=metrics, transfer_provenance=transfer,
                      data_provenance_sha256=binding["data_provenance_sha256"],
                      protocol="common_retrained; paper_original_scores_are_separate",
                      task_spec=config["task_specs"][task], memory_runtime=memory_runtime,
                      migration_provenance=migration_provenance, source_resume_sha256=source_resume_sha256)
        report["artifacts"] = {name: sha256(output/name) for name in ("test_rows.jsonl", "fixed_test_examples.npz")}
        atomic_json(output/"test_report.json", report)
        summary["test_report"] = str(output/"test_report.json")
        atomic_json(output/"summary.json", summary)
    return summary
