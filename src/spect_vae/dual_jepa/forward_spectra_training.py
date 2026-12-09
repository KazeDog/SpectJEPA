"""Structure-only spectrum generation with matched, independent downstream runs.

The original pretraining objective and all historical experiments are untouched.
Dense HSQC predictions are streamed; only per-record metrics and eight fixed
examples are retained. Validation selects a checkpoint; test is run once.
"""
from __future__ import annotations

import copy
import functools
import datetime as dt
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import sha256
from .optical_training import atomic_json, append_json, move, _rng, _restore_rng, _save, _loader

FORMAT = "forward_spectra_training_v1"
TASKS = ("ir", "c_nmr", "h_nmr", "hsqc")
METHODS = ("jepa",)


def validate_settings(task, settings):
    for name, default in (("foreground_threshold", .01), ("prediction_threshold", .1)):
        value = float(settings.get(name, default))
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and in (0,1]")
    weight = float(settings.get("cosine_weight", 1.))
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("cosine_weight must be finite and nonnegative")
    if settings.get("objective", "mse" if task == "ir" else "balanced_mse_cosine") not in {"mse", "balanced_mse_cosine"}:
        raise ValueError("Unknown forward spectrum objective")


def spectrum_terms(prediction, target, task, settings):
    """Per-record losses in FP32, including a sparsity-aware NMR objective.

    Foreground and background receive equal weight when both exist. Empty
    spectra have no artificial cosine penalty. Foreground is a target-only
    training/evaluation mask and is never an encoder input.
    """
    validate_settings(task, settings)
    p, y = prediction.flatten(1).float(), target.flatten(1).float()
    if p.shape != y.shape:
        raise ValueError(f"Prediction/target shape mismatch: {p.shape}/{y.shape}")
    if not torch.isfinite(p).all() or not torch.isfinite(y).all() or (y < 0).any():
        raise FloatingPointError("Spectrum values must be finite and targets nonnegative")
    foreground = y >= (0.5 if task == "c_nmr" else float(settings.get("foreground_threshold", 0.01)))
    background = ~foreground
    squared = (p-y).square()
    absolute = (p-y).abs()
    nf, nb = foreground.sum(1), background.sum(1)
    fg_mse = (squared*foreground).sum(1)/nf.clamp_min(1)
    bg_mse = (squared*background).sum(1)/nb.clamp_min(1)
    balanced = (fg_mse*nf.gt(0) + bg_mse*nb.gt(0))/(nf.gt(0).float()+nb.gt(0).float()).clamp_min(1)
    cosine = F.cosine_similarity(p, y, dim=1, eps=1e-8)
    nonempty = y.square().sum(1).gt(0)
    cosine_loss = (1-cosine)*nonempty
    mse = squared.mean(1)
    objective = settings.get("objective", "mse" if task == "ir" else "balanced_mse_cosine")
    if objective not in {"mse", "balanced_mse_cosine"}:
        raise ValueError("Unknown forward spectrum objective")
    loss = mse if objective == "mse" else balanced + float(settings.get("cosine_weight", 1.))*cosine_loss
    active = p >= (0.5 if task == "c_nmr" else float(settings.get("prediction_threshold", 0.1)))
    tp, fp, fn = (active & foreground).sum(1), (active & background).sum(1), (~active & foreground).sum(1)
    return dict(loss=loss, mse=mse, mae=absolute.mean(1), cosine=cosine,
                balanced_mse=balanced, cosine_loss=cosine_loss,
                foreground_mae=(absolute*foreground).sum(1)/nf.clamp_min(1),
                foreground_bin_f1=2*tp/(2*tp+fp+fn).clamp_min(1),
                foreground_bin_precision=tp/(tp+fp).clamp_min(1),
                foreground_bin_recall=tp/(tp+fn).clamp_min(1),
                target_foreground_bins=nf.float(), nonempty=nonempty.float())


@torch.no_grad()
def evaluate(model, loader, device, task, settings, *, output=None, final=False):
    """Full, streaming, record-macro evaluation without dense prediction dumps."""
    model.eval()
    totals, zeros, count, example_predictions, example_targets, example_ids = {}, {}, 0, [], [], []
    spearman_sum, spearman_count, molecules = 0., 0, {}
    for batch in tqdm(loader, desc=f"{task} {'test' if final else 'validation'}", leave=False):
        y = batch["targets"].to(device, non_blocking=True)
        prediction = model(move(batch["inputs"], device))
        terms = spectrum_terms(prediction, y, task, settings)
        zero_terms = spectrum_terms(torch.zeros_like(y), y, task, settings)
        if final and task != "hsqc":
            from scipy.stats import rankdata
            p_cpu, y_cpu = prediction.flatten(1).float().cpu().numpy(), y.flatten(1).float().cpu().numpy()
            a, b = rankdata(p_cpu, axis=1), rankdata(y_cpu, axis=1)
            a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
            denom = np.sqrt((a*a).sum(1)*(b*b).sum(1))
            valid = denom > 0
            sr = np.divide((a*b).sum(1), denom, out=np.zeros(len(y_cpu)), where=valid)
            spearman_sum += float(sr[valid].sum()); spearman_count += int(valid.sum())
        cpu_terms = {key: value.cpu().numpy() for key, value in terms.items()}
        for i, identity in enumerate(batch.get("molecule_ids", batch["ids"])):
            item = molecules.setdefault(str(identity), {"n": 0, "sums": {}})
            item["n"] += 1
            for key, values in cpu_terms.items():
                item["sums"][key] = item["sums"].get(key, 0.) + float(values[i])
            if final and task != "hsqc":
                item["sums"]["spearman"] = item["sums"].get("spearman", 0.) + float(sr[i])
        for key, value in terms.items():
            totals[key] = totals.get(key, 0.) + float(value.double().sum())
            zeros[key] = zeros.get(key, 0.) + float(zero_terms[key].double().sum())
        if final and output:
            for i, identifier in enumerate(batch["ids"]):
                row = {"id": str(identifier), "smiles": batch["smiles"][i],
                       **{key: float(values[i]) for key, values in cpu_terms.items()}}
                if task != "hsqc":
                    row["spearman"] = float(sr[i]) if valid[i] else None
                append_json(Path(output)/"test_rows.jsonl", row)
            remaining = max(0, 8-len(example_ids))
            if remaining:
                example_predictions.extend(prediction[:remaining].float().cpu().numpy())
                example_targets.extend(y[:remaining].float().cpu().numpy())
                example_ids.extend(batch["ids"][:remaining])
        count += len(y)
    if not count:
        raise ValueError("Empty full evaluation")
    result = {key: value/count for key, value in totals.items()}
    result.update(records=count, aggregation="macro_mean_per_original_record", rmse=float(np.sqrt(result["mse"])),
                  zero_spectrum_baseline={key: value/count for key, value in zeros.items()})
    result["molecule_macro"] = {key: float(np.mean([item["sums"][key]/item["n"] for item in molecules.values()]))
                                for key in next(iter(molecules.values()))["sums"]}
    result["molecule_macro"]["molecules"] = len(molecules)
    result["molecule_macro"]["identity"] = "InChIKey14"
    if final:
        result["spearman"] = spearman_sum/count if task != "hsqc" else None
        result["spearman_defined_only"] = spearman_sum/spearman_count if spearman_count else None
        result["spearman_defined_records"] = spearman_count
        result["spearman_policy"] = "macro_over_all_1D_records; undefined_as_zero; HSQC_not_computed"
        result["foreground_metric_scope"] = "thresholded_grid_bins; not_ppm_tolerance_peak_matching"
        if output and example_ids:
            np.savez_compressed(Path(output)/"fixed_test_examples.npz", ids=np.asarray(example_ids),
                                prediction=np.stack(example_predictions), target=np.stack(example_targets))
    return result


def _execution_policy(function):
    """Keep scripted e3nn arithmetic stable across fresh/resumed processes.

    Historical recipes without this explicit policy retain their old behavior.
    Scope includes forward, backward and final validation/test, then restores
    the caller's TorchScript setting even if training raises.
    """
    @functools.wraps(function)
    def wrapped(config, *args, **kwargs):
        policy = config.get("execution")
        if policy is None:
            return function(config, *args, **kwargs)
        if (not isinstance(policy, dict) or set(policy) != {"torchscript_optimized"}
                or type(policy["torchscript_optimized"]) is not bool):
            raise ValueError("Unknown explicit forward execution policy")
        with torch.jit.optimized_execution(policy["torchscript_optimized"]):
            return function(config, *args, **kwargs)
    return wrapped


@_execution_policy
def train(config, task, method, output, *, resume=None, stop_after=0, train_limit=0, val_limit=0,
          device="cuda", control_root=None):
    from .forward_spectra_data import ForwardSpectrumDataset, ForwardSpectrumCollator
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
    runtime = config.get("input_runtime", {}).get(task)
    runtime_files = []
    if runtime is not None:
        accepted = {"h_nmr": "lossless_zstd_shared_v1", "c_nmr": "binary512_shared_memory_v1"}
        if (set(runtime) != {"kind", "cache_root", "provenance_sha256"}
                or runtime["kind"] != accepted.get(task)):
            raise ValueError("Unsupported explicit forward-spectrum input runtime")
        if sha256(Path(runtime["cache_root"])/"provenance.json") != runtime["provenance_sha256"]:
            raise ValueError("Forward-spectrum cache provenance SHA256 differs")
        if task == "h_nmr":
            from .forward_spectra_zstd_data import ZstdForwardSpectrumDataset as CachedDataset
            runtime_files = ["forward_spectra_zstd_data.py", "zstd_codec.py"]
        else:
            from .forward_spectra_memory_data import MemoryForwardSpectrumDataset as CachedDataset
            runtime_files = ["forward_spectra_memory_data.py"]
        def dataset(root, split, task, group, limit=0):
            return CachedDataset(root, split, task, group, limit, cache_root=runtime["cache_root"])
        ForwardSpectrumDataset = dataset
    train_data = ForwardSpectrumDataset(root, "train", task, group=method, limit=train_limit)
    val_data = ForwardSpectrumDataset(root, "val", task, group=method, limit=val_limit)
    if runtime is not None:
        atomic_json(output/"cache_preload_report.json", {
            "zstd_provenance" if task == "h_nmr" else "memory_provenance": train_data.memory_provenance,
            "runtime": train_data.memory_runtime_report})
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
    files = ["forward_spectra_training.py", "forward_spectra_models.py", "forward_spectra_data.py",
             "optical_training.py", "optical_models.py", "unimol_encoder.py", "detanet_encoder.py"]
    files += runtime_files
    binding = dict(config=config, task=task, method=method, train_limit=train_limit, val_limit=val_limit,
                   data_provenance_sha256=sha256(root/"provenance.json"),
                   source_code_sha256={name: sha256(Path(__file__).parent/name) for name in files})
    bounded = bool(train_limit or val_limit or stop_after)
    best_path, best_sha = None, None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
        if saved.get("format") != FORMAT or saved["binding"] != binding:
            raise ValueError("Resume source, data, limits or protocol changed")
        if saved.get("bounded") and not bounded:
            raise ValueError("A bounded check checkpoint cannot initialize formal continuation")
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
            if selected["binding"] != binding or selected["training_state"]["best_epoch"] != state["best_epoch"]:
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
    run = dict(format=FORMAT, **binding, transfer_provenance=transfer, bounded=bounded,
               source_resume=str(resume) if resume else None, full_split_counts={"train": len(train_data), "val": len(val_data)},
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
        _save(path, dict(format=FORMAT, binding=binding, model=model.state_dict(), optimizer=optimizer.state_dict(),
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
        test_loader = _loader(test_data, collator, evaluation_batch, workers, seed)
        metrics = evaluate(model, test_loader, device, task, settings, output=output, final=True)
        report = dict(format="forward_spectra_test_v1", task=task, method=method, split="test",
                      checkpoint=str(best_path), checkpoint_sha256=best_sha, selected_epoch=state["best_epoch"],
                      selection=run["selection_rule"], metrics=metrics, transfer_provenance=transfer,
                      data_provenance_sha256=binding["data_provenance_sha256"],
                      protocol="common_retrained; paper_original_scores_are_separate",
                      task_spec=config["task_specs"][task])
        report["artifacts"] = {name: sha256(output/name) for name in ("test_rows.jsonl", "fixed_test_examples.npz")}
        atomic_json(output/"test_report.json", report)
        summary["test_report"] = str(output/"test_report.json")
        atomic_json(output/"summary.json", summary)
    return summary
