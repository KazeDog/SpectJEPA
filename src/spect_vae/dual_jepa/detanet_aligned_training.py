"""Independent DetaNet-aligned UV training, with an explicit common budget.

The author UV readout/kernel are recovered; the original UV loop and split IDs
are not. Adam/AMSGrad, epoch validation, plateau scheduling and early stopping
below are a declared reconstruction, never a claim of the unpublished loop.
Nothing in this module imports or modifies the historical running trainers.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
import yaml

from .optical_generation import spectrum_metrics


FORMAT = "detanet_aligned_uv_training_v1"
CHECKPOINT_FORMAT = "detanet_aligned_uv_checkpoint_v1"
REPO = Path(__file__).resolve().parents[3]
DEFAULTS = dict(epochs=150, batch_size=64, validation_batch_size=64,
    learning_rate=1e-3, amsgrad=True, weight_decay=0., scheduler_factor=.5,
    scheduler_patience=5, min_lr=1e-6, early_stop_patience=10,
    min_delta=0., save_interval=1000, num_workers=2, gradient_clip=1., deterministic=True)
RECIPE = {
    "loss": "mean_squared_error_on_raw_240_point_uv_values",
    "optimizer": "Adam_AMSGrad_FP32",
    "validation": "complete_validation_once_per_full_epoch",
    "selection": "minimum_record_macro_validation_MSE; test_never_selects",
    "budget": "common_reconstructed_budget_not_recovered_original_UV_training_loop",
    "scheduler": "ReduceLROnPlateau_per_full_validation; explicit_factor_patience_and_positive_floor_in_config",
    "early_stop": "complete_nonimproving_validations; explicit_patience_in_config",
    "gradient_clip": "common_reconstructed_finite_gradient_protection",
    "test": "unbounded_normal_completion_only; fixed_validation_best_once",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def resolve_path(value):
    """Resolve the documented data default without mutating process variables."""
    value = str(value)
    default_root = str(REPO.parents[1] / "datas" / "spect")
    data_root = os.environ.get("SPECT_DATA_ROOT", default_root)
    value = value.replace("${SPECT_DATA_ROOT}", data_root).replace("$SPECT_DATA_ROOT", data_root)
    value = os.path.expandvars(value)
    if "$" in value:
        raise ValueError(f"Unresolved environment variable in aligned UV path: {value}")
    return Path(value).expanduser().resolve()


def normalize_config(config):
    if not isinstance(config, dict) or config.get("format") != FORMAT:
        raise ValueError(f"Aligned UV config format must be {FORMAT}")
    if set(config) - {"format", "data", "model", "training", "description"}:
        raise ValueError("Unknown aligned UV top-level configuration fields")
    data, model, settings = (config.get(name, {}) for name in ("data", "model", "training"))
    if not all(isinstance(item, dict) for item in (data, model, settings)):
        raise ValueError("Aligned UV configuration sections must be mappings")
    if set(data) != {"root"} or set(model) - {"seed"} or set(settings) - set(DEFAULTS):
        raise ValueError("Unknown or missing aligned UV configuration fields")
    result = copy.deepcopy(config)
    result["data"] = {"root": str(resolve_path(data["root"]))}
    result["model"] = {"seed": model.get("seed", 42)}
    result["training"] = training = {**DEFAULTS, **settings}
    if isinstance(result["model"]["seed"], bool) or not isinstance(result["model"]["seed"], int):
        raise ValueError("Model seed must be an integer")
    for name in ("epochs", "batch_size", "validation_batch_size", "scheduler_patience",
                 "early_stop_patience", "save_interval", "num_workers"):
        value = training[name]
        minimum = 0 if name in {"scheduler_patience", "num_workers"} else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid aligned UV integer setting: {name}")
    if training["epochs"] > 150:
        raise ValueError("This common protocol caps training at 150 full epochs")
    if not isinstance(training["deterministic"], bool):
        raise ValueError("Aligned UV deterministic policy must be an explicit boolean")
    for name in ("learning_rate", "weight_decay", "scheduler_factor", "min_lr", "min_delta", "gradient_clip"):
        value = training[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid aligned UV numeric setting: {name}")
    if (training["learning_rate"] <= 0 or training["min_lr"] <= 0
            or training["min_lr"] > training["learning_rate"]
            or training["weight_decay"] < 0 or training["min_delta"] < 0
            or training["gradient_clip"] <= 0 or not 0 < training["scheduler_factor"] < 1
            or training["amsgrad"] is not True):
        raise ValueError("Invalid Adam/AMSGrad, learning-rate floor, clipping or selection settings")
    return result


def load_config(path):
    return normalize_config(yaml.safe_load(Path(path).read_text()))


def _device_preflight(value):
    """CPU must never touch CUDA; CUDA may address exactly one visible card."""
    device = torch.device(value)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda" or device.index not in {None, 0}:
        raise ValueError("Aligned UV supports CPU or a single visible CUDA device at local index 0")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or "," in visible or visible == "-1":
        raise ValueError("CUDA execution requires exactly one explicit CUDA_VISIBLE_DEVICES selector")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("CUDA execution requires exactly one actually visible CUDA device")
    return torch.device("cuda:0")


def configure_execution_policy(device, *, deterministic):
    """Fix algorithm choices before any CUDA work and record their exact values.

    A caller's conflicting workspace is never silently replaced. Deterministic
    operation failures are errors, not a reason to downgrade the audit policy.
    """
    device = torch.device(device)
    workspace = None
    if device.type == "cuda":
        if deterministic:
            workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if workspace != ":4096:8":
                raise ValueError("Deterministic aligned UV requires CUBLAS_WORKSPACE_CONFIG=:4096:8; "
                                 "the existing conflicting value was preserved")
        else:
            workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    return {"deterministic_algorithms": deterministic, "deterministic_warn_only": False,
            "cublas_workspace_config": workspace,
            "cudnn_benchmark": False if device.type == "cuda" else None,
            "cudnn_deterministic": deterministic if device.type == "cuda" else None,
            "tf32": False, "precision": "float32"}


def rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if (state["cuda"] is None) != (device.type == "cpu"):
        raise ValueError("Exact aligned UV resume cannot change between CPU and CUDA")
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    # torch.manual_seed seeds all CUDA generators too, even for a CPU run.
    # Seed the CPU generator directly, and only the admitted GPU if requested.
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def move(value, device):
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value.to(device, non_blocking=False) if isinstance(value, torch.Tensor) else value


def make_loader(dataset, collator, settings, seed, *, epoch=1, cursor=0, train=False):
    batch_size = settings["batch_size"] if train else settings["validation_batch_size"]
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(len(dataset), generator=generator).tolist() if train else list(range(len(dataset)))
    order = order[cursor * batch_size:]
    # The dedicated generator prevents iterator construction on resume from
    # consuming the model's dropout RNG stream. Dataset transforms are deterministic.
    return DataLoader(Subset(dataset, order), batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=settings["num_workers"], collate_fn=collator,
        generator=generator, persistent_workers=False, pin_memory=False)


def source_binding(root=None):
    """Bind active internal/author Python sources, excluding archived backups.

    Hidden sync backups are historical files, never import dependencies. Their
    existence/content may differ between servers without changing execution.
    Every actual active source still participates in strict resume binding.
    The root override is only for the filesystem policy fixture.
    """
    root = REPO if root is None else Path(root).resolve()
    files = list((root / "src" / "spect_vae" / "dual_jepa").rglob("*.py"))
    files += [root / "scripts" / name for name in (
        "train_detanet_aligned_uv.py") if (root / "scripts" / name).is_file()]
    return {str(path.relative_to(root)): sha256(path) for path in sorted(set(files))
            if not any(part.startswith(".") or part in {"__pycache__", "backups"}
                       for part in path.relative_to(root).parts)}


def _identity_binding(dataset):
    frame = dataset.metadata
    names = [name for name in ("id", "inchikey14", "qm9_id", "split") if name in frame]
    records = [[str(value) for value in row] for row in frame[names].itertuples(index=False, name=None)]
    return {"records": len(dataset), "columns": names, "ordered_identity_sha256": canonical_hash(records),
            "protocol": copy.deepcopy(dataset.protocol_metadata)}


def execution_binding(config, datasets, config_path):
    root = Path(config["data"]["root"])
    # train construction verified every recorded artifact. These digests bind
    # both geometry and labels, plus the unchanged full molecular split list.
    manifest = copy.deepcopy(datasets["train"].provenance)
    return {"config": config,
        "config_file_sha256": sha256(config_path) if config_path is not None else None,
        "source_code_sha256": source_binding(),
        "dataset": {"root": str(root), "provenance_sha256": sha256(root / "provenance.json"),
            "complete_sha256": sha256(root / "COMPLETE.json"), "provenance": manifest,
            "views": {split: _identity_binding(data) for split, data in datasets.items()}},
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda, "visible_cuda_devices": 0,
            "tf32": False, "precision": "float32", "single_process": True}}


def evaluate(model, dataset, collator, settings, seed, device, *, description):
    model.eval()
    predictions, targets, identities = [], [], []
    with torch.no_grad():
        for batch in tqdm(make_loader(dataset, collator, settings, seed), desc=description, leave=False):
            observed = move(batch["inputs"], device)
            target = batch["targets"]
            prediction = model(observed)
            if prediction.shape != target.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite or misaligned aligned UV evaluation output")
            predictions.append(prediction.detach().cpu().float().numpy())
            targets.append(target.detach().cpu().float().numpy())
            identities.extend({"id": str(record), "inchikey14": str(key), "qm9_id": str(qm9)}
                for record, key, qm9 in zip(batch["ids"], batch["inchikey14"], batch["qm9_ids"]))
    if len(identities) != len(dataset) or len({row["id"] for row in identities}) != len(dataset):
        raise ValueError("Evaluation did not visit each fixed UV record exactly once")
    predictions, targets = np.concatenate(predictions), np.concatenate(targets)
    return spectrum_metrics(predictions, targets), predictions, targets, identities


def _load_verified(path, expected):
    if not expected or len(expected) != 64 or sha256(path) != expected:
        raise ValueError("Supplied resume checkpoint SHA256 does not match")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Not a DetaNet-aligned UV checkpoint")
    return state


def _model_without_initialization(metadata):
    result = copy.deepcopy(metadata)
    result.pop("initialization", None)
    return result


def _optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            # Adam step counters remain on CPU for non-capturable Adam.
            if isinstance(value, torch.Tensor) and key != "step":
                state[key] = value.to(device)


def assert_finite_checkpoint(model, optimizer):
    """Never certify a checkpoint with a corrupt parameter, buffer or Adam state.

    This runs at each serialization boundary (including initial admission),
    rather than copying all optimizer moments after every successful batch.
    Finite-gradient protection still runs before every optimizer update.
    """
    groups = {}
    tensors = list(model.parameters()) + list(model.buffers())
    tensors += [value for state in optimizer.state.values() for value in state.values()
                if isinstance(value, torch.Tensor)]
    for tensor in tensors:
        if tensor.is_floating_point() or tensor.is_complex():
            groups.setdefault(tensor.device, []).append(torch.isfinite(tensor.detach()).all())
    for values in groups.values():
        if not bool(torch.stack(values).all()):
            raise FloatingPointError("Refusing to checkpoint nonfinite model/buffer/Adam state")


def run_training(config, *, output, method, device="cuda", config_path=None,
        initialize=None, initialize_sha256=None, resume=None, resume_sha256=None,
        max_updates=0, limit_per_split=0, stop_files=(), model_factory=None,
        dataset_factory=None, collator_factory=None, binding_factory=None,
        stop_requested=None):
    """Run an explicitly invoked new experiment or exact resume into a new dir.

    ``max_updates`` is a TOTAL successful-update target, including resumed
    updates. A bounded checkpoint may resume bounded, never become a formal
    source. Factory injection is solely a bounded lightweight verification path.
    Test is never constructed/evaluated for bounded, STOP or failed runs.
    """
    config = normalize_config(config)
    settings, seed = config["training"], config["model"]["seed"]
    output = resolve_path(output)
    if output.exists():
        raise FileExistsError("Aligned UV training requires a NEW output directory")
    if method != "jepa":
        raise ValueError("Unknown aligned UV model method")
    # This precedes dataset loading and model construction; a mistaken default
    # CUDA visibility can never allocate on unrelated cards.
    execution_policy = configure_execution_policy(device, deterministic=settings["deterministic"])
    device = _device_preflight(device)
    for name, value in (("max_updates", max_updates), ("limit_per_split", limit_per_split)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if resume is not None and (initialize is not None or initialize_sha256 is not None):
        raise ValueError("Resume cannot initialize JEPA again")
    if resume is None and resume_sha256 is not None:
        raise ValueError("Resume SHA256 supplied without a resume checkpoint")
    if resume is None and method == "jepa" and (initialize is None or not initialize_sha256):
        raise ValueError("Fresh JEPA training requires explicit source checkpoint and SHA256")
    fixture = any(item is not None for item in (model_factory, dataset_factory, collator_factory, binding_factory))
    if fixture and not all(item is not None for item in (model_factory, dataset_factory, collator_factory, binding_factory)):
        raise ValueError("Verification injection requires all four factories")
    bounded = bool(max_updates or limit_per_split or fixture)
    previous = _load_verified(resolve_path(resume), resume_sha256) if resume is not None else None
    if previous is not None and previous.get("bounded") and not bounded:
        raise ValueError("A bounded checkpoint cannot seed or resume formal training")
    if model_factory is None:
        from .detanet_aligned_models import AlignedUVModel
        from .detanet_aligned_data import DetaNetAlignedUVDataset, DetaNetAlignedUVCollator
        model_factory, dataset_factory = AlignedUVModel, DetaNetAlignedUVDataset
        collator_factory = DetaNetAlignedUVCollator
        binding_factory = execution_binding
    datasets = {split: dataset_factory(config["data"]["root"], split,
        verify=(split == "train"), limit=limit_per_split) for split in ("train", "val")}
    if any(len(data) < 1 for data in datasets.values()):
        raise ValueError("Aligned UV requires nonempty train and validation")
    data_bounded = any(data.protocol_metadata.get("bounded", False) for data in datasets.values())
    if data_bounded and not bounded:
        raise ValueError("A bounded dataset cannot silently become a formal training dataset")
    binding = binding_factory(config, datasets, config_path)
    binding.update(method=method, limit_per_split=limit_per_split, verification_fixture=fixture)
    binding.setdefault("runtime", {}).update(device_kind=device.type,
        visible_cuda_devices=1 if device.type == "cuda" else 0,
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        execution_policy=execution_policy)
    binding_hash = canonical_hash(binding)
    if previous is not None:
        if (previous.get("binding_sha256") != binding_hash or previous.get("binding") != binding
                or previous.get("method") != method):
            raise ValueError("Resume config/data/source/runtime binding differs from the source checkpoint")
        if max_updates and max_updates <= previous["progress"]["updates"]:
            raise ValueError("Total max_updates must exceed the source successful-update count")
    seed_all(seed, device)
    model = model_factory(method=method, seed=seed)
    if previous is None and method == "jepa":
        model.initialize_jepa(resolve_path(initialize), expected_sha256=initialize_sha256)
    if previous is not None:
        if _model_without_initialization(model.metadata()) != _model_without_initialization(previous["model_metadata"]):
            raise ValueError("Resume model architecture or author provenance differs")
        model.load_state_dict(previous["model"], strict=True)
        model.initialization = copy.deepcopy(previous["model_metadata"]["initialization"])
    model = model.to(torch.device(device)).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
        amsgrad=settings["amsgrad"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
        factor=settings["scheduler_factor"], patience=settings["scheduler_patience"],
        min_lr=settings["min_lr"], threshold=0., threshold_mode="abs", eps=0.)
    progress = dict(epoch=1, next_batch=0, updates=0, epoch_loss_sum=0., epoch_records=0,
                    best_mse=None, best_epoch=None, best_update=None, bad_epochs=0,
                    completed_epochs=0)
    best_artifact = None
    if previous is not None:
        progress = copy.deepcopy(previous["progress"])
        if (progress["epoch"] != progress["completed_epochs"] + 1
                or progress["next_batch"] < 0
                or progress["next_batch"] > math.ceil(len(datasets["train"]) / settings["batch_size"])):
            raise ValueError("Invalid aligned UV checkpoint epoch/cursor")
        optimizer.load_state_dict(previous["optimizer"])
        _optimizer_to(optimizer, torch.device(device))
        scheduler.load_state_dict(previous["scheduler"])
        if progress["best_mse"] is not None:
            if previous.get("checkpoint_role") == "best":
                best_path, best_sha = resolve_path(resume), resume_sha256
            else:
                artifact = previous.get("best_artifact") or {}
                if not artifact.get("path") or not artifact.get("sha256"):
                    raise ValueError("Resume checkpoint is missing validation-best provenance")
                best_path, best_sha = Path(artifact["path"]), artifact["sha256"]
            best = _load_verified(best_path, best_sha)
            if (best.get("checkpoint_role") != "best" or best.get("binding_sha256") != binding_hash
                    or best["progress"]["best_mse"] != progress["best_mse"]
                    or best["progress"]["best_update"] != progress["best_update"]):
                raise ValueError("Inherited validation-best artifact disagrees with the resume state")
            best_artifact = {"path": str(best_path), "sha256": best_sha}
        restore_rng(previous["rng"], device)
    collator = collator_factory()
    output.mkdir(parents=True, exist_ok=False)
    if best_artifact is not None:
        shutil.copyfile(best_artifact["path"], output / "checkpoint_best.pt")
        best_artifact = {"path": str(output / "checkpoint_best.pt"), "sha256": best_artifact["sha256"]}
    resume_provenance = None if previous is None else {
        "path": str(resolve_path(resume)), "sha256": resume_sha256,
        "source_updates": previous["progress"]["updates"],
        "source_output": previous.get("output"), "source_bounded": previous["bounded"]}
    run_config = {"format": FORMAT, "started": now(), "config": config, "method": method,
        "model": model.metadata(), "recipe": RECIPE, "binding": binding, "binding_sha256": binding_hash,
        "bounded": bounded, "verification_fixture": fixture, "max_updates_total": max_updates,
        "limit_per_split": limit_per_split, "resume": resume_provenance, "device": str(device),
        "execution_policy": execution_policy,
        "test_policy": RECIPE["test"], "counts": {key: len(value) for key, value in datasets.items()}}
    atomic_json(output / "run_config.json", run_config)
    signal_stop = {"requested": False}
    old_handlers = {}
    def on_signal(signum, _frame):
        signal_stop["requested"] = True
    # Signal handling is cooperative: finish the current successful update,
    # then save. A KeyboardInterrupt inside a step is never certified exact.
    if not fixture:
        for signum in (signal.SIGTERM, signal.SIGINT):
            old_handlers[signum] = signal.signal(signum, on_signal)
    stops = [output / "STOP", *(resolve_path(path) for path in stop_files)]

    def should_stop():
        return signal_stop["requested"] or any(path.exists() for path in stops) or bool(stop_requested and stop_requested())

    def save(role):
        assert_finite_checkpoint(model, optimizer)
        payload = {"format": CHECKPOINT_FORMAT, "method": method, "output": str(output),
            "saved": now(), "checkpoint_role": role, "model": model.state_dict(),
            "model_metadata": model.metadata(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": rng_state(device), "progress": copy.deepcopy(progress),
            "binding": binding, "binding_sha256": binding_hash, "bounded": bounded,
            "verification_fixture": fixture, "recipe": RECIPE, "resume": resume_provenance,
            "execution_policy": execution_policy,
            "best_artifact": copy.deepcopy(best_artifact)}
        path = output / f"checkpoint_{role}.pt"
        atomic_torch(path, payload)
        append_json(output / "events.jsonl", {"type": "checkpoint", "time": now(),
            "role": role, "path": str(path), "epoch": progress["epoch"],
            "next_batch": progress["next_batch"], "updates": progress["updates"],
            "best_mse": progress["best_mse"]})
        tqdm.write(f"Saved {role}: epoch={progress['epoch']} batch={progress['next_batch']} "
                   f"update={progress['updates']} best_val_mse={progress['best_mse']} -> {path}")
        return {"path": str(path), "sha256": sha256(path)}

    status = "running"
    test_phase = "not_started"
    try:
        # Always retain the admitted starting state, including initial Adam/RNG.
        save("last")
        while progress["epoch"] <= settings["epochs"] and progress["bad_epochs"] < settings["early_stop_patience"]:
            if should_stop():
                status = "manual_stop"
                break
            if max_updates and progress["updates"] >= max_updates:
                status = "bounded_complete"
                break
            epoch = progress["epoch"]
            total_batches = math.ceil(len(datasets["train"]) / settings["batch_size"])
            model.train()
            bar = tqdm(make_loader(datasets["train"], collator, settings, seed,
                epoch=epoch, cursor=progress["next_batch"], train=True),
                total=total_batches, initial=progress["next_batch"], desc=f"UV {method} epoch {epoch}")
            for batch in bar:
                if should_stop():
                    status = "manual_stop"
                    break
                optimizer.zero_grad(set_to_none=True)
                observed, target = move(batch["inputs"], device), batch["targets"].to(device)
                prediction = model(observed)
                if (prediction.shape != target.shape or prediction.dtype != torch.float32
                        or not torch.isfinite(prediction).all() or not torch.isfinite(target).all()):
                    raise FloatingPointError("Nonfinite, non-FP32 or misaligned aligned UV training values")
                loss = F.mse_loss(prediction, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite aligned UV training loss")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                    settings["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                count = len(target)
                progress["updates"] += 1
                progress["next_batch"] += 1
                progress["epoch_loss_sum"] += float(loss.detach()) * count
                progress["epoch_records"] += count
                record = {"type": "train", "time": now(), "epoch": epoch,
                    "batch": progress["next_batch"], "batches_per_epoch": total_batches,
                    "updates": progress["updates"], "records": count,
                    "loss": float(loss.detach()), "total_loss": float(loss.detach()),
                    "mse_loss": float(loss.detach()), "gradient_norm": float(grad_norm),
                    "learning_rate": optimizer.param_groups[0]["lr"]}
                append_json(output / "metrics.jsonl", record)
                bar.set_postfix(loss=f"{record['loss']:.6g}", total=f"{record['total_loss']:.6g}",
                    lr=f"{record['learning_rate']:.3g}", update=progress["updates"])
                if progress["updates"] % settings["save_interval"] == 0:
                    save("last")
                if should_stop():
                    status = "manual_stop"
                    break
                if max_updates and progress["updates"] >= max_updates:
                    status = "bounded_complete"
                    break
            bar.close()
            if status != "running":
                break
            if progress["next_batch"] != total_batches or progress["epoch_records"] != len(datasets["train"]):
                raise ValueError("Full-epoch training cursor/exposure accounting differs")
            metrics, _, _, _ = evaluate(model, datasets["val"], collator, settings,
                seed, device, description=f"UV validation epoch {epoch}")
            current = metrics["mse"]
            improved = progress["best_mse"] is None or current < progress["best_mse"] - settings["min_delta"]
            if improved:
                progress.update(best_mse=current, best_epoch=epoch, best_update=progress["updates"], bad_epochs=0)
            else:
                progress["bad_epochs"] += 1
            scheduler.step(current)
            epoch_record = {"type": "validation", "time": now(), "epoch": epoch,
                "updates": progress["updates"], "train_mse": progress["epoch_loss_sum"] / progress["epoch_records"],
                "validation": metrics, "improved": improved, "best_mse": progress["best_mse"],
                "bad_epochs": progress["bad_epochs"], "learning_rate": optimizer.param_groups[0]["lr"],
                "full_epoch_train_records": progress["epoch_records"], "full_validation_records": len(datasets["val"])}
            append_json(output / "metrics.jsonl", epoch_record)
            append_json(output / "epoch_metrics.jsonl", epoch_record)
            tqdm.write(f"UV epoch={epoch} update={progress['updates']} train_total/mse={epoch_record['train_mse']:.8g} "
                f"valid_total/mse={current:.8g} cosine={metrics['cosine']:.6f} "
                f"best={progress['best_mse']:.8g} lr={optimizer.param_groups[0]['lr']:.3g}")
            progress.update(epoch=epoch + 1, next_batch=0, epoch_loss_sum=0., epoch_records=0,
                completed_epochs=epoch)
            if improved:
                best_artifact = save("best")
            save("last")
        if status == "running":
            if should_stop():
                status = "manual_stop"
            else:
                status = "early_stop" if progress["bad_epochs"] >= settings["early_stop_patience"] else "complete"
        save("last")
        summary = {"format": FORMAT, "status": status, "finished": now(), "bounded": bounded,
            "method": method, "progress": copy.deepcopy(progress), "binding_sha256": binding_hash,
            "best_artifact": best_artifact, "test": None}
        if not bounded and status in {"complete", "early_stop"}:
            if best_artifact is None:
                raise ValueError("Normal completion has no fixed validation-best checkpoint")
            best = _load_verified(best_artifact["path"], best_artifact["sha256"])
            model.load_state_dict(best["model"], strict=True)
            test_phase = "loading_dataset"
            test_data = dataset_factory(config["data"]["root"], "test", verify=False, limit=0)
            if test_data.protocol_metadata.get("bounded", False):
                raise ValueError("Formal final test cannot use a bounded dataset")
            test_phase = "inference_started"
            metrics, predictions, targets, identities = evaluate(model, test_data, collator,
                settings, seed, device, description="UV fixed validation-best test")
            test_phase = "writing_artifacts_after_complete_inference"
            np.save(output / "test_predictions.npy", predictions, allow_pickle=False)
            np.save(output / "test_targets.npy", targets, allow_pickle=False)
            atomic_json(output / "test_identities.json", identities)
            report = {"format": FORMAT, "split": "test", "complete_fixed_test": True,
                "method": method, "metrics": metrics, "checkpoint": best_artifact,
                "selection": {"rule": RECIPE["selection"], "epoch": progress["best_epoch"],
                    "updates": progress["best_update"], "validation_mse": progress["best_mse"]},
                "binding_sha256": binding_hash, "model": model.metadata(),
                "dataset": _identity_binding(test_data), "recipe": RECIPE,
                "artifacts": {name: sha256(output / name) for name in (
                    "test_predictions.npy", "test_targets.npy", "test_identities.json")}}
            atomic_json(output / "test_report.json", report)
            summary["test"] = {"path": str(output / "test_report.json"),
                "sha256": sha256(output / "test_report.json"), "metrics": metrics}
            test_phase = "complete"
        atomic_json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        # A failed/incomplete batch may have advanced dropout RNG or BN buffers.
        # Never overwrite the most recent known-safe complete-update checkpoint.
        atomic_json(output / "failure.json", {"time": now(), "status": "failed", "error": repr(error),
            "progress_observed": progress, "safe_resume": str(output / "checkpoint_last.pt"),
            "safe_resume_sha256": sha256(output / "checkpoint_last.pt") if (output / "checkpoint_last.pt").exists() else None,
            "failed_batch_not_certified_for_resume": True,
            "test_phase": test_phase,
            "test_attempted": test_phase != "not_started",
            "test_performed": test_phase in {"inference_started", "writing_artifacts_after_complete_inference", "complete"},
            "complete_test_inference": test_phase in {"writing_artifacts_after_complete_inference", "complete"}})
        raise
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
