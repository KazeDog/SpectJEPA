"""Independent, single-device optical fine-tuning with a locked common protocol.

No existing pretraining/retrieval run is resumed or modified. Test decoding is
performed once, after validation selects a checkpoint. New source/checkpoint
provenance is saved alongside every run.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import yaml

from .data import sha256
from .optical_generation import (SmilesVocabulary, pad_sequences, beam_smiles,
                                 structure_metrics, spectrum_metrics)
from .unimol_encoder import SYMBOLS


FORMAT = "optical_common_training_v1"
ROUTES = ("forward_raman", "forward_uv", "reverse_raman", "reverse_uv", "reverse_ir_uv")


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def move(value, device):
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value


class TaskDataset(Dataset):
    def __init__(self, root, split, route, *, limit=0):
        from .optical_data import OpticalBenchmarkDataset
        if route not in ROUTES or split not in {"train", "val", "test"}:
            raise ValueError("Unknown optical split or task")
        self.base = OpticalBenchmarkDataset(root, split=split, route=route, available_only=True)
        self.route, self.split = route, split
        self.indices = list(range(min(len(self.base), limit))) if limit else list(range(len(self.base)))
        if not self.indices:
            raise ValueError(f"No available {route}/{split} examples")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base[self.indices[index]]


def _geometry_batch(rows, heavy):
    key = "heavy_geometry" if heavy else "geometry"
    geometry = [row[key] for row in rows]
    length = max(len(item["atomic_numbers"]) for item in geometry)
    batch = len(rows)
    z = torch.zeros(batch, length, dtype=torch.long)
    xyz = torch.zeros(batch, length, 3)
    valid = torch.zeros(batch, length, dtype=torch.bool)
    for i, item in enumerate(geometry):
        numbers = np.asarray(item["atomic_numbers"], dtype=np.int64)
        positions = np.asarray(item["positions"], dtype=np.float32)
        if not len(numbers) or positions.shape != (len(numbers), 3) or not np.isfinite(positions).all():
            raise ValueError("Invalid observed QM9S geometry")
        z[i, :len(numbers)] = torch.as_tensor(numbers.copy())
        xyz[i, :len(numbers)] = torch.as_tensor(positions.copy())
        valid[i, :len(numbers)] = True
    if not heavy:
        return {"atomic_numbers": z, "positions": xyz, "valid": valid}
    table = torch.full((119,), 1, dtype=torch.long)
    from rdkit import Chem
    for number in range(1, 119):
        symbol = Chem.GetPeriodicTable().GetElementSymbol(number)
        if symbol in SYMBOLS:
            table[number] = SYMBOLS.index(symbol)
    tokens = table[z].masked_fill(~valid, 2)
    if (tokens[valid] == 1).any():
        raise ValueError("Unsupported observed Uni-Mol element")
    return {"tokens": tokens, "positions": xyz, "valid": valid}


class OpticalCollator:
    def __init__(self, route, group, vocabulary=None):
        self.route, self.group, self.vocabulary = route, group, vocabulary

    def __call__(self, rows):
        output = {"ids": [row["id"] for row in rows],
                  "smiles": [row["smiles"] for row in rows]}
        if self.route.startswith("forward_"):
            key = "raman_forward" if self.route == "forward_raman" else "uv_forward"
            output["inputs"] = _geometry_batch(rows, heavy=self.group == "jepa")
            output["targets"] = torch.from_numpy(np.stack([row[key] for row in rows]).copy())
        else:
            if self.route == "reverse_raman":
                output["inputs"] = torch.from_numpy(np.stack([row["raman_reverse"] for row in rows]).copy())
            elif self.route == "reverse_uv":
                output["inputs"] = {"uv": torch.from_numpy(np.stack([row["uv_features"] for row in rows]).copy())}
            else:
                output["inputs"] = {name: torch.from_numpy(np.stack([row[name+"_features"] for row in rows]).copy())
                                    for name in ("ir", "uv")}
            if isinstance(output["inputs"], dict):
                for name, values in output["inputs"].items():
                    values[:, :values.shape[1]//2] /= {"uv": 15., "ir": 4000.}[name]
            if self.vocabulary is None:
                raise ValueError("SMILES targets require the train-only vocabulary")
            ids = pad_sequences([self.vocabulary.encode(row["smiles"]) for row in rows])
            output["decoder_input_ids"], output["targets"] = ids[:, :-1], ids[:, 1:]
        return output


class DetaNetCommonReadout(nn.Module):
    """Published DetaNet interaction core with a declared direct-spectrum head.

    This controls geometry/backbone on common labels. It is NOT the paper's
    Hessian/dipole/polarizability derivative-chain Raman model, and must never
    be labelled a full DetaNet reproduction or compared to its paper score.
    """
    def __init__(self, bins, seed=42):
        super().__init__()
        from .detanet_encoder import DetaNetEncoder
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.geometry = DetaNetEncoder({}, 512, dict(width=128, layers=3, heads=8,
                max_degree=3, radial=32, cutoff=5., max_atomic_number=9, dropout=0.))
            self.head = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, bins), nn.Softplus())
        self.config = {"kind": "detanet_direct_common_v1", "bins": bins}
        self.transfer_provenance = {"initialization": "random", "input": "observed_QM9S_geometry_with_H",
            "architecture": "DetaNet_interaction_core_plus_common_direct_spectrum_MLP",
            "scope": "adapted_backbone_control; not original derivative-chain Raman baseline",
            "source_commit": "4f92e643ab64651b91c4a1392cf389ddfd0d89f0"}

    def forward(self, inputs):
        return self.head(self.geometry(inputs).global_latent)[:, None]


def model_configuration(route, vocabulary=None):
    forward = route.startswith("forward_")
    modality = route.removeprefix("forward_").removeprefix("reverse_")
    bins = {"forward_raman": 3501, "forward_uv": 240, "reverse_raman": 3000,
            "reverse_uv": 10, "reverse_ir_uv": {"ir": 82, "uv": 10}}[route]
    return {"task": "molecule_to_spectrum" if forward else "spectrum_to_smiles",
            "modality": modality, "spectrum_bins": bins,
            "spectrum_input_kind": "peak_features" if route in {"reverse_uv", "reverse_ir_uv"} else "continuous",
            "spectrum_normalization": "none", "max_sequence_length": 100,
            **({"vocab_size": len(vocabulary.tokens)} if vocabulary is not None else {})}


def optical_peak_attention_backend(config, route, group):
    numerical = config.get("model_numerics", {})
    if not isinstance(numerical, dict) or set(numerical) - {"jepa_peak_attention_backend"}:
        raise ValueError("Unknown optical numerical policy settings")
    backend = numerical.get("jepa_peak_attention_backend", "legacy_v1")
    if backend not in {"legacy_v1", "math_sdpa_v1"}:
        raise ValueError("Unknown JEPA peak attention backend")
    return backend if group == "jepa" and route in {"reverse_uv", "reverse_ir_uv"} else "legacy_v1"


def _gradient_branch_norms(model):
    totals = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if name.startswith("spectrum_encoders."):
            branch = ".".join(name.split(".")[:2])
        elif name.startswith("cross.") or name == "cross_cls":
            branch = "cross"
        elif name.startswith("decoder."):
            branch = "decoder"
        else:
            branch = name.split(".")[0]
        squared = parameter.grad.detach().float().square().sum()
        totals[branch] = totals[branch] + squared if branch in totals else squared
    return {name: float(value.sqrt()) for name, value in totals.items()}


def random_cross_control(config, route, group):
    """Keep the complete reverse model, but explicitly omit all JEPA transfer."""
    policy = config.get("reverse_cross_initialization", "pretrained")
    if policy not in {"pretrained", "random"}:
        raise ValueError("Unknown reverse cross initialization")
    if policy == "random":
        if route != "reverse_raman" or group != "jepa":
            raise ValueError("Random cross control is restricted to JEPA reverse Raman")
        if any(key in config for key in ("jepa_checkpoint", "jepa_checkpoint_sha256", "jepa_source")):
            raise ValueError("Random cross control must not declare a pretraining source")
    return policy == "random"


def build_model(config, route, group, vocabulary, *, initialize=True):
    seed = int(config["seed"])
    random_cross = random_cross_control(config, route, group)
    settings = model_configuration(route, vocabulary)
    backend = optical_peak_attention_backend(config, route, group)
    if group == "jepa":
        if backend != "legacy_v1":
            settings["peak_attention_backend"] = backend
        from .optical_models import create_optical_model
        transfer = initialize and not random_cross
        kwargs = dict(config=settings, seed=seed, initialization="jepa" if transfer else "random",
                      source_contract=config.get("jepa_source"))
        if transfer:
            kwargs.update(checkpoint=config["jepa_checkpoint"], expected_sha256=config["jepa_checkpoint_sha256"])
        return create_optical_model(**kwargs)

    raise ValueError(f"Unsupported optical comparison {group}/{route}")


def model_provenance(model):
    method = getattr(model, "provenance", None)
    if callable(method):
        return method()
    value = getattr(model, "transfer_provenance", None)
    return copy.deepcopy(value) if value is not None else {"class": type(model).__name__}


def _rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _save(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _loader(dataset, collator, batch_size, workers, seed, epoch=0, shuffle=False, start=0):
    generator = torch.Generator().manual_seed(int(seed) + 100003*epoch)
    indices = torch.randperm(len(dataset), generator=generator).tolist() if shuffle else list(range(len(dataset)))
    # A separate generator prevents DataLoader base-seed consumption from
    # changing model dropout/RNG after a mid-epoch checkpoint is restored.
    return DataLoader(torch.utils.data.Subset(dataset, indices[start:]), batch_size=batch_size,
                      shuffle=False, num_workers=workers, collate_fn=collator, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed+epoch+700001))


@torch.no_grad()
def validate(model, loader, device, forward, precision):
    model.eval()
    totals = dict(loss=0., records=0, tokens=0, correct_tokens=0, correct_sequences=0)
    predicted, truth = [], []
    for batch in loader:
        inputs, target = move(batch["inputs"], device), batch["targets"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16" and device.type == "cuda"):
            if forward:
                output = model(inputs).flatten(1).float()
                per = (output-target.float()).square().mean(1)
                loss = per.mean()
            else:
                ids = batch["decoder_input_ids"].to(device)
                output = model(inputs, ids).float()
                per = F.cross_entropy(output.transpose(1, 2), target, ignore_index=0, reduction="none")
                mask = target.ne(0)
                loss = per.sum()/mask.sum().clamp_min(1)
                totals["tokens"] += int(mask.sum())
                totals["correct_tokens"] += int((output.argmax(-1).eq(target) & mask).sum())
                totals["correct_sequences"] += int((output.argmax(-1).eq(target) | ~mask).all(1).sum())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite optical validation loss")
        if forward:
            totals["loss"] += float(loss)*len(target)
            predicted.append(output.cpu().numpy())
            truth.append(target.float().cpu().numpy())
        else:
            totals["loss"] += float(per.sum())
        totals["records"] += len(target)
    result = {"loss": totals["loss"] / (totals["records"] if forward else totals["tokens"]),
              "records": totals["records"]}
    if forward:
        result.update(spectrum_metrics(np.concatenate(predicted), np.concatenate(truth)))
    else:
        result.update(token_accuracy=totals["correct_tokens"]/max(1, totals["tokens"]),
                      teacher_forcing_sequence_accuracy=totals["correct_sequences"]/totals["records"])
    return result


def train(config, route, group, output, *, resume=None, stop_after=0, train_limit=0, val_limit=0, device="cuda", control_root=None):
    if route not in ROUTES:
        raise ValueError("Unknown optical task")
    random_cross = random_cross_control(config, route, group)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    forward, seed = route.startswith("forward_"), int(config["seed"])
    torch.set_num_threads(int(config.get("cpu_threads", 2)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA training device is unavailable")
    root = Path(config["data_index"])
    provenance = json.loads((root/"provenance.json").read_text())
    if not (root/"COMPLETE.json").is_file():
        raise ValueError("Optical data preparation is incomplete")
    if provenance.get("bounded") and not train_limit:
        raise ValueError("A bounded preparation cannot be used as a full training dataset")
    from .optical_data import OpticalBenchmarkDataset
    OpticalBenchmarkDataset(root, verify=True)
    # Full training is rejected unless the selected JEPA source is certified
    # against this exact evaluation membership. A bounded check never certifies
    # model performance and always records its limits.
    audit = provenance.get("pretraining_overlap_audit")
    if not train_limit and group == "jepa" and (not audit or audit.get("eval_overlap_count") != 0):
        raise ValueError("JEPA source vs optical validation/test exposure is not certified zero")
    if group == "jepa" and (not audit or audit.get("index_sha256") != config["pretraining_index_sha256"]):
        raise ValueError("Optical exposure audit belongs to a different pretraining index")
    train_data = TaskDataset(root, "train", route, limit=train_limit)
    validation_data = TaskDataset(root, "val", route, limit=val_limit)
    vocabulary = None
    if not forward:
        # Fit all original training labels, even for bounded execution. This
        # keeps tokenizer/model shapes identical during fresh/resume checks.
        all_training = TaskDataset(root, "train", route)
        vocabulary = SmilesVocabulary.from_training(all_training.base.frame["smiles"].tolist(), 100)
        vocabulary.save(output/"vocabulary.json")
    collator = OpticalCollator(route, group, vocabulary)
    model = build_model(config, route, group, vocabulary, initialize=resume is None).to(device)
    recipe = copy.deepcopy(config["forward_training" if forward else "reverse_training"])
    peak_backend = optical_peak_attention_backend(config, route, group)
    safe_peaks = peak_backend == "math_sdpa_v1"
    diagnostic_interval = int(recipe.get("gradient_diagnostic_interval_updates", 0)) if safe_peaks else 0
    maximum_gradient_norm = recipe.get("max_gradient_norm") if safe_peaks else None
    if diagnostic_interval < 0 or (maximum_gradient_norm is not None and (
            not np.isfinite(maximum_gradient_norm) or float(maximum_gradient_norm) <= 0)):
        raise ValueError("Invalid optical gradient diagnostic/guard settings")
    batch_size, workers = int(recipe["batch_size"]), int(config.get("workers", 2))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=float(recipe["lr"]), betas=tuple(recipe["betas"]),
                                 weight_decay=float(recipe["weight_decay"]), amsgrad=bool(recipe.get("amsgrad", False)))
    state = dict(epoch=0, offset=0, updates=0, best_loss=float("inf"), best_epoch=None, stale=0)
    source_files = {name: sha256(Path(__file__).parent/name) for name in
                    ("optical_training.py", "optical_models.py", "optical_generation.py", "optical_data.py",
                     "unimol_encoder.py", "detanet_encoder.py", "model.py")}
    binding = {"config": config, "route": route, "group": group,
               "data_provenance_sha256": sha256(root/"provenance.json"),
               "source_code_sha256": source_files,
               "train_limit": train_limit, "val_limit": val_limit,
               "vocabulary": vocabulary.to_dict() if vocabulary else None}
    inherited_best, best_sha256 = None, None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
        if saved.get("format") != FORMAT or saved["binding"] != binding:
            raise ValueError("Optical resume protocol or bounded limits differ")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["training_state"]
        _restore_rng(saved["rng"])
        inherited_best = saved["best_path"]
        best_sha256 = saved.get("best_sha256")
        transfer = saved["transfer_provenance"]
        if random_cross and transfer.get("initialization", {}).get("kind") != "random_same_architecture":
            raise ValueError("Random cross resume contains pretrained initialization provenance")
        if hasattr(model, "restore_checkpoint_metadata"):
            model.restore_checkpoint_metadata(transfer)
        del saved
        if inherited_best:
            source_best = Path(inherited_best)
            if best_sha256 is None:
                if Path(resume).resolve() != source_best.resolve() or state["stale"] != 0 or state["best_epoch"] != state["epoch"]:
                    raise ValueError("Inherited optical best lacks a verifiable SHA256")
                best_sha256 = sha256(source_best)
            if sha256(source_best) != best_sha256:
                raise ValueError("Inherited optical validation-best SHA256 mismatch")
            selected = torch.load(source_best, map_location="cpu", weights_only=False, mmap=True)
            if (selected.get("binding") != binding
                    or selected["training_state"]["best_epoch"] != state["best_epoch"]):
                raise ValueError("Inherited optical best selection provenance differs")
            del selected
            destination_best = output/"checkpoint_best.pt"
            try:
                os.link(source_best, destination_best)
            except OSError:
                shutil.copyfile(source_best, destination_best)
            inherited_best = destination_best
    else:
        transfer = model_provenance(model)
    run_config = dict(format=FORMAT, **binding, model=getattr(model, "config", {"class": type(model).__name__}),
                      transfer_provenance=transfer,
                      bounded=bool(train_limit or val_limit or stop_after),
                      source_resume=str(resume) if resume else None,
                      control_root=str(control_root) if control_root else None,
                      selection_rule="minimum_full_validation_mean_MSE" if forward else "minimum_full_validation_nonPAD_CE",
                      evaluation_input="structure_only" if forward else "spectra_only; no_formula_or_true_atom_counts",
                      started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    atomic_json(output/"run_config.json", run_config)
    validation_loader = _loader(validation_data, collator, int(recipe.get("evaluation_batch_size", batch_size)),
                                workers, seed)
    start_updates, reason = state["updates"], "budget_complete"
    best_path = inherited_best

    def stop_requested():
        return (output/"STOP").exists() or bool(control_root and (Path(control_root)/"STOP").exists())

    def save_checkpoint(name):
        path = output/name
        _save(path, {"format": FORMAT, "binding": binding, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "training_state": copy.deepcopy(state),
                     "rng": _rng(), "transfer_provenance": transfer,
                     "best_path": str(best_path) if best_path else None,
                     "best_sha256": best_sha256})
        return path

    if resume and state["stale"] >= int(recipe["patience"]):
        raise ValueError("Cannot silently resume a completed early-stopping experiment")
    while state["epoch"] < int(recipe["max_epochs"]):
        if stop_requested():
            reason = "manual_stop"; break
        epoch, offset = state["epoch"], state["offset"]
        loader = _loader(train_data, collator, batch_size, workers, seed, epoch, True, offset)
        model.train()
        running, count = 0., 0
        progress = tqdm(loader, desc=f"{group}/{route} epoch {epoch+1}", initial=offset//batch_size,
                        total=(len(train_data)+batch_size-1)//batch_size)
        interrupted = False
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            inputs, target = move(batch["inputs"], device), batch["targets"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=recipe["precision"] == "bf16" and device.type == "cuda"):
                if forward:
                    output_values = model(inputs).flatten(1).float()
                    loss = F.mse_loss(output_values, target.float())
                else:
                    output_values = model(inputs, batch["decoder_input_ids"].to(device)).float()
                    loss = F.cross_entropy(output_values.transpose(1, 2), target, ignore_index=0)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite optical train loss; no optimizer update was applied")
            loss.backward()
            preclip_norm = (torch.nn.utils.get_total_norm(
                [parameter.grad for parameter in model.parameters() if parameter.grad is not None],
                error_if_nonfinite=True) if maximum_gradient_norm is not None else None)
            excessive = preclip_norm is not None and float(preclip_norm) > float(maximum_gradient_norm)
            capture_gradients = excessive or (diagnostic_interval > 0 and (
                state["updates"] == 0 or (state["updates"] + 1) % diagnostic_interval == 0))
            diagnostics = _gradient_branch_norms(model) if capture_gradients else None
            if excessive:
                atomic_json(output/"gradient_anomaly.json", {
                    "reason": "excessive_preclip_gradient", "route": route, "group": group,
                    "epoch": epoch + 1, "batch_offset_before": state["offset"],
                    "successful_updates": state["updates"], "optimizer_updated": False,
                    "peak_attention_backend": peak_backend, "loss": float(loss.detach()),
                    "gradient_norm": float(preclip_norm), "max_gradient_norm": float(maximum_gradient_norm),
                    "gradient_clipping_applied": False, "gradient_norms": diagnostics})
                raise FloatingPointError("Excessive optical gradient; no optimizer update was applied")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]), error_if_nonfinite=True)
            clip_coefficient = min(1., float(recipe["grad_clip"])/(float(norm) + 1e-6))
            optimizer.step()
            state["updates"] += 1
            state["offset"] += len(target)
            running += float(loss.detach())*len(target); count += len(target)
            entry = {"epoch": epoch+1, "step": (state["offset"]+batch_size-1)//batch_size,
                     "global_step": state["updates"], "successful_updates": state["updates"],
                     "loss": float(loss.detach()), "gradient_norm": float(norm),
                     "task_loss": "mse" if forward else "nonPAD_cross_entropy",
                     "utc": dt.datetime.now(dt.timezone.utc).isoformat()}
            if safe_peaks:
                entry["gradient_clip_coefficient"] = clip_coefficient
                if diagnostics is not None:
                    entry["gradient_norms"] = diagnostics
            append_json(output/"metrics.jsonl", entry)
            progress.set_postfix(loss=f"{entry['loss']:.6g}", update=state["updates"])
            if state["updates"] % int(recipe.get("last_save_interval", 1000)) == 0:
                save_checkpoint("checkpoint_last.pt")
            if stop_requested() or (stop_after and state["updates"]-start_updates >= stop_after):
                reason = "manual_stop" if stop_requested() else "bounded_stop_after"
                interrupted = True
                break
        if interrupted:
            break
        result = validate(model, validation_loader, device, forward, recipe["precision"])
        improved = result["loss"] < state["best_loss"] - float(recipe.get("min_delta", 0.))
        state["epoch"] += 1
        state["offset"] = 0
        if improved:
            state.update(best_loss=result["loss"], best_epoch=epoch+1, stale=0)
            best_path = output/"checkpoint_best.pt"
            best_sha256 = None
            save_checkpoint("checkpoint_best.pt")
            best_sha256 = sha256(best_path)
        else:
            state["stale"] += 1
        save_checkpoint("checkpoint_last.pt")
        epoch_result = {"epoch": epoch+1, "global_step": state["updates"],
                        "train_loss_observed_segment": running/max(1, count), "validation": result,
                        "best": improved, "best_epoch": state["best_epoch"], "stale": state["stale"]}
        append_json(output/"epoch_metrics.jsonl", epoch_result)
        print(json.dumps({"checkpoint": "best/last" if improved else "last", **epoch_result}), flush=True)
        if state["stale"] >= int(recipe["patience"]):
            reason = "early_stopping"; break
    if stop_requested():
        reason = "manual_stop"
    save_checkpoint("checkpoint_last.pt")
    summary = {"format": FORMAT, "reason": reason, **state, "bounded": bool(train_limit or val_limit or stop_after),
               "checkpoint_last": str(output/"checkpoint_last.pt"),
               "checkpoint_best": str(best_path) if best_path else None,
               "best_loss": state["best_loss"] if np.isfinite(state["best_loss"]) else None,
               "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(output/"summary.json", summary)
    if reason in {"budget_complete", "early_stopping"} and not summary["bounded"]:
        if not best_path:
            raise RuntimeError("No validation-selected checkpoint exists")
        best = torch.load(best_path, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(best["model"], strict=True)
        del best
        test_data = TaskDataset(root, "test", route)
        test_loader = _loader(test_data, collator, int(recipe.get("evaluation_batch_size", batch_size)), workers, seed)
        if forward:
            metrics = validate(model, test_loader, device, True, "float32")
        else:
            model.eval(); references, beams, identifiers = [], [], []
            for batch in tqdm(test_loader, desc=f"{group}/{route} final best test"):
                beams.extend(beam_smiles(model, move(batch["inputs"], device), vocabulary, beam_width=10))
                references.extend(batch["smiles"]); identifiers.extend(batch["ids"])
            metrics, rows = structure_metrics(references, beams, vocabulary)
            metrics["records"] = len(references)
            for identifier, row in zip(identifiers, rows):
                append_json(output/"test_rows.jsonl", {"id": identifier, **row})
        report = {"format": "optical_common_test_v1", "split": "test", "route": route, "group": group,
                  "checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path),
                  "selected_epoch": state["best_epoch"], "selection": run_config["selection_rule"],
                  "data_provenance_sha256": binding["data_provenance_sha256"],
                  "metrics": metrics, "transfer_provenance": transfer,
                  "protocol": "common_retrained; not paper_original_split_or_score"}
        atomic_json(output/"test_report.json", report)
        summary["test_report"] = str(output/"test_report.json")
        atomic_json(output/"summary.json", summary)
    return summary
