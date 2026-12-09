"""Train & evaluate SECS 1->4 arbitrary-subset multimodal retrieval and self.cross ablations.

Supports two auditable modes:
- tier1_frozen: Frozen SIX-PM (or 0k official-init) encoders driving one or more
  strictly RNG-isolated readout heads (pretrained_cross, random_cross, mean_pool)
  in parallel without any disk latent cache.
- tier2_e2e: End-to-end unified SIX-PM + CrossReadout fine-tuning with full global-512
  GradCache microbatch replay, 500-step backbone freeze warmup, and 7 decoupled
  parameter/gradient-clipping groups so Uni-Mol GBF never throttles NMR encoders.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from spect_vae.dual_jepa.data import sha256
from spect_vae.dual_jepa.ir_retrieval import checked, symmetric_loss
from spect_vae.dual_jepa.retrieval_cache import restore_buffers, snapshot_buffers
from spect_vae.dual_jepa.secs_cross_retrieval import (
    FrozenMultiHeadSuite,
    MODALITIES,
    MultiSpectrumCollator,
    MultiSpectrumDataset,
    PROTOCOL_FORMAT,
    UnifiedCrossRetrievalModel,
    apply_group_schedule,
    build_e2e_parameter_groups,
    cached_multispectrum_backward,
    clip_decoupled_gradients,
    evaluate_readouts_15combos,
    full_rng_state,
    move_batch_to_device,
    restore_full_rng_state,
    sample_epoch_subset_bits,
    state_digest,
)


VARIANT_OFFSETS = {
    "pretrained_cross": 101,
    "random_cross": 202,
    "mean_pool": 303,
}

HOST_LOADER_KEYS = ("workers", "prefetch_factor")


def raise_nofile_limit(target: int = 65536):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    goal = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < goal:
        resource.setrlimit(resource.RLIMIT_NOFILE, (goal, hard))


def strip_host_loader_keys(obj: dict) -> dict:
    cleaned = copy.deepcopy(obj)
    for k in HOST_LOADER_KEYS:
        cleaned.pop(k, None)
    if isinstance(cleaned.get("training"), dict):
        for k in HOST_LOADER_KEYS:
            cleaned["training"].pop(k, None)
    return cleaned


def loader_worker_kwargs(training_cfg: dict) -> dict:
    n_workers = int(training_cfg["workers"])
    return {
        "num_workers": n_workers,
        "prefetch_factor": (int(training_cfg.get("prefetch_factor", 2)) if n_workers > 0 else None),
    }


def capture_resume_loader_provenance(old_training: dict, new_training: dict, resume_path: str, old_step: int, old_cursor) -> dict:
    prev = {k: old_training.get(k) for k in HOST_LOADER_KEYS}
    curr = {k: new_training.get(k) for k in HOST_LOADER_KEYS}
    return {
        "resume_sha256": sha256(resume_path),
        "resumed_from_step": int(old_step),
        "resumed_from_cursor": list(old_cursor),
        "loader_host_override": ({"previous": prev, "current": curr} if prev != curr else None),
    }


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def atomic_save(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return value


def init_head_rng(seed: int, rank: int, variant: str, devices) -> dict:
    saved = full_rng_state(devices)
    try:
        s = int(seed) * 1000 + int(rank) * 37 + VARIANT_OFFSETS[variant]
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        for dev in devices:
            torch.cuda.manual_seed(s)
        return full_rng_state(devices)
    finally:
        restore_full_rng_state(saved)


def tier1_schedule_lr(base_lr: float, step_idx: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    w = max(1, int(warmup_steps))
    if step_idx < w:
        scale = float(step_idx + 1) / float(w)
    else:
        prog = min(1.0, float(step_idx - w) / float(max(1, total_steps - w)))
        scale = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_lr) * scale


def run_tier1_frozen(args, config, training, data_hash, out: Path, device, rank: int, world: int, bounded: bool):
    variants = list(args.variants or config.get("variants", ["pretrained_cross", "random_cross", "mean_pool"]))
    for v in variants:
        if v not in VARIANT_OFFSETS:
            raise ValueError(f"Unsupported Tier-1 variant: {v}")

    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    collate = MultiSpectrumCollator()
    train_ds = MultiSpectrumDataset(config, "train", limit=args.train_limit)
    valid_ds = MultiSpectrumDataset(config, "val", limit=args.evaluation_limit)

    seed_all(args.seed)
    suite = FrozenMultiHeadSuite(config, train_ds.provenance, variants, initialize=True).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    frozen_online_sha = state_digest(suite.online.state_dict())

    base_lr = float(training["learning_rate"])
    wd = float(training["weight_decay"])
    warmup_updates = int(training.get("warmup_updates", 500))
    grad_clip = float(training["gradient_clip"])
    temperature = float(training["temperature"])
    use_amp = training["precision"] == "bf16"

    optimizers = {
        v: torch.optim.AdamW(suite.heads[v].parameters(), lr=base_lr, weight_decay=wd)
        for v in variants
    }
    head_rng = {v: init_head_rng(args.seed, rank, v, devices) for v in variants}
    start_epoch, start_batch, step = 0, 0, 0
    best = {v: None for v in variants}
    bad_epochs = {v: 0 for v in variants}
    stopped_heads = {v: False for v in variants}
    loss_sums = {v: 0.0 for v in variants}
    loss_counts = {v: 0 for v in variants}
    head_steps = {v: 0 for v in variants}

    resume_prov = {
        "resume_sha256": None,
        "resumed_from_step": None,
        "resumed_from_cursor": None,
        "loader_host_override": None,
    }
    seed_all(args.seed + rank + 1)
    if args.resume:
        old = torch.load(args.resume, map_location="cpu", weights_only=False)
        for key, val in [
            ("mode", "tier1_frozen"),
            ("config", config),
            ("training", training),
            ("data_sha256", data_hash),
            ("variants", variants),
            ("seed", args.seed),
            ("world_size", world),
            ("frozen_online_sha256", frozen_online_sha),
        ]:
            old_val = strip_host_loader_keys(old[key]) if key in ("config", "training") else old[key]
            cur_val = strip_host_loader_keys(val) if key in ("config", "training") else val
            if old_val != cur_val:
                raise ValueError(f"Tier-1 resume mismatch on {key}")
        if old["bounded"] and not bounded:
            raise ValueError("Bounded check checkpoint cannot initialize formal run")
        for v in variants:
            suite.heads[v].load_state_dict(old["heads"][v], strict=True)
            restore_buffers(suite.heads[v], old["head_buffers_by_rank"][rank][v], device=device)
            optimizers[v].load_state_dict(old["optimizers"][v])
            head_rng[v] = old["head_rng_by_rank"][rank][v]
        start_epoch, start_batch = old["cursor"]
        step = int(old["step"])
        best = old["best"]
        bad_epochs = old["bad_epochs"]
        stopped_heads = old["stopped_heads"]
        loss_sums = old["loss_sums"]
        loss_counts = old["loss_counts"]
        head_steps = old["head_steps"]
        resume_prov = capture_resume_loader_provenance(old["training"], training, args.resume, step, old["cursor"])
        restore_full_rng_state(old["caller_rng_by_rank"][rank])
        prior_dir = Path(args.resume).parent
        for v in variants:
            prior_best = prior_dir / f"checkpoint_best_{v}.pt"
            if best[v] is not None and not prior_best.is_file():
                raise ValueError(f"Missing prior checkpoint_best_{v}.pt on resume")
            if rank == 0 and prior_best.is_file():
                shutil.copy2(prior_best, out / f"checkpoint_best_{v}.pt")
        del old

    initial_head_hashes = {v: state_digest(suite.heads[v].state_dict()) for v in variants} if bounded else None
    binding = {
        "protocol": PROTOCOL_FORMAT,
        "mode": "tier1_frozen",
        "variants": variants,
        "config": config,
        "training": training,
        "seed": args.seed,
        "world_size": world,
        "data_sha256": data_hash,
        "bounded": bounded,
        "resume": args.resume,
        **resume_prov,
        "frozen_online_sha256": frozen_online_sha,
        "transfer_provenance": suite.transfer_provenance,
        "initial_head_sha256": initial_head_hashes,
        "train_records": len(train_ds),
        "validation_records": len(valid_ds),
        "test_selection": False,
        "learned_embedding_cache": False,
        "started_unix": time.time(),
        "code_sha256": {
            "scripts/train_secs_cross_retrieval.py": sha256(__file__),
            "src/spect_vae/dual_jepa/secs_cross_retrieval.py": sha256("src/spect_vae/dual_jepa/secs_cross_retrieval.py"),
        },
    }
    if rank == 0:
        atomic_json(out / "run_config.json", binding)

    ddp_heads = {
        v: (
            DistributedDataParallel(suite.heads[v], device_ids=[device.index], broadcast_buffers=False)
            if world > 1
            else suite.heads[v]
        )
        for v in variants
    }

    def save_tier1_checkpoint(cursor, save_last: bool = True, improved_variants: list[str] | None = None):
        local_rank_state = {
            "caller_rng": full_rng_state(devices),
            "head_rng": head_rng,
            "head_buffers": {v: cpu_tree(snapshot_buffers(suite.heads[v])) for v in variants},
        }
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, local_rank_state)
        else:
            gathered = [local_rank_state]
        if rank == 0:
            if save_last:
                payload = {
                    "mode": "tier1_frozen",
                    "config": config,
                    "training": training,
                    "data_sha256": data_hash,
                    "variants": variants,
                    "seed": args.seed,
                    "world_size": world,
                    "bounded": bounded,
                    "frozen_online_sha256": frozen_online_sha,
                    "heads": {v: suite.heads[v].state_dict() for v in variants},
                    "optimizers": {v: optimizers[v].state_dict() for v in variants},
                    "cursor": cursor,
                    "step": step,
                    "head_steps": head_steps,
                    "best": best,
                    "bad_epochs": bad_epochs,
                    "stopped_heads": stopped_heads,
                    "loss_sums": loss_sums,
                    "loss_counts": loss_counts,
                    "caller_rng_by_rank": [g["caller_rng"] for g in gathered],
                    "head_rng_by_rank": [g["head_rng"] for g in gathered],
                    "head_buffers_by_rank": [g["head_buffers"] for g in gathered],
                }
                atomic_save(out / "checkpoint_last.pt", payload)
            for v in improved_variants or []:
                best_payload = {
                    "mode": "tier1_frozen",
                    "variant": v,
                    "config": config,
                    "training": training,
                    "data_sha256": data_hash,
                    "seed": args.seed,
                    "world_size": world,
                    "bounded": bounded,
                    "frozen_online_sha256": frozen_online_sha,
                    "head": suite.heads[v].state_dict(),
                    "head_buffers_by_rank": [g["head_buffers"][v] for g in gathered],
                    "step": head_steps[v],
                    "best": best[v],
                }
                atomic_save(out / f"checkpoint_best_{v}.pt", best_payload)
        if world > 1:
            dist.barrier()

    global_batch = int(training["global_batch"])
    per_rank = int(training["batch_per_rank"])
    n_batches_full = len(train_ds) // global_batch
    if not n_batches_full:
        raise ValueError("Training split smaller than one global_batch")
    total_planned_steps = int(training["max_epochs"]) * n_batches_full
    stop_at = step + args.stop_after if args.stop_after else float("inf")
    completed_epochs = start_epoch

    for epoch in range(start_epoch, int(training["max_epochs"])):
        if all(stopped_heads.values()):
            break
        completed_epochs = epoch + 1
        order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        subset_pairs = sample_epoch_subset_bits(
            train_ds.availability,
            order,
            args.seed,
            epoch,
            global_batch=global_batch,
            batch_per_rank=per_rank,
            single_prob=float(training.get("single_spectrum_prob", 0.5)),
        )
        n_batches = len(subset_pairs) // global_batch
        offset = start_batch if epoch == start_epoch else 0
        batches = [
            subset_pairs[i * global_batch + rank * per_rank : i * global_batch + (rank + 1) * per_rank]
            for i in range(offset, n_batches)
        ]
        loader = DataLoader(
            train_ds,
            batch_sampler=batches,
            collate_fn=collate,
            **loader_worker_kwargs(training),
            pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed + epoch + 1000),
        )
        for v in variants:
            if not stopped_heads[v]:
                ddp_heads[v].train()

        with tqdm(total=n_batches, initial=offset, desc=f"tier1 epoch{epoch + 1}", disable=rank != 0) as bar:
            for batch_no, (mol_in, packed_sp, vis_mask, _) in enumerate(loader, start=offset):
                stop_flag = torch.tensor(int((out / "STOP").exists()), device=device)
                if world > 1:
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                if stop_flag.item():
                    save_tier1_checkpoint((epoch, batch_no), save_last=True)
                    if rank == 0:
                        atomic_json(out / "training_summary.json", {"reason": "manual_stop", "step": step, "epoch": epoch + 1})
                    return

                mol_dev, sp_dev, mask_dev = move_batch_to_device(mol_in, packed_sp, vis_mask, device)
                mol_lat, spec_lat = suite.encode_frozen_batch(
                    mol_dev, sp_dev, mask_dev, int(training["microbatch_size"]), amp=use_amp
                )

                step_losses = {}
                step_norms = {}
                step_lrs = {}
                caller_rng = full_rng_state(devices)
                for v in variants:
                    if stopped_heads[v]:
                        continue
                    restore_full_rng_state(head_rng[v])
                    lr_now = tier1_schedule_lr(base_lr, head_steps[v], total_planned_steps, warmup_updates)
                    for g in optimizers[v].param_groups:
                        g["lr"] = lr_now
                    optimizers[v].zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        c_emb, q_emb = ddp_heads[v](mol_lat, spec_lat, mask_dev)
                    if world > 1:
                        g_c = torch.cat(all_gather(c_emb), dim=0)
                        g_q = torch.cat(all_gather(q_emb), dim=0)
                    else:
                        g_c, g_q = c_emb, q_emb
                    loss_v = symmetric_loss(g_c, g_q, temperature)
                    if not torch.isfinite(loss_v):
                        raise RuntimeError(f"Nonfinite loss on Tier-1 head {v}")
                    loss_v.backward()
                    if head_steps[v] == 0:
                        unused = [n for n, p in suite.heads[v].named_parameters() if p.requires_grad and p.grad is None]
                        if unused:
                            raise RuntimeError(f"Tier-1 head {v} missing gradients: {unused}")
                    norm_v = torch.nn.utils.clip_grad_norm_(suite.heads[v].parameters(), grad_clip, error_if_nonfinite=True)
                    optimizers[v].step()
                    head_steps[v] += 1
                    loss_sums[v] += float(loss_v.detach())
                    loss_counts[v] += 1
                    step_losses[v] = float(loss_v.detach())
                    step_norms[v] = float(norm_v)
                    step_lrs[v] = lr_now
                    head_rng[v] = full_rng_state(devices)
                restore_full_rng_state(caller_rng)

                step += 1
                if rank == 0:
                    row = {
                        "epoch": epoch + 1,
                        "epoch_step": batch_no + 1,
                        "step": step,
                        "losses": step_losses,
                        "gradient_norms": step_norms,
                        "lrs": step_lrs,
                        "global_negatives": global_batch,
                        "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                    }
                    with (out / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    bar.update()
                    bar.set_postfix({v[:6]: f"{val:.4f}" for v, val in step_losses.items()})

                if step >= stop_at:
                    if args.validate_on_bound:
                        active_readouts = {v: suite.heads[v] for v in variants}
                        val_res = evaluate_readouts_15combos(
                            suite.online, active_readouts, valid_ds, collate, training, device, rank, world, args.seed + 10000
                        )
                        if rank == 0:
                            atomic_json(out / "bounded_validation.json", val_res)
                    save_tier1_checkpoint((epoch, batch_no + 1), save_last=True)
                    if rank == 0:
                        atomic_json(
                            out / "training_summary.json",
                            {
                                "reason": "bounded_check",
                                "step": step,
                                "epoch": epoch + 1,
                                "frozen_online_sha256": state_digest(suite.online.state_dict()),
                                "final_head_sha256": {v: state_digest(suite.heads[v].state_dict()) for v in variants},
                                "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                            },
                        )
                    return

                if step % int(training["checkpoint_interval"]) == 0:
                    save_tier1_checkpoint((epoch, batch_no + 1), save_last=True)

        active_for_val = {v: suite.heads[v] for v in variants if not stopped_heads[v]}
        val_reports = evaluate_readouts_15combos(
            suite.online, active_for_val, valid_ds, collate, training, device, rank, world, args.seed + 10000
        )
        improved_list = []
        mean_losses = {}
        for v, v_rep in val_reports.items():
            mean_losses[v] = loss_sums[v] / max(1, loss_counts[v])
            loss_sums[v], loss_counts[v] = 0.0, 0
            is_better = best[v] is None or v_rep["loss"] < best[v]["loss"]
            bad_epochs[v] = 0 if is_better else bad_epochs[v] + 1
            if is_better:
                best[v] = {
                    "epoch": epoch + 1,
                    "step": head_steps[v],
                    "loss": v_rep["loss"],
                    "summary": v_rep["summary"],
                }
                improved_list.append(v)
            if bad_epochs[v] >= int(training["patience"]):
                stopped_heads[v] = True

        if rank == 0:
            with (out / "monitor.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": step,
                            "train_losses": mean_losses,
                            "validation": val_reports,
                            "bad_epochs": bad_epochs,
                            "stopped_heads": stopped_heads,
                        }
                    )
                    + "\n"
                )
        save_tier1_checkpoint((epoch + 1, 0), save_last=True, improved_variants=improved_list)

    # Strict verify frozen backbone never moved, restore each head's validation-best, run ONE full FP32 test pass
    if state_digest(suite.online.state_dict()) != frozen_online_sha:
        raise RuntimeError("Frozen online encoders mutated unexpectedly during Tier-1 training")
    for v in variants:
        best_ckpt = torch.load(out / f"checkpoint_best_{v}.pt", map_location="cpu", weights_only=False)
        suite.heads[v].load_state_dict(best_ckpt["head"], strict=True)
        restore_buffers(suite.heads[v], best_ckpt["head_buffers_by_rank"][rank], device=device)
        del best_ckpt

    test_ds = MultiSpectrumDataset(config, "test", limit=args.evaluation_limit)
    save_dirs = {v: out / v for v in variants}
    test_reports = evaluate_readouts_15combos(
        suite.online,
        {v: suite.heads[v] for v in variants},
        test_ds,
        collate,
        training,
        device,
        rank,
        world,
        args.seed + 20000,
        save_dirs=save_dirs,
    )
    if rank == 0:
        per_variant_summaries = {}
        for v in variants:
            v_dir = out / v
            rep_v = {
                "variant": v,
                "metrics": test_reports[v],
                "best": best[v],
                "selected_on": "validation 15-combo mean symmetric InfoNCE only",
                "checkpoint_sha256": sha256(out / f"checkpoint_best_{v}.pt"),
                "inference_artifacts": {
                    name: sha256(v_dir / name)
                    for name in ("test_molecule.npy", "test_spec_latents.npy", "test_rows.parquet", "test_top25.npz")
                },
                "provenance": binding,
            }
            atomic_json(v_dir / "test_report.json", rep_v)
            per_variant_summaries[v] = test_reports[v]["summary"]
        atomic_json(
            out / "test_report.json",
            {
                "mode": "tier1_frozen",
                "variants": variants,
                "summaries": per_variant_summaries,
                "best": best,
                "selected_on": "validation only",
            },
        )
        atomic_json(
            out / "training_summary.json",
            {
                "reason": "early_stopping" if all(stopped_heads.values()) else "budget_complete",
                "epoch": completed_epochs,
                "step": step,
                "head_steps": head_steps,
                "best": best,
                "ended_unix": time.time(),
                "test_summaries": per_variant_summaries,
            },
        )


def run_tier2_e2e(args, config, training, data_hash, out: Path, device, rank: int, world: int, bounded: bool):
    variant = args.variant or config.get("variant", "pretrained_cross")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    collate = MultiSpectrumCollator()
    train_ds = MultiSpectrumDataset(config, "train", limit=args.train_limit)
    valid_ds = MultiSpectrumDataset(config, "val", limit=args.evaluation_limit)

    seed_all(args.seed)
    model = UnifiedCrossRetrievalModel(
        config, train_ds.provenance, variant=variant, initialize=not bool(args.resume)
    ).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    transfer_prov = model.transfer_provenance
    param_groups = build_e2e_parameter_groups(model, training)
    optimizer = torch.optim.AdamW(param_groups)

    start_epoch, start_batch, step = 0, 0, 0
    best, bad_epochs = None, 0
    loss_sum, loss_count = 0.0, 0

    resume_prov = {
        "resume_sha256": None,
        "resumed_from_step": None,
        "resumed_from_cursor": None,
        "loader_host_override": None,
    }
    seed_all(args.seed + rank + 1)
    if args.resume:
        old = torch.load(args.resume, map_location="cpu", weights_only=False)
        for key, val in [
            ("mode", "tier2_e2e"),
            ("variant", variant),
            ("config", config),
            ("training", training),
            ("data_sha256", data_hash),
            ("seed", args.seed),
            ("world_size", world),
        ]:
            old_val = strip_host_loader_keys(old[key]) if key in ("config", "training") else old[key]
            cur_val = strip_host_loader_keys(val) if key in ("config", "training") else val
            if old_val != cur_val:
                raise ValueError(f"Tier-2 resume mismatch on {key}")
        if old["bounded"] and not bounded:
            raise ValueError("Bounded check checkpoint cannot initialize formal run")
        model.load_state_dict(old["model"], strict=True)
        restore_buffers(model, old["buffers_by_rank"][rank], device=device)
        optimizer.load_state_dict(old["optimizer"])
        start_epoch, start_batch = old["cursor"]
        step = int(old["step"])
        best, bad_epochs = old["best"], int(old["bad_epochs"])
        loss_sum, loss_count = float(old["loss_sum"]), int(old["loss_count"])
        transfer_prov = old["transfer_provenance"]
        resume_prov = capture_resume_loader_provenance(old["training"], training, args.resume, step, old["cursor"])
        restore_full_rng_state(old["rng_by_rank"][rank])
        prior_best = Path(args.resume).parent / "checkpoint_best.pt"
        if best is not None and not prior_best.is_file():
            raise ValueError("Missing checkpoint_best.pt on resume")
        if rank == 0 and prior_best.is_file():
            shutil.copy2(prior_best, out / "checkpoint_best.pt")
        del old

    initial_hashes = (
        {
            "online": state_digest(model.online.state_dict()),
            "readout": state_digest(model.readout.state_dict()),
        }
        if bounded
        else None
    )
    binding = {
        "protocol": PROTOCOL_FORMAT,
        "mode": "tier2_e2e",
        "variant": variant,
        "config": config,
        "training": training,
        "seed": args.seed,
        "world_size": world,
        "data_sha256": data_hash,
        "bounded": bounded,
        "resume": args.resume,
        **resume_prov,
        "transfer_provenance": transfer_prov,
        "initial_parameter_sha256": initial_hashes,
        "train_records": len(train_ds),
        "validation_records": len(valid_ds),
        "test_selection": False,
        "learned_embedding_cache": False,
        "started_unix": time.time(),
        "code_sha256": {
            "scripts/train_secs_cross_retrieval.py": sha256(__file__),
            "src/spect_vae/dual_jepa/secs_cross_retrieval.py": sha256("src/spect_vae/dual_jepa/secs_cross_retrieval.py"),
        },
    }
    if rank == 0:
        atomic_json(out / "run_config.json", binding)

    wrapped = (
        DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
        if world > 1
        else model
    )

    def save_tier2_checkpoint(cursor, names: list[str]):
        local_state = {"rng": full_rng_state(devices), "buffers": cpu_tree(snapshot_buffers(model))}
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, local_state)
        else:
            gathered = [local_state]
        if rank == 0:
            payload = {
                "mode": "tier2_e2e",
                "variant": variant,
                "config": config,
                "training": training,
                "data_sha256": data_hash,
                "seed": args.seed,
                "world_size": world,
                "bounded": bounded,
                "model": model.state_dict(),
                "buffers_by_rank": [g["buffers"] for g in gathered],
                "optimizer": optimizer.state_dict(),
                "cursor": cursor,
                "step": step,
                "best": best,
                "bad_epochs": bad_epochs,
                "loss_sum": loss_sum,
                "loss_count": loss_count,
                "rng_by_rank": [g["rng"] for g in gathered],
                "transfer_provenance": transfer_prov,
            }
            for cname in names:
                atomic_save(out / cname, payload)
        if world > 1:
            dist.barrier()

    global_batch = int(training["global_batch"])
    per_rank = int(training["batch_per_rank"])
    n_batches_full = len(train_ds) // global_batch
    if not n_batches_full:
        raise ValueError("Training split smaller than one global_batch")
    total_planned_steps = int(training["max_epochs"]) * n_batches_full
    warmup_updates = int(training.get("warmup_updates", 500))
    stop_at = step + args.stop_after if args.stop_after else float("inf")
    completed_epochs = start_epoch
    use_amp = training["precision"] == "bf16"
    temperature = float(training["temperature"])

    epoch_limit = int(training["max_epochs"]) if bad_epochs < int(training["patience"]) else start_epoch
    for epoch in range(start_epoch, epoch_limit):
        completed_epochs = epoch + 1
        order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        subset_pairs = sample_epoch_subset_bits(
            train_ds.availability,
            order,
            args.seed,
            epoch,
            global_batch=global_batch,
            batch_per_rank=per_rank,
            single_prob=float(training.get("single_spectrum_prob", 0.5)),
        )
        n_batches = len(subset_pairs) // global_batch
        offset = start_batch if epoch == start_epoch else 0
        batches = [
            subset_pairs[i * global_batch + rank * per_rank : i * global_batch + (rank + 1) * per_rank]
            for i in range(offset, n_batches)
        ]
        loader = DataLoader(
            train_ds,
            batch_sampler=batches,
            collate_fn=collate,
            **loader_worker_kwargs(training),
            pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed + epoch + 1000),
        )
        wrapped.train()

        with tqdm(total=n_batches, initial=offset, desc=f"tier2/{variant} epoch{epoch + 1}", disable=rank != 0) as bar:
            for batch_no, (mol_in, packed_sp, vis_mask, _) in enumerate(loader, start=offset):
                stop_flag = torch.tensor(int((out / "STOP").exists()), device=device)
                if world > 1:
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                if stop_flag.item():
                    save_tier2_checkpoint((epoch, batch_no), ["checkpoint_last.pt"])
                    if rank == 0:
                        atomic_json(out / "training_summary.json", {"reason": "manual_stop", "step": step, "epoch": epoch + 1})
                    return

                apply_group_schedule(optimizer, step, total_planned_steps, warmup_updates)
                optimizer.zero_grad(set_to_none=True)
                mol_dev, sp_dev, mask_dev = move_batch_to_device(mol_in, packed_sp, vis_mask, device)
                loss = cached_multispectrum_backward(
                    wrapped,
                    mol_dev,
                    sp_dev,
                    mask_dev,
                    int(training["microbatch_size"]),
                    temperature,
                    amp=use_amp,
                )
                if step == 0:
                    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                    if unused:
                        raise RuntimeError("Trainable parameters missing gradients: " + ", ".join(unused))
                group_norms = clip_decoupled_gradients(optimizer)
                optimizer.step()
                step += 1
                loss_sum += float(loss)
                loss_count += 1

                if rank == 0:
                    row = {
                        "epoch": epoch + 1,
                        "epoch_step": batch_no + 1,
                        "step": step,
                        "loss": float(loss),
                        "group_gradient_norms": group_norms,
                        "group_lrs": {g["name"]: float(g["lr"]) for g in optimizer.param_groups},
                        "global_negatives": global_batch,
                        "microbatch_size": int(training["microbatch_size"]),
                        "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                    }
                    with (out / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    bar.update()
                    bar.set_postfix(loss=f"{float(loss):.5f}", step=step)

                if step >= stop_at:
                    if args.validate_on_bound:
                        val_res = evaluate_readouts_15combos(
                            model.online,
                            {variant: model.readout},
                            valid_ds,
                            collate,
                            training,
                            device,
                            rank,
                            world,
                            args.seed + 10000,
                        )[variant]
                        if rank == 0:
                            atomic_json(out / "bounded_validation.json", val_res)
                    save_tier2_checkpoint((epoch, batch_no + 1), ["checkpoint_last.pt"])
                    if rank == 0:
                        atomic_json(
                            out / "training_summary.json",
                            {
                                "reason": "bounded_check",
                                "step": step,
                                "epoch": epoch + 1,
                                "final_parameter_sha256": {
                                    "online": state_digest(model.online.state_dict()),
                                    "readout": state_digest(model.readout.state_dict()),
                                },
                                "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                            },
                        )
                    return

                if step % int(training["checkpoint_interval"]) == 0:
                    save_tier2_checkpoint((epoch, batch_no + 1), ["checkpoint_last.pt"])

        val_res = evaluate_readouts_15combos(
            model.online,
            {variant: model.readout},
            valid_ds,
            collate,
            training,
            device,
            rank,
            world,
            args.seed + 10000,
        )[variant]
        improved = best is None or val_res["loss"] < best["loss"]
        bad_epochs = 0 if improved else bad_epochs + 1
        if improved:
            best = {
                "epoch": epoch + 1,
                "step": step,
                "loss": val_res["loss"],
                "summary": val_res["summary"],
            }
        mean_train_loss = loss_sum / max(1, loss_count)
        loss_sum, loss_count = 0.0, 0
        if rank == 0:
            with (out / "monitor.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": step,
                            "train_loss": mean_train_loss,
                            "validation": val_res,
                            "bad_epochs": bad_epochs,
                        }
                    )
                    + "\n"
                )
        save_tier2_checkpoint((epoch + 1, 0), ["checkpoint_last.pt"] + (["checkpoint_best.pt"] if improved else []))
        if bad_epochs >= int(training["patience"]):
            break

    best_state = torch.load(out / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"], strict=True)
    restore_buffers(model, best_state["buffers_by_rank"][rank], device=device)
    del best_state

    test_ds = MultiSpectrumDataset(config, "test", limit=args.evaluation_limit)
    test_res = evaluate_readouts_15combos(
        model.online,
        {variant: model.readout},
        test_ds,
        collate,
        training,
        device,
        rank,
        world,
        args.seed + 20000,
        save_dirs={variant: out},
    )[variant]
    if rank == 0:
        atomic_json(
            out / "test_report.json",
            {
                "mode": "tier2_e2e",
                "variant": variant,
                "metrics": test_res,
                "best": best,
                "selected_on": "validation 15-combo mean symmetric InfoNCE only",
                "checkpoint_sha256": sha256(out / "checkpoint_best.pt"),
                "inference_artifacts": {
                    name: sha256(out / name)
                    for name in ("test_molecule.npy", "test_spec_latents.npy", "test_rows.parquet", "test_top25.npz")
                },
                "provenance": binding,
            },
        )
        atomic_json(
            out / "training_summary.json",
            {
                "reason": "early_stopping" if bad_epochs >= int(training["patience"]) else "budget_complete",
                "epoch": completed_epochs,
                "step": step,
                "best": best,
                "ended_unix": time.time(),
                "test_summary": test_res["summary"],
            },
        )


def main():
    raise_nofile_limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["tier1_frozen", "tier2_e2e"], required=True)
    parser.add_argument("--variants", nargs="+", help="Tier-1 suite variants")
    parser.add_argument("--variant", help="Tier-2 single variant")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--evaluation-limit", type=int, default=0)
    parser.add_argument("--check-epochs", type=int, default=0)
    parser.add_argument("--batch-per-rank", type=int)
    parser.add_argument("--microbatch-size", type=int)
    parser.add_argument("--validate-on-bound", action="store_true")
    parser.add_argument("--skip-artifact-hash-scan", action="store_true", help="Only permitted for bounded smoke checks")
    args = parser.parse_args()

    if any(v < 0 for v in (args.stop_after, args.train_limit, args.evaluation_limit, args.check_epochs)):
        raise ValueError("Negative bounded-check argument")
    config = yaml.safe_load(Path(args.config).read_text())
    if config.get("format") != PROTOCOL_FORMAT:
        raise ValueError(f"Expected config format {PROTOCOL_FORMAT}")
    training = dict(config["training"])

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))

    try:
        bounded = bool(
            args.stop_after
            or args.train_limit
            or args.evaluation_limit
            or args.check_epochs
            or args.batch_per_rank is not None
            or args.microbatch_size is not None
        )
        if args.skip_artifact_hash_scan and not bounded:
            raise ValueError("--skip-artifact-hash-scan is forbidden for formal training")
        if args.batch_per_rank is not None:
            if not bounded:
                raise ValueError("Formal batch changes require a pinned YAML")
            training["batch_per_rank"] = int(args.batch_per_rank)
            training["global_batch"] = world * int(args.batch_per_rank)
        if args.microbatch_size is not None:
            if not bounded:
                raise ValueError("Formal microbatch changes require a pinned YAML")
            training["microbatch_size"] = int(args.microbatch_size)
        if args.check_epochs:
            training["max_epochs"] = int(args.check_epochs)
        if not bounded:
            if world != int(training["world_size"]) or int(training["batch_per_rank"]) * world != int(training["global_batch"]):
                raise ValueError("GPU layout or logical negative batch differs from pinned config")

        out = Path(args.output)
        if rank == 0:
            out.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()

        data_dir = Path(config["data_root"]) / config["input_index"]
        prov_path = data_dir / "provenance.json"
        prov = json.loads(prov_path.read_text())
        data_hash = sha256(prov_path)
        if any(prov["pretraining_eval_overlap"].values()) or (prov.get("bounded_preparation", False) and not bounded):
            raise ValueError("Data protocol or zero-overlap audit failed")
        if rank == 0 and not args.skip_artifact_hash_scan:
            for name, expected in prov["artifacts"].items():
                checked(data_dir / name, expected)
        if world > 1:
            dist.barrier()

        if args.mode == "tier1_frozen":
            run_tier1_frozen(args, config, training, data_hash, out, device, rank, world, bounded)
        else:
            run_tier2_e2e(args, config, training, data_hash, out, device, rank, world, bounded)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
