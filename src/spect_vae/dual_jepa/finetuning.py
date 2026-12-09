"""Exact logical-batch contrastive fine-tuning with bounded encoder memory.

Raw logical batches stay on CPU. Clean encoder globals are cached only for the
current optimizer attempt, then immediately recomputed with gradients. The
retrieval head sees all negatives and same-identity positives in one graph;
ordinary microbatch loss accumulation would not have that objective.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from .data import JointCollator, to_device
from .extensions import STRUCTURES
from .masking import sample_modalities
from .objective import global_count, local_only, retrieval_loss


@contextmanager
def deterministic_clean_encoders(model):
    """Disable encoder dropout without disabling gradients or head dropout.

    Preserve individual module modes, including a deliberately frozen/eval child.
    The current JEPA encoders use sample-local normalization. BatchNorm would
    change the intended training semantics and is rejected explicitly.
    """
    modules = list(model.online.modules())
    if any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in modules):
        raise ValueError("GradCache requires sample-local encoder normalization, not BatchNorm")
    modes = [module.training for module in modules]
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        # Eval/no-grad can otherwise select a different fused attention path from
        # eval/with-grad replay (and from CPU BF16 autocast). Use one path in both.
        torch.backends.mha.set_fastpath_enabled(False)
        model.online.eval()
        yield
    finally:
        for module, mode in zip(modules, modes):
            module.training = mode
        torch.backends.mha.set_fastpath_enabled(fastpath)


@contextmanager
def replayable_clean_encoders(model):
    """Keep training dropout, using the same attention path during replay.

    A clean input is unmasked; it need not disable training dropout. Sample-local
    normalization permits exact microbatch decomposition. Updating BatchNorm
    statistics in both passes would not, so reject that unsupported architecture.
    """
    if any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.online.modules()):
        raise ValueError("GradCache requires sample-local encoder normalization, not BatchNorm")
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def _capture_encoder_rng(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_encoder_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _slice_aligned(value, start, stop, size):
    if isinstance(value, torch.Tensor):
        return value[start:stop] if value.ndim and len(value) == size else value
    if isinstance(value, dict):
        return {key: _slice_aligned(item, start, stop, size) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and len(value) == size:
        return value[start:stop]
    return value


def slice_joint_batch(batch, start, stop, names):
    """Slice rows and packed modality inputs without confusing missing rows.

    JointCollator stores modality inputs only for rows where that modality exists;
    their leading dimension can be smaller than the logical batch. Other tensors
    with a leading batch dimension and row lists are sliced normally. Scalar and
    non-batch fields are retained; a top-level ``metadata`` mapping is opaque.
    """
    available = batch["available"]
    size = len(available)
    if available.ndim != 2 or available.shape[1] != len(names):
        raise ValueError("Batch availability differs from the model's modality ordering")
    if not 0 <= start < stop <= size:
        raise ValueError("Invalid logical-batch slice")
    sliced = {key: (value if key == "metadata" else _slice_aligned(value, start, stop, size))
              for key, value in batch.items() if key != "inputs"}
    inputs = {}
    for j, name in enumerate(names):
        observed = available[:, j]
        count = int(observed.sum())
        first, last = int(observed[:start].sum()), int(observed[:stop].sum())
        if last == first:
            continue
        if name not in batch["inputs"]:
            raise ValueError(f"Observed modality has no raw inputs: {name}")
        inputs[name] = _slice_aligned(batch["inputs"][name], first, last, count)
    sliced["inputs"] = inputs
    return sliced


def _assert_pure_retrieval(model, objective):
    if objective.model is not model:
        raise ValueError("GradCache objective must refer to this model")
    cfg = objective.config
    if (any(cfg.get(key, default) for key, default in
            [("a_weight", 1.), ("b_weight", 1.), ("reg_weight", .01), ("generation_weight", 0.)])
            or not math.isfinite(float(cfg.get("retrieval_weight", 0.)))
            or cfg.get("retrieval_weight", 0.) <= 0):
        raise ValueError("GradCache supports only pure retrieval fine-tuning")
    return cfg


def _autocast(device, dtype):
    if dtype not in {None, torch.float16, torch.bfloat16}:
        raise ValueError("AMP dtype must be float16, bfloat16 or None")
    return torch.autocast(device.type, dtype=dtype, enabled=dtype is not None)


def _retrieval_metadata(batch, device):
    # Neither raw structure nor raw spectra need to reside on GPU for head loss.
    return to_device({key: batch[key] for key in ("available", "group_ids")}, device)


def pure_retrieval_from_globals(model, full, batch, cfg):
    """The current pure Objective loss, including its stochastic context clock.

    The sampled A/B contexts are not inputs to retrieval. Keeping that sampling
    here preserves the direct Objective's RNG consumption before head dropout.
    """
    _, _, categories = sample_modalities(
        batch["available"], model.names.index("molecule"), cfg.get("context_weights", [1, 1, 1, 1]),
        structure_indices=[j for j, name in enumerate(model.names) if name in STRUCTURES])
    raw, pairs = retrieval_loss(model, full, batch, cfg.get("temperature", .07))
    loss = raw * cfg["retrieval_weight"]
    zero = full.sum().detach() * 0
    metrics = dict(loss=loss.detach(), loss_retrieval=raw.detach(), retrieval_pairs=pairs,
                   loss_a=zero, loss_b=zero, loss_reg=zero, loss_generation=zero)
    for k, label in enumerate(["molecule", "single_spectrum", "multi_spectrum", "random"]):
        metrics[f"contexts/{label}"] = global_count((categories == k).sum(), full.device)
    return loss, metrics


def backward_retrieval_gradcache(model, objective, batch, device, *, microbatch_size,
                                scaler=None, amp_dtype=None):
    """Accumulate gradients of one complete retrieval batch; never take a step.

    Caller zeroes gradients first, then unscales/clips/steps/updates EMA exactly
    once. When a scaler is supplied, cached latent gradients are already scaled;
    encoder replay must not scale them a second time. Returned loss is detached,
    so the caller must not call backward again. No cache survives this function.
    """
    cfg = _assert_pure_retrieval(model, objective)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError("Single-device logical GradCache does not support DDP")
    if type(microbatch_size) is not int or microbatch_size <= 0:
        raise ValueError("microbatch_size must be a positive integer")
    device = torch.device(device)
    size = len(batch["available"])
    if not size:
        raise ValueError("Empty retrieval batch")
    if batch["available"].device.type != "cpu":
        raise ValueError("Keep the raw logical batch on CPU; move only microbatches")
    def assert_cpu(value):
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            raise ValueError("Raw logical modality inputs must remain on CPU")
        if isinstance(value, dict):
            for item in value.values():
                assert_cpu(item)
    assert_cpu(batch["inputs"])
    spans = [(start, min(size, start + microbatch_size)) for start in range(0, size, microbatch_size)]
    metadata = _retrieval_metadata(batch, device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with replayable_clean_encoders(model):
        cached = []
        encoder_rng = []
        for start, stop in spans:
            micro = to_device(slice_joint_batch(batch, start, stop, model.names), device)
            encoder_rng.append(_capture_encoder_rng(device))
            with torch.no_grad(), _autocast(device, amp_dtype):
                cached.append(model.encode_clean(micro).detach())
            del micro
        full = torch.cat(cached).detach().requires_grad_(True)
        del cached
        with _autocast(device, amp_dtype):
            loss, metrics = pure_retrieval_from_globals(model, full, metadata, cfg)
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        gradient = full.grad.detach()
        # The replay uses exactly the first pass's encoder dropout masks. Leaving
        # this fork restores the RNG after the single full-batch head forward.
        with torch.random.fork_rng(devices=devices):
            for (start, stop), rng in zip(spans, encoder_rng):
                micro = to_device(slice_joint_batch(batch, start, stop, model.names), device)
                _restore_encoder_rng(rng, device)
                with _autocast(device, amp_dtype):
                    recomputed = model.encode_clean(micro)
                torch.autograd.backward(recomputed, gradient[start:stop].to(recomputed.dtype))
                del micro, recomputed
    metrics.update(gradcache_microbatches=len(spans), gradcache_records=size,
                   gradcache_microbatch_size=microbatch_size)
    return loss.detach(), metrics


@torch.no_grad()
def evaluate_retrieval_loss(model, dataset, batch_size, device, *, microbatch_size,
                            temperature=.07, num_workers=0, amp_dtype=None):
    """Complete validation InfoNCE, weighted by eligible pairs including the tail.

    Each declared logical validation batch has its complete negative set. This
    is the loss selection metric; it is distinct from full-library Top-k metrics.
    Raw validation inputs remain on CPU and only clean globals are concatenated.
    """
    if type(batch_size) is not int or batch_size <= 0 or type(microbatch_size) is not int or microbatch_size <= 0:
        raise ValueError("Validation logical/micro batch sizes must be positive integers")
    device = torch.device(device)
    modules = list(model.modules())
    modes = [module.training for module in modules]
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    total, pairs, records, batches = 0., 0, 0, 0
    try:
        model.eval()
        # DataLoader has its own generator. Protect the training RNG even if a
        # future eval component starts consuming torch random numbers.
        with torch.random.fork_rng(devices=devices), local_only(), deterministic_clean_encoders(model):
            loader = DataLoader(dataset, batch_size=batch_size, drop_last=False, shuffle=False,
                                collate_fn=JointCollator(model.names), num_workers=num_workers,
                                generator=torch.Generator().manual_seed(1729))
            for batch in loader:
                size = len(batch["available"])
                chunks = []
                for start in range(0, size, microbatch_size):
                    micro = to_device(slice_joint_batch(batch, start, min(size, start + microbatch_size), model.names), device)
                    with _autocast(device, amp_dtype):
                        chunks.append(model.encode_clean(micro))
                    del micro
                with _autocast(device, amp_dtype):
                    raw, eligible = retrieval_loss(model, torch.cat(chunks), _retrieval_metadata(batch, device), temperature)
                if not torch.isfinite(raw):
                    raise ValueError("Nonfinite complete validation retrieval loss")
                total += float(raw) * eligible
                pairs += eligible
                records += size
                batches += 1
    finally:
        for module, mode in zip(modules, modes):
            module.training = mode
    if not pairs:
        raise ValueError("No paired validation records for contrastive selection")
    return dict(loss_retrieval=total / pairs, pairs=pairs, records=records, logical_batches=batches,
                logical_batch_size=batch_size, microbatch_size=microbatch_size,
                aggregation="mean logical-batch symmetric InfoNCE weighted by eligible pairs; tail retained",
                negative_policy="all eligible records in each complete logical batch",
                positive_policy="all matching InChIKey14 group IDs")
