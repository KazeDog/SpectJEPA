"""Exact complete-negative-set gradient caching for paired SECS retrieval.

The logical batch is split only for encoder activations.  Its contrastive loss
still sees every pair on every rank.  Replay preserves dropout, BatchNorm and
MolFormer's redrawn feature-map buffers, including non-persistent buffers.
"""
from contextlib import nullcontext
import copy

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel

from .ir_retrieval import symmetric_loss


def capture_rng_state(devices=None):
    """Capture CPU and selected CUDA generators without initializing other GPUs.

    The default is the current CUDA device, if CUDA was already initialized.
    Explicit device indices allow a caller to checkpoint a multi-device model.
    """
    if devices is None:
        devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
    return {
        "cpu": torch.get_rng_state().clone(),
        "cuda": {int(device): torch.cuda.get_rng_state(int(device)).clone()
                 for device in devices},
    }


def restore_rng_state(state):
    """Restore a state from :func:`capture_rng_state`, also after CPU loading."""
    torch.set_rng_state(state["cpu"].cpu())
    for device, value in state["cuda"].items():
        torch.cuda.set_rng_state(value.cpu(), device=int(device))


def snapshot_buffers(model):
    """Clone every registered slot, not just persistent ``state_dict`` buffers.

    MolFormer also caches the rotary sequence length as a Python attribute.
    Module names, rather than references, make this snapshot serializable.
    """
    states = {}
    for name, module in model.named_modules():
        attributes = {}
        if hasattr(module, "max_seq_len_cached"):
            value = module.max_seq_len_cached
            attributes["max_seq_len_cached"] = (value.detach().clone()
                if isinstance(value, torch.Tensor) else copy.deepcopy(value))
        if module._buffers or attributes:
            states[name] = {
                "buffers": {key: None if value is None else value.detach().clone()
                            for key, value in module._buffers.items()},
                "non_persistent": sorted(module._non_persistent_buffers_set),
                "attributes": attributes,
            }
    return states


def restore_buffers(model, state, device=None):
    """Replace buffer objects so replay never edits a tensor saved by autograd.

    ``copy_`` is unsafe here: a feature-map buffer can participate in a previous
    forward's graph while the next forward redraws or replaces its slot.
    """
    modules = dict(model.named_modules())
    fallback_device = (torch.device(device) if device is not None
                       else next(model.parameters(), torch.empty(0)).device)
    unknown = set(state) - set(modules)
    if unknown:
        raise ValueError(f"Buffer snapshot has unknown modules: {sorted(unknown)}")
    for name, module in modules.items():
        saved = state.get(name)
        if saved is None:
            # Remove slots dynamically registered after the snapshot as well.
            module._buffers = {}
            module._non_persistent_buffers_set = set()
            continue
        previous = module._buffers
        def restore_tensor(key, value):
            if value is None:
                return None
            existing = previous.get(key)
            target = (torch.device(device) if device is not None else
                      existing.device if isinstance(existing, torch.Tensor) else fallback_device)
            return value.detach().to(device=target).clone()
        module._buffers = {key: restore_tensor(key, value)
                           for key, value in saved["buffers"].items()}
        module._non_persistent_buffers_set = set(saved["non_persistent"])
        for key, value in saved["attributes"].items():
            setattr(module, key, value.detach().to(device=fallback_device).clone()
                    if isinstance(value, torch.Tensor) else copy.deepcopy(value))


def _autocast(device, enabled):
    # The downstream recipe uses CUDA BF16; CPU checks use unmodified FP32.
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=bool(enabled and device.type == "cuda"))


def cached_pair_backward(wrapped, molecule_inputs, values, microbatch,
                         temperature, amp=True):
    """Backpropagate a complete global symmetric InfoNCE loss in microbatches.

    ``wrapped(molecule_inputs, values)`` returns normalized molecular and
    spectrum embeddings.  The caller zeroes gradients, clips and steps its
    optimizer.  DDP must use ``broadcast_buffers=False`` because each rank's
    BatchNorm and stochastic feature-map state belongs to its own forwards.
    Equal, non-empty local batches are required; unequal batches are rejected
    collectively before any feature all-gather.  Return the detached global
    loss, identical on every rank.
    """
    distributed = dist.is_available() and dist.is_initialized()
    is_ddp = isinstance(wrapped, DistributedDataParallel)
    group = wrapped.process_group if is_ddp else None
    world = dist.get_world_size(group) if distributed else 1
    if world > 1 and not is_ddp:
        raise ValueError("Distributed retrieval cache requires a DDP-wrapped model")
    if is_ddp and wrapped.broadcast_buffers:
        raise ValueError("Retrieval cache requires DDP broadcast_buffers=False")
    if values.ndim < 1:
        raise ValueError("Spectrum inputs require a batch dimension")
    device = values.device
    count = len(values)
    if world > 1:
        size = torch.tensor([count], device=device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world)]
        dist.all_gather(sizes, size, group=group)
        counts = [int(value.item()) for value in sizes]
        if min(counts) <= 0 or len(set(counts)) != 1:
            raise ValueError(f"Retrieval cache requires equal nonempty local batches: {counts}")
    elif count == 0:
        raise ValueError("Retrieval cache requires a nonempty local batch")
    if not isinstance(microbatch, int) or isinstance(microbatch, bool) or microbatch <= 0:
        raise ValueError("microbatch must be a positive integer")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not molecule_inputs:
        raise ValueError("Molecular input dictionary cannot be empty")
    for name, value in molecule_inputs.items():
        if (not isinstance(value, torch.Tensor) or value.ndim < 1
                or len(value) != count or value.device != device):
            raise ValueError(f"Molecular input {name!r} must match spectrum batch/device")

    model = wrapped.module if is_ddp else wrapped
    spans = [(start, min(start + microbatch, count))
             for start in range(0, count, microbatch)]
    devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    cached = []
    with torch.no_grad():
        for start, end in spans:
            rng = capture_rng_state(devices)
            buffers = snapshot_buffers(model)
            inputs = {key: value[start:end] for key, value in molecule_inputs.items()}
            with _autocast(device, amp):
                molecule, spectra = model(inputs, values[start:end])
            cached.append((molecule.detach(), spectra.detach(), rng, buffers))
    final_buffers = snapshot_buffers(model)
    final_rng = capture_rng_state(devices)
    molecule = torch.cat([row[0] for row in cached]).detach().requires_grad_()
    spectra = torch.cat([row[1] for row in cached]).detach().requires_grad_()
    try:
        if world > 1:
            global_molecule = torch.cat(all_gather(molecule, group=group))
            global_spectra = torch.cat(all_gather(spectra, group=group))
        else:
            global_molecule, global_spectra = molecule, spectra
        loss = symmetric_loss(global_molecule, global_spectra, temperature)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite contrastive loss; no optimizer update applied")
        loss.backward()
        molecule_grad, spectra_grad = molecule.grad.detach(), spectra.grad.detach()
        for index, ((start, end), (_, _, rng, buffers)) in enumerate(zip(spans, cached)):
            synchronize = nullcontext() if not is_ddp or index == len(spans) - 1 else wrapped.no_sync()
            with torch.random.fork_rng(devices=devices), synchronize:
                restore_rng_state(rng)
                restore_buffers(model, buffers)
                inputs = {key: value[start:end] for key, value in molecule_inputs.items()}
                with _autocast(device, amp):
                    replay_molecule, replay_spectra = wrapped(inputs, values[start:end])
                surrogate = ((replay_molecule.float() * molecule_grad[start:end].float()).sum()
                             + (replay_spectra.float() * spectra_grad[start:end].float()).sum())
                # Differentiable all_gather sums the W identical full-loss
                # gradients; DDP averages parameter gradients by W.  These
                # factors cancel, so no extra world-size scale is needed.
                surrogate.backward()
        return loss.detach()
    finally:
        restore_buffers(model, final_buffers)
        restore_rng_state(final_rng)
