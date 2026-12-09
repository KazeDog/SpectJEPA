"""Opt-in downstream FLAG, adapted from MassFormer's flag_bounded.

Source: Roestlab/massformer 8eeb29b6defbc445f0e00816d122291ba471444d,
Copyright 2021 Adamo Young, University of Toronto; BSD-2-Clause license in
docs/provenance/massformer_head/LICENSE. The trainer owns zero_grad/step/EMA.
"""
import math
import torch


def validate_flag(config, *, pure_generation, microbatched, gradient_cache, amp_dtype):
    settings = config["training"].get("flag")
    if not settings:
        return None
    if not isinstance(settings, dict) or settings.get("kind") != "massformer_bounded_v1":
        raise ValueError("FLAG requires explicit kind=massformer_bounded_v1")
    if (config["data"]["purpose"] != "finetune" or not pure_generation
            or microbatched or gradient_cache or amp_dtype is not None):
        raise ValueError("FLAG requires FP32 pure downstream generation, one batch per rank, no GradCache")
    m, step, mag = settings.get("m", 3), settings.get("step_size", .001), settings.get("mag", .001)
    if (type(m) is not int or m < 1 or not math.isfinite(step) or step <= 0
            or not math.isfinite(mag) or mag <= 0):
        raise ValueError("FLAG requires integer m>=1, positive finite step_size and mag")
    model = config["model"]
    if set(model.get("generation", {})) != {"ms"} or "geometry" in model["modalities"]:
        raise ValueError("FLAG currently supports molecule-to-MS generation only")
    spec = model["generation"]["ms"]
    if (spec.get("normalization") != "massformer_log10over3_l1"
            or spec.get("loss") != "massformer_cosine"
            or spec.get("decoder", {}).get("output_normalization") != "l1"):
        raise ValueError("MassFormer FLAG recipe requires log10over3/L1 targets, L1 output and cosine loss")
    return dict(m=m, step_size=step, mag=mag)


def initial_perturbation(shape, device, settings):
    # Official code samples on CPU, then transfers; preserve that RNG convention.
    p = torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(-1., 1.).to(device)
    return p * settings["mag"] / math.sqrt(shape[-1])


def advance_perturbation(perturb, gradient, settings):
    p = perturb.detach() + settings["step_size"] * gradient.detach().sign()
    norm = p.norm(dim=-1, keepdim=True)
    # Equivalent bounded L2 projection, with a defined zero-norm result.
    return (p * (settings["mag"] / norm.clamp_min(torch.finfo(p.dtype).tiny)).clamp_max(1.)).detach()


def backward_flag(wrapped, objective, batch, settings):
    """m equally weighted passes, one logical optimizer update; DDP each backward.

    Only atom embeddings are perturbed. Padding stays zero, graph CLS, conditions,
    spectral inputs and EMA are never perturbed. Empty tail ranks join all DDP
    reductions via Objective's differentiable zero. BatchNorm/dropout run normally
    on every pass, as in the official fixed-split training integration.
    """
    model = objective.model
    device = model.cross_cls.device
    available = batch["available"]
    molecule = available[:, model.names.index("molecule")]
    ms = available[:, model.names.index("ms")]
    if bool((molecule != ms).any()) or (bool(molecule.any()) and not bool(molecule.all())):
        raise ValueError("FLAG requires completely molecule/MS paired local batches or an empty rank")
    width = model.online["molecule"].config.d_model
    valid = (batch["inputs"]["molecule"]["valid"] if bool(molecule.any()) else
             torch.zeros(len(available), 1, dtype=torch.bool, device=device))
    perturb = initial_perturbation((*valid.shape, width), device, settings) * valid[..., None]
    total, aggregate = model.cross_cls.new_zeros(()), {}
    max_norm = 0.
    for index in range(settings["m"]):
        perturb.requires_grad_()
        max_norm = max(max_norm, float(perturb.detach().norm(dim=-1).max()))
        loss, metrics = wrapped(batch, molecule_perturbation=perturb)
        (loss / settings["m"]).backward()
        total = total + loss.detach() / settings["m"]
        for key, value in metrics.items():
            value = float(value.detach()) if isinstance(value, torch.Tensor) else value
            if key.startswith("generation_count/"):
                aggregate[key] = value
            else:
                aggregate[key] = aggregate.get(key, 0.) + value / settings["m"]
        if index + 1 < settings["m"]:
            perturb = advance_perturbation(perturb, perturb.grad, settings) * valid[..., None]
    aggregate.update(flag_passes=settings["m"], flag_max_atom_l2=max_norm,
                     loss_space="massformer_log10over3_l1")
    return total, aggregate
