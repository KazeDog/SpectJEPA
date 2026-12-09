from __future__ import annotations

import torch
import torch.distributed as dist
from contextlib import contextmanager
from torch import nn
from torch.nn import functional as F
from torch.distributed.nn.functional import all_reduce, all_gather

from .masking import sample_local_with_diagnostics, sample_modalities, validate_local_mask_policy
from .mask_diagnostics import summarize_mask_diagnostics
from .extensions import STRUCTURES
from .generation import generation_loss


_LOCAL_ONLY = False


@contextmanager
def local_only():
    global _LOCAL_ONLY
    previous, _LOCAL_ONLY = _LOCAL_ONLY, True
    try:
        yield
    finally:
        _LOCAL_ONLY = previous


def distributed():
    return not _LOCAL_ONLY and dist.is_available() and dist.is_initialized()


def global_count(n, device):
    count = torch.as_tensor(n, device=device, dtype=torch.long).clone()
    if distributed():
        dist.all_reduce(count)
    return int(count)


def global_mean(local_values, zero):
    """Global scalar value with correctly scaled local gradients for averaged DDP."""
    n = global_count(local_values.numel(), zero.device)
    total = local_values.sum() + zero
    if not n:
        return total * 0, 0
    world = dist.get_world_size() if distributed() else 1
    grad_value = total * world / n
    value = total.detach().clone()
    if distributed():
        dist.all_reduce(value)
    return grad_value + (value / n - grad_value.detach()), n


def sigreg(x, step, *, slices=256, points=17, t_max=3., seed=1234):
    """Sliced Epps-Pulley statistic against N(0,I), integrated by trapezoids.

    Formula reference: Mol-JEPA src/models/losses/sigreg.py. This implementation
    reduces characteristic-function SUMS with autograd and global counts, so
    uneven/empty ranks have the same value/gradient as one concatenated batch.
    Projections are seeded by successful update count, without mutating on eval.
    """
    x = x.float()
    n = global_count(len(x), x.device)
    if n < 2:
        return x.sum() * 0, n
    generator = torch.Generator(device=x.device).manual_seed(seed + int(step))
    directions = F.normalize(torch.randn(x.size(-1), slices, device=x.device, generator=generator), dim=0)
    t = torch.linspace(0, t_max, points, device=x.device)
    phi = torch.exp(-t.square() / 2)
    with torch.autocast(x.device.type, enabled=False):
        phases = (x @ directions)[..., None] * t
    sums = torch.stack([phases.cos().sum(0), phases.sin().sum(0)])
    if distributed():
        sums = all_reduce(sums)
    real, imag = sums / n
    error = ((real - phi).square() + imag.square()) * phi
    return (2 * n * torch.trapezoid(error, t, dim=-1)).mean(), n


def global_latent_gradient_norm(loss, full):
    # Stop at the intermediate encoder outputs. Parameter .grad/DDP hooks are
    # untouched; the ordinary backward below still uses the original graph.
    gradient = torch.autograd.grad(loss, full, retain_graph=True)[0]
    world = dist.get_world_size() if distributed() else 1
    squared = (gradient.detach().float() / world).square().sum()
    if distributed():
        dist.all_reduce(squared)
    return squared.sqrt()


def gather_rows(x):
    """Differentiable ragged gather, including ranks with zero local pairs."""
    if not distributed():
        return x
    n = torch.tensor([len(x)], device=x.device, dtype=torch.long)
    sizes = [torch.zeros_like(n) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, n)
    sizes = [int(s) for s in sizes]
    maximum = max(sizes)
    if maximum == 0:
        return x
    padded = F.pad(x, (0, 0, 0, maximum - len(x)))
    parts = all_gather(padded)
    return torch.cat([part[:size] for part, size in zip(parts, sizes)])


def retrieval_loss(model, full, batch, temperature):
    observed = batch["available"]
    molecule = model.names.index("molecule")
    spectra = observed.clone()
    for j, name in enumerate(model.names):
        if name in STRUCTURES:
            spectra[:, j] = False
    paired = observed[:, molecule] & spectra.any(1)
    # Encoding only these views also makes the interface useful at inference.
    structure = torch.zeros_like(observed[paired])
    structure[:, molecule] = True
    if paired.any():
        q = model.retrieval(full[paired], spectra[paired])
        c = model.retrieval(full[paired], structure)
    else:
        q = c = full.new_empty(0, full.size(-1)) + full.sum() * 0
    q, c = gather_rows(q), gather_rows(c)
    ids = batch["group_ids"][paired].tolist()
    if distributed():
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, ids)
        ids = [item for part in parts for item in part]
    if not ids:
        return full.sum() * 0, 0
    ids = torch.tensor(ids, device=full.device)
    positive = ids[:, None] == ids[None, :]
    with torch.autocast(full.device.type, enabled=False):
        logits = q.float() @ c.float().T / temperature
    def direction(scores, positives):
        return (scores.logsumexp(1) - scores.masked_fill(~positives, -torch.inf).logsumexp(1)).mean()
    return (direction(logits, positive) + direction(logits.T, positive.T)) / 2, len(ids)


class Objective(nn.Module):
    """DDP wraps the complete objective, so sparse unused encoders are discoverable."""
    def __init__(self, model, config):
        super().__init__()
        self.model, self.config = model, config
        from .staged_pretraining import validate_a_weight_schedule
        validate_a_weight_schedule(config)
        policies = config.get("local_mask_policies", {})
        if not isinstance(policies, dict) or any(name not in model.names for name in policies):
            raise ValueError("local_mask_policies must map existing modality names to explicit policies")
        self.local_mask_policies = {
            name: validate_local_mask_policy(name, policy) for name, policy in policies.items()
        }
        # Detached per-observation rows from the latest forward let internal
        # monitoring pool exact distributions instead of averaging batch p95s.
        self.last_mask_diagnostics = {}
        # Absent policy preserves historical checkpoints and downstream recipes.
        self.clean_encoder_mode = config.get("clean_encoder_mode", "train_v1")
        self.gradient_interval = config.get("gradient_diagnostic_interval_updates", 0)
        if type(self.gradient_interval) is not int or self.gradient_interval < 0:
            raise ValueError("gradient_diagnostic_interval_updates must be a nonnegative integer")
        if self.clean_encoder_mode not in {"train_v1", "eval_with_grad_v1"}:
            raise ValueError("clean_encoder_mode must be train_v1 or eval_with_grad_v1")
        if config.get("generation_weight", 0) and not model.decoders:
            raise ValueError("Generation loss requires configured spectrum decoders")
        if model.generation_readout in {"molecule_global_v1", "molecule_native_v1"}:
            if (config.get("generation_weight", 0) <= 0
                    or any(config.get(k, default) for k, default in [
                        ("a_weight", 1), ("b_weight", 1), ("reg_weight", .01), ("retrieval_weight", 0)])):
                raise ValueError("Native molecule readouts are restricted to pure downstream spectrum generation")

    def forward(self, batch, molecule_perturbation=None):
        model, cfg = self.model, self.config
        self.last_mask_diagnostics = {}
        generation_only = cfg.get("generation_weight", 0) and not any(cfg.get(k, default) for k, default in [("a_weight", 1), ("b_weight", 1), ("reg_weight", .01), ("retrieval_weight", 0)])
        if generation_only:
            # Empty DDP ranks need a differentiable zero on an active parameter.
            # The direct readout freezes cross_cls, so it cannot be its anchor.
            zero = (next(model.decoders["ms"].parameters()).reshape(-1)[0] * 0
                    if model.generation_readout in {"molecule_global_v1", "molecule_native_v1"} else model.cross_cls.sum() * 0)
            if molecule_perturbation is not None:
                zero = zero + molecule_perturbation.sum() * 0
            loss, metrics = generation_loss(model, batch, zero, cfg.get("generation_cosine_weight", 1.),
                                           molecule_perturbation=molecule_perturbation)
            raw_loss = loss
            loss = loss * cfg["generation_weight"]
            metrics.update(loss=loss.detach(), loss_generation=raw_loss.detach(), loss_a=zero.detach(), loss_b=zero.detach(), loss_reg=zero.detach(), loss_retrieval=zero.detach())
            return loss, metrics
        if molecule_perturbation is not None:
            raise ValueError("FLAG is restricted to pure downstream spectrum generation")
        full = model.encode_clean(batch, deterministic=self.clean_encoder_mode == "eval_with_grad_v1")
        zero = full.sum() * 0
        a, b, regularizers = [], [], []
        metrics = {}
        progress = min(1., int(model.updates) / max(1, cfg.get("mask_ramp_updates", 10000)))
        fraction = cfg.get("mask_start", .1) + progress * (cfg.get("mask_end", .3) - cfg.get("mask_start", .1))
        from .ir_ablation import paired_contexts, PAIRED_POLICIES
        if cfg.get('ir_ablation') in PAIRED_POLICIES:
            visible, target, categories = paired_contexts(batch['available'])
        else:
            visible, target, categories = sample_modalities(
                batch["available"], model.names.index("molecule"), cfg.get("context_weights", [1, 1, 1, 1]),
                structure_indices=[j for j, name in enumerate(model.names) if name in STRUCTURES])
        predictions = model.predict_cross(full, visible, target, conditions=batch.get("conditions"))[0] if cfg.get("b_weight", 1) else None
        for j, name in enumerate(model.names):
            exists = batch["available"][:, j]
            if cfg.get("a_weight", 1):
                values = full.new_empty(0)
                hidden_fraction = hidden_signal = 0.
                mask_diagnostics = None
                local_policy = self.local_mask_policies.get(name)
                if exists.any():
                    data = batch["inputs"][name]
                    mask, eligible, mask_diagnostics = sample_local_with_diagnostics(
                        name, data, fraction, model.config["modalities"][name], policy=local_policy)
                    hidden_fraction = float(mask.float().mean())
                    if name not in STRUCTURES | {"ms"}:
                        signal = data["values"].abs()
                        signal = signal - signal.flatten(1).amin(1).reshape([-1] + [1] * (signal.ndim - 1))
                        hidden_signal = float((signal * mask).sum() / signal.sum().clamp_min(1e-8))
                    if eligible.any():
                        selected = {key: value[eligible] for key, value in data.items()}
                        from .activation_recompute import recompute
                        def masked_view(data, local_mask, encoder=model.online[name], predictor=model.local_predictors[name]):
                            return predictor(encoder(data, local_mask))
                        pred = recompute(masked_view, selected, mask[eligible],
                                         modules=(model.online[name], model.local_predictors[name]),
                                         enabled=model.config.get('pretraining_view_recompute', False))
                        with torch.no_grad():
                            truth = model.teacher[name](selected).global_latent
                        values = 1 - F.cosine_similarity(pred.float(), truth.float(), dim=-1)
                loss, n = global_mean(values, zero)
                if n:
                    a.append(loss)
                metrics[f"a/{name}"] = loss.detach()
                metrics[f"a_count/{name}"] = n
                metrics[f"a_skipped/{name}"] = global_count(exists.sum(), full.device) - n
                metrics[f"mask_fraction_local/{name}"] = hidden_fraction
                metrics[f"hidden_signal_local/{name}"] = hidden_signal
                if local_policy and local_policy["kind"] in {"peak_cluster_budget_v1", "peak_cluster_no_signal_budget_v1"}:
                    # All ranks participate, even when this rank has no observed
                    # modality or no eligible A view. Internal monitor is local.
                    summary = summarize_mask_diagnostics(
                        mask_diagnostics, full.device, distributed=distributed())
                    if summary["eligible_count"] != n:
                        raise ValueError("Global mask eligibility differs from the Task A loss denominator")
                    self.last_mask_diagnostics[name] = mask_diagnostics
                    metrics.update({f"mask_global/{name}/{key}": value for key, value in summary.items()})
            if predictions is not None:
                values = (predictions[target[:, j], j].float() - full[target[:, j], j].float()).square().mean(-1)
                loss, n = global_mean(values, zero)
                if n:
                    b.append(loss)
                metrics[f"b/{name}"], metrics[f"b_count/{name}"] = loss.detach(), n
            if cfg.get("reg_weight", .01):
                # Removing a modality must not renumber random projections for
                # the remaining modalities in this controlled experiment.
                seed_index = j
                if str(cfg.get('contribution_ablation', '')).startswith('six_without_'):
                    from .contribution_ablation import SIX
                    seed_index = SIX.index(name)
                loss, n = sigreg(full[exists, j], model.updates,
                                 slices=cfg.get("sigreg_slices", 256),
                                 seed=cfg.get("sigreg_seed", 1234) + seed_index * 1000003)
                if n >= 2:
                    regularizers.append(loss)
                metrics[f"sigreg/{name}"], metrics[f"sigreg_count/{name}"] = loss.detach(), n
        average = lambda items: torch.stack(items).mean() if items else zero
        reduce_terms = (lambda items: torch.stack(items).sum() / 2 if items else zero) if cfg.get('ir_ablation') in PAIRED_POLICIES else average
        la, lb, lr = reduce_terms(a), reduce_terms(b), reduce_terms(regularizers)
        ret, pairs = (retrieval_loss(model, full, batch, cfg.get("temperature", .07))
                      if cfg.get("retrieval_weight", 0) else (zero, 0))
        from .staged_pretraining import effective_a_weight
        aw = effective_a_weight(cfg, int(model.updates), training=self.training)
        loss = aw * la + cfg.get("b_weight", 1) * lb + cfg.get("reg_weight", .01) * lr + cfg.get("retrieval_weight", 0) * ret
        if cfg.get("a_weight_schedule") is not None:
            metrics.update(a_weight_effective=full.new_tensor(aw, dtype=torch.float32),
                           loss_a_weighted=(aw * la).detach(),
                           loss_b_weighted=(cfg.get("b_weight", 1) * lb).detach(),
                           loss_reg_weighted=(cfg.get("reg_weight", .01) * lr).detach())
        if self.training and self.gradient_interval and int(model.updates) % self.gradient_interval == 0:
            gb = global_latent_gradient_norm(cfg.get("b_weight", 1) * lb, full)
            gr = global_latent_gradient_norm(cfg.get("reg_weight", .01) * lr, full)
            metrics.update(gradient_b_global_latents=gb, gradient_weighted_reg_global_latents=gr,
                           gradient_reg_to_b_global_latents=gr / gb.clamp_min(1e-12))
        gen, gen_metrics = (generation_loss(model, batch, zero, cfg.get("generation_cosine_weight", 1.))
                            if cfg.get("generation_weight", 0) else (zero, {}))
        loss = loss + cfg.get("generation_weight", 0) * gen
        metrics.update(gen_metrics)
        metrics["loss_generation"] = gen.detach()
        metrics.update(loss=loss.detach(), loss_a=la.detach(), loss_b=lb.detach(),
                       loss_reg=lr.detach(), loss_retrieval=ret.detach(), retrieval_pairs=pairs)
        for k, label in enumerate(["molecule", "single_spectrum", "multi_spectrum", "random"]):
            metrics[f"contexts/{label}"] = global_count((categories == k).sum(), full.device)
        return loss, metrics
