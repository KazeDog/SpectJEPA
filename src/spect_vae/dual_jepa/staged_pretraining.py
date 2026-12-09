"""Versioned protected adaptation of official encoders with a successful-update clock.

DDP must be constructed while both backbones require gradients. The optimizer
also retains all future trainable parameters. Only afterwards are backbone
leaves frozen; find_unused_parameters handles them until unfreezing. No frozen
parameter has a gradient, Adam moment, weight decay or optimizer update.
"""
import math


def validate_a_weight_schedule(cfg):
    schedule = cfg.get("a_weight_schedule")
    if schedule is None:
        return
    if (not isinstance(schedule, dict) or set(schedule) != {"kind", "start_weight", "ramp_updates"}
            or schedule.get("kind") != "linear_successful_updates_v1"
            or type(schedule.get("ramp_updates")) is not int or schedule["ramp_updates"] < 1):
        raise ValueError("Invalid A weight schedule")
    start, end = schedule.get("start_weight"), cfg.get("a_weight", 1.)
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in (start, end)) or not 0 < start <= end):
        raise ValueError("A weights must be finite and 0 < start <= final")
    if cfg.get("encoder_schedule", {}).get("kind") != "protected_dual_task_v1":
        raise ValueError("A weight ramp requires explicit protected_dual_task_v1")


def effective_a_weight(cfg, successful_updates, *, training):
    """Training ramps on successful updates; evaluation uses a fixed final weight."""
    end = cfg.get("a_weight", 1.)
    schedule = cfg.get("a_weight_schedule")
    if not training or schedule is None:
        return end
    fraction = min(1., max(0., successful_updates / schedule["ramp_updates"]))
    return schedule["start_weight"] + fraction * (end - schedule["start_weight"])


def validate_staged_pretraining(config):
    cfg = config["training"]
    policy = cfg.get("encoder_schedule")
    if policy is None:
        return None
    validate_a_weight_schedule(cfg)
    from .contribution_ablation import validate_contribution_ablation
    ablation = validate_contribution_ablation(config)
    from .ir_ablation import validate_ir_ablation, PAIRED_POLICIES
    ir_ablation = validate_ir_ablation(config)
    if (not isinstance(policy, dict) or policy.get("kind") not in {"protected_b_only_v1", "protected_dual_task_v1"}
            or set(policy) - {"kind", "freeze_updates", "backbone_lr", "backbone_warmup_updates"}):
        raise ValueError("Unknown encoder_schedule")
    if (config["data"]["purpose"] != "pretrain"
            or cfg.get("pretraining_initialization") != "external_encoders_v1"
            or (not ablation and cfg.get("b_weight", 1) <= 0)
            or (not ablation and cfg.get("reg_weight", .01) <= 0) or cfg.get("generation_weight", 0)
            or cfg.get("retrieval_weight", 0) or cfg.get("clean_encoder_mode") != "eval_with_grad_v1"
            or set(config["model"]["modalities"]) != (set(PAIRED_POLICIES[cfg['ir_ablation']]) if ir_ablation else {"molecule", "ms"})):
        raise ValueError("Protected schedule requires external molecule/MS pretraining with deterministic online targets")
    if policy["kind"] == "protected_b_only_v1":
        if cfg.get("a_weight", 1) != 0 or cfg.get("a_weight_schedule") is not None:
            raise ValueError("Legacy B-only policy cannot enable A")
    elif not ablation and (cfg.get("a_weight", 0) <= 0 or cfg.get("a_weight_schedule") is None):
        raise ValueError("Protected dual-task policy requires A and its explicit weight ramp")
    for name, kind, initialization in (("molecule", "unimol_v1", "official_unimol_v1"),
                                       ("ms", "dreams_pretrained_v1", "official_dreams_ssl_v1")):
        spec = config["model"].get("encoder_configs", {}).get(name, {})
        if spec.get("kind") != kind or spec.get("global_adapter") != "mlp_v1":
            raise ValueError("Protected backbones require explicit trainable MLP modality adapters")
        if cfg.get("molecule_initialization" if name == "molecule" else "ms_initialization") != initialization:
            raise ValueError("Protected backbones require both official initializations")
    for key in ("freeze_updates", "backbone_warmup_updates"):
        if type(policy.get(key)) is not int or policy[key] < 1:
            raise ValueError(f"encoder_schedule.{key} must be a positive integer")
    lr = policy.get("backbone_lr")
    if not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 0 < lr < cfg.get("lr", 1e-4):
        raise ValueError("backbone_lr must be finite, positive and smaller than adapter/cross lr")
    return policy


def backbone_name(name):
    if name.startswith(("online.molecule.embed_tokens.", "online.molecule.encoder.",
                        "online.molecule.gbf.", "online.molecule.gbf_proj.")):
        return "molecule_backbone"
    if name.startswith("online.ms.core."):
        return "ms_backbone"
    return None


def prepare_staged_parameters(model, cfg):
    if cfg.get("encoder_schedule") is None:
        return
    # Leave all backbone leaves enabled until after DDP registers its hooks.
    model.local_predictors.requires_grad_(cfg["encoder_schedule"]["kind"] == "protected_dual_task_v1")
    if cfg.get('contribution_ablation'):
        model.local_predictors.requires_grad_(cfg.get('a_weight', 1) > 0)
        if not cfg.get('b_weight', 1):
            for module in (model.cross, model.cross_out):
                module.requires_grad_(False)
            for parameter in (model.modality_embedding, model.hidden_embedding, model.cross_cls):
                parameter.requires_grad_(False)
            if hasattr(model, 'ms_target_conditions'):
                model.ms_target_conditions.requires_grad_(False)
    model.retrieval_head.requires_grad_(False)


def staged_parameter_groups(model, cfg):
    groups = {name: [] for name in ("molecule_backbone", "ms_backbone", "adapters_and_cross")}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[backbone_name(name) or "adapters_and_cross"].append(parameter)
    if not all(groups.values()):
        raise ValueError("Protected pretraining requires both backbones and trainable adapters/cross")
    return [dict(name=name, params=params) for name, params in groups.items()]


def apply_staged_phase(model, cfg, step):
    policy = cfg.get("encoder_schedule")
    if policy is None:
        return None
    frozen = step < policy["freeze_updates"]
    for name, parameter in model.named_parameters():
        if backbone_name(name):
            parameter.requires_grad_(not frozen)
    return "adapters_only" if frozen else "joint_low_lr"


def set_training_learning_rates(optimizer, cfg, step, total, schedule):
    policy = cfg.get("encoder_schedule")
    for group in optimizer.param_groups:
        if policy and group.get("name", "").endswith("_backbone"):
            age = step - policy["freeze_updates"]
            group["lr"] = (0. if age < 0 else schedule(
                {**cfg, "lr": policy["backbone_lr"], "warmup_updates": 0},
                age, max(1, total - policy["freeze_updates"]))
                * min(1., (age + 1) / policy["backbone_warmup_updates"]))
        else:
            group["lr"] = schedule(cfg, step, total)
