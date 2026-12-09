"""Explicit external encoder initialization; construction and resume stay offline."""
from __future__ import annotations


def validate_external_initialization(config, *, unimol=None, dreams=None,
                                     resume=None, local_checkpoint=None):
    training = config["training"]
    purpose = config["data"]["purpose"]
    policy = training.get("pretraining_initialization", "random")
    if policy not in {"random", "external_encoders_v1"}:
        raise ValueError("Unknown pretraining initialization policy")
    if resume and (unimol or dreams):
        raise ValueError("External encoder initialization cannot be combined with resume")
    if purpose == "pretrain":
        if local_checkpoint:
            raise ValueError("Pretraining cannot initialize from a downstream/local JEPA checkpoint")
        if (unimol or dreams) and policy != "external_encoders_v1":
            raise ValueError("Pretrained encoders require explicit external_encoders_v1 pretraining policy")
        if policy == "external_encoders_v1" and not (unimol or dreams or resume):
            raise ValueError("External-encoder pretraining requires explicit weights or its own resume")
    for name, requested, kind, field, required in (
        ("molecule", unimol, "unimol_v1", "molecule_initialization", "official_unimol_v1"),
        ("ms", dreams, "dreams_pretrained_v1", "ms_initialization", "official_dreams_ssl_v1"),
    ):
        declared = training.get(field)
        if declared is not None and declared != required:
            raise ValueError(f"Unsupported {field}: {declared}")
        if declared == required and not (requested or resume or local_checkpoint):
            raise ValueError(f"This experiment requires explicit {required} weights or a compatible checkpoint")
        if requested:
            settings = config["model"].get("encoder_configs", {}).get(name, {})
            if settings.get("kind") != kind:
                raise ValueError(f"Official {name} weights require encoder kind {kind}")
            if not training.get("unimol_pretrained_sha256" if name == "molecule" else "dreams_pretrained_sha256"):
                raise ValueError(f"Official {name} weights require an expected SHA256 in the config")
    if dreams and local_checkpoint:
        raise ValueError("Do not replace the learned MS encoder while initializing from local JEPA")
    return policy


def initialize_official_dreams(model, path, expected_sha256):
    """Load trainable online weights, then copy the ENTIRE encoder into EMA."""
    report = model.online["ms"].load_official(path, expected_sha256)
    model.teacher["ms"].load_state_dict(model.online["ms"].state_dict(), strict=True)
    model.teacher["ms"].requires_grad_(False).eval()
    return report
