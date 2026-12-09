"""Optional modality adapters; historical native readouts remain unchanged."""
from torch import nn


def global_adapter(input_width, latent):
    # A modality encoder adapter, not a separate loss-space projection.
    return nn.Sequential(nn.Linear(input_width, latent), nn.LayerNorm(latent), nn.GELU(),
                         nn.Linear(latent, latent), nn.LayerNorm(latent), nn.GELU(),
                         nn.Linear(latent, latent))


def adapter_policy(settings):
    policy = settings.get("global_adapter", "legacy")
    if policy not in {"legacy", "mlp_v1"}:
        raise ValueError("global_adapter must be legacy or mlp_v1")
    return policy
