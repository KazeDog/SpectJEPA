"""SpectJEPA modality-native paired encoders for single- and multi-spectrum retrieval."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .data import sha256
from .ir_retrieval import checked
from .secs_encoders import SECSEncoder
from .unimol_encoder import UniMolEncoder

MODALITIES = ("ir", "h_nmr", "c_nmr", "hsqc")
EMBEDDING_WIDTHS = {"ir": 512, "h_nmr": 1024, "c_nmr": 512, "hsqc": 1024}
NATIVE_WIDTHS = {"ir": 512, "h_nmr": 1024, "c_nmr": 256, "hsqc": 1024}


def validate_carbon_source_spec(source, checkpoint):
    expected = source.get("modalities", {}).get("c_nmr")
    saved = checkpoint.get("config", {}).get("model", {}).get("modalities", {}).get("c_nmr")
    if not isinstance(expected, dict) or not isinstance(saved, dict) or saved != expected:
        raise ValueError("SpectJEPA carbon source input specification differs from its checkpoint")
    return expected


def _projection(input_width, output_width, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, output_width))


class SpectrumRetrievalModel(nn.Module):
    """SpectJEPA 3D-molecule <-> spectrum retriever returning L2-normalized embeddings."""

    def __init__(self, config, group="jepa", modality="c_nmr", initialize=True):
        super().__init__()
        if group != "jepa" or modality not in MODALITIES:
            raise ValueError(f"Unsupported retrieval specification: {group}/{modality} (only group='jepa' is supported)")
        self.group, self.modality = "jepa", modality
        self.embedding_width = EMBEDDING_WIDTHS[modality]
        self.native_width = NATIVE_WIDTHS[modality]

        source_path = Path(config["jepa_config"])
        if config.get("jepa_config_sha256"):
            checked(source_path, config["jepa_config_sha256"])
        source = yaml.safe_load(source_path.read_text())["model"]
        molecule_settings = dict(source["encoder_configs"]["molecule"])
        molecule_settings.pop("global_adapter", None)
        self.molecule = UniMolEncoder(512, molecule_settings)
        self.spectrum = SECSEncoder(modality, source["modalities"][modality], source["latent"], source["encoder_configs"][modality])
        self.spectrum.project = nn.Identity()

        self.transfer_provenance = {
            "group": "jepa",
            "modality": modality,
            "embedding_width": self.embedding_width,
            "initialized": bool(initialize),
            "architecture_path": str(source_path),
            "architecture_sha256": sha256(source_path),
        }
        if initialize:
            path = checked(Path(config["jepa_checkpoint"]), config.get("jepa_checkpoint_sha256"))
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except Exception:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if isinstance(checkpoint, dict) and "model" in checkpoint:
                if modality == "c_nmr" and "config" in checkpoint:
                    validate_carbon_source_spec(source, checkpoint)
                state = checkpoint["model"]
            else:
                state = checkpoint
            for name, module in (("molecule", self.molecule), (modality, self.spectrum)):
                prefix = f"online.{name}."
                selected = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix) and k[len(prefix) :] in module.state_dict()}
                module.load_state_dict(selected, strict=True)

        seed = int(config.get("head_seed", config.get("seed", 42))) + 1000 * MODALITIES.index(modality)
        self.molecule_head = _projection(512, self.embedding_width, seed + 17)
        self.spectrum_head = _projection(self.native_width, self.embedding_width, seed + 31)

    def encode_molecule(self, inputs):
        latent = self.molecule(inputs, native_only=True).native_global_latent
        return F.normalize(self.molecule_head(latent).float(), dim=-1)

    def encode_spectrum(self, values):
        if isinstance(values, dict):
            values = values["values"]
        if self.modality == "hsqc":
            if values.ndim == 3:
                values = values[:, None]
        elif values.ndim == 2:
            values = values[:, None]
        latent = self.spectrum({"values": values}).global_latent
        return F.normalize(self.spectrum_head(latent).float(), dim=-1)

    def forward(self, molecule, spectrum):
        return self.encode_molecule(molecule), self.encode_spectrum(spectrum)
