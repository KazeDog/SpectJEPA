"""Independent structure-to-IR/NMR spectrum models for a common protocol.

The SIX-PM comparison transfers only the fixed internal-monitor-best native
Uni-Mol encoder from the completed 10,000-update budget. Cross-modal modules,
spectral encoders and EMA are absent from this downstream computation. The
official-Uni-Mol control uses exactly the same decoder and its initialization.
DetaNet is a geometry-backbone/direct-spectrum adaptation, not a reproduction
of the paper's Hessian/dipole derivative-chain spectrum calculation.

Constructors never load pretrained weights. ``build_forward_model`` performs
explicit initialization only when requested; checkpoint restoration must use
``initialize=False`` and restore the saved metadata and complete state_dict.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .data import sha256
from .optical_models import (SOURCE_CHECKPOINT, SOURCE_SHA256, SOURCE_UPDATES,
                             _selected_state, _verified_source)
from .unimol_encoder import UniMolEncoder


FORMAT = "forward_spectra_common_models_v1"
METHODS = ("jepa",)
TARGET_SHAPES = {"ir": (1, 3501), "c_nmr": (1, 512),
                 "h_nmr": (1, 10000), "hsqc": (1, 512, 512)}
OFFICIAL_UNIMOL_SHA256 = "da27196af09a8c6d089e10b7764b6a716bcc33da227fc118f5b45b0e484585e9"
_UNIMOL_SETTINGS = dict(kind="unimol_v1", width=512, layers=15, heads=64,
                        ffn_dim=2048, dropout=0.1)
_ACTIVATIONS = {"softplus", "sigmoid", "relu", "identity"}


def _source_contract(config):
    """Opt-in transfer from an explicitly audited source; legacy stays pinned."""
    value = config.get("jepa_source")
    if value is None:
        return None
    keys = {"kind", "updates", "architecture", "architecture_sha256", "data_sha256"}
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError("Explicit JEPA source requires the complete audited source contract")
    if value["kind"] != "audited_native_source_v1":
        raise ValueError("Unknown native JEPA transfer source version")
    if type(value["updates"]) is not int or value["updates"] < 1:
        raise ValueError("Explicit JEPA source requires a positive successful-update count")
    if not isinstance(value["architecture"], str) or not value["architecture"]:
        raise ValueError("Explicit JEPA source requires its architecture configuration")
    for digest in (value["architecture_sha256"], value["data_sha256"],
                   config.get("jepa_checkpoint_sha256", "")):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Explicit JEPA source SHA256 is invalid")
    if not config.get("jepa_checkpoint"):
        raise ValueError("Explicit JEPA source requires its immutable checkpoint path")
    return copy.deepcopy(dict(value))


def _verified_audited_source(checkpoint, expected_sha256, contract):
    """Validate actual formal weights, full saved configuration and data lineage."""
    architecture = Path(contract["architecture"])
    if sha256(architecture) != contract["architecture_sha256"]:
        raise ValueError("Native JEPA source architecture SHA256 differs")
    expected = yaml.safe_load(architecture.read_text())
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if sha256(path) != expected_sha256:
        raise ValueError("Native JEPA source checkpoint SHA256 differs")
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if (payload.get("format") != "dual_jepa_v1" or payload.get("bounded_execution_check", False)
            or payload.get("config") != expected or payload.get("data_sha256") != contract["data_sha256"]):
        raise ValueError("Native JEPA source is bounded or has a different configuration/data lineage")
    state, model = payload["model"], expected["model"]
    updates = state.get("updates")
    if not isinstance(updates, torch.Tensor) or updates.numel() != 1 or int(updates) != contract["updates"]:
        raise ValueError("Native JEPA source successful-update count differs")
    molecule = dict(model["encoder_configs"]["molecule"])
    if (molecule.pop("global_adapter", None) != "mlp_v1" or molecule != _UNIMOL_SETTINGS
            or model["modalities"].get("molecule") != dict(max_atoms=256, representation="unimol_v1_no_h")
            or model.get("generation")):
        raise ValueError("Native JEPA source molecule architecture/input or pretraining heads differ")
    provenance = dict(checkpoint=str(path), checkpoint_sha256=expected_sha256,
        successful_updates=int(updates), pretraining_modalities=list(model["modalities"]),
        pretraining_data_sha256=payload["data_sha256"],
        pretraining_source_contract=copy.deepcopy(contract),
        source_initialization=copy.deepcopy(payload.get("initialization", {})),
        selection="fixed internal monitor-best; not downstream performance")
    return state, model, provenance


def tensor_state_sha256(state):
    """Stable digest of named dense tensor contents, including shapes/dtypes."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("State digest requires dense tensors")
        value = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _task_name(task):
    if not isinstance(task, str):
        raise TypeError("Forward-spectrum task must be a string")
    task = task.removeprefix("forward_")
    if task not in TARGET_SHAPES:
        raise ValueError(f"Unsupported forward-spectrum task: {task}")
    return task


class SpectrumDecoder(nn.Module):
    """One common decoder per task, identically initialized for all backbones.

    HSQC's full 512-by-512 output uses a learned 16-by-16 seed and five local
    upsampling stages. This avoids a 512-to-262144 dense matrix while retaining
    an actual pixel-level full-spectrum target. No target peaks are provided
    to the decoder, and no hard peak selection enters its forward pass.
    """

    def __init__(self, task, target_shape, *, hidden=512, dropout=0.1,
                 activation="softplus"):
        super().__init__()
        self.task = _task_name(task)
        self.target_shape = tuple(target_shape)
        if self.target_shape != TARGET_SHAPES[self.task]:
            raise ValueError(f"{self.task} requires target_shape={TARGET_SHAPES[self.task]}")
        if type(hidden) is not int or hidden < 1:
            raise ValueError("Spectrum decoder hidden size must be a positive integer")
        if type(dropout) not in {float, int} or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("Invalid spectrum decoder dropout")
        if activation not in _ACTIVATIONS:
            raise ValueError("Unknown spectrum decoder output activation")
        self.activation = activation
        if self.task == "hsqc":
            self.network = nn.Sequential(
                nn.Linear(512, 64 * 16 * 16), nn.GELU(),
                nn.Unflatten(1, (64, 16, 16)),
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(4, 1, 4, stride=2, padding=1),
            )
            kind = "dense_seed16x16_convtranspose5_v1"
        else:
            self.network = nn.Sequential(
                nn.Linear(512, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, self.target_shape[-1]),
                nn.Unflatten(1, self.target_shape),
            )
            kind = "native512_dense_spectrum_v1"
        self.config = dict(kind=kind, target_shape=list(self.target_shape),
                           latent_width=512, hidden=hidden, dropout=float(dropout),
                           activation=activation)

    def forward(self, latent):
        if latent.ndim != 2 or latent.shape[1] != 512:
            raise ValueError("Spectrum decoder requires native [batch,512] molecule latents")
        value = self.network(latent)
        if self.activation == "softplus":
            value = F.softplus(value)
        elif self.activation == "sigmoid":
            value = value.sigmoid()
        elif self.activation == "relu":
            value = value.relu()
        return value


class ForwardSpectraModel(nn.Module):
    """Structure-only encoder and new task-specific spectrum decoder."""

    def __init__(self, config, task, method):
        super().__init__()
        if not isinstance(config, Mapping):
            raise TypeError("Forward-spectrum configuration must be a mapping")
        self.task = _task_name(task)
        if method not in METHODS:
            raise ValueError(f"Unknown forward-spectrum method: {method}")
        self.method = method
        self.jepa_source_contract = _source_contract(config)
        self.jepa_source_sha256 = config.get("jepa_checkpoint_sha256", SOURCE_SHA256)
        self.seed = config.get("seed", 42)
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 63 - 1:
            raise ValueError("Invalid forward-spectrum initialization seed")
        task_specs = config.get("task_specs", {})
        if not isinstance(task_specs, Mapping):
            raise TypeError("task_specs must be a mapping")
        spec = task_specs.get(self.task, {})
        if not isinstance(spec, Mapping):
            raise TypeError("Each task specification must be a mapping")
        if "target_shape" not in spec:
            raise ValueError("Each forward task must explicitly declare its target_shape")
        shape = spec["target_shape"]
        head = config.get("decoder", {})
        if not isinstance(head, Mapping) or set(head) - {"hidden", "dropout", "activation"}:
            raise ValueError("Unknown forward-spectrum decoder settings")
        activation = spec.get("output_activation", head.get("activation", "softplus"))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            # Construct first so backbone construction cannot perturb pairing.
            self.spectrum_head = SpectrumDecoder(self.task, shape,
                hidden=head.get("hidden", 512), dropout=head.get("dropout", 0.1),
                activation=activation)
        self.initial_head_sha256 = tensor_state_sha256(self.spectrum_head.state_dict())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed + 1)
            if method in {"jepa", "unimol_official"}:
                self.molecule = UniMolEncoder(512, dict(_UNIMOL_SETTINGS))
                self.encoder_settings = dict(_UNIMOL_SETTINGS)
            else:
                from .detanet_encoder import DetaNetEncoder
                self.encoder_settings = dict(width=128, layers=3, heads=8,
                    max_degree=3, radial=32, cutoff=5.,
                    max_atomic_number=spec.get("detanet_max_atomic_number", 9 if self.task == "ir" else 36),
                    dropout=0.)
                if spec.get("detanet_electronic_extension") is not None:
                    self.encoder_settings["electronic_extension"] = spec["detanet_electronic_extension"]
                self.molecule = DetaNetEncoder({}, 512, self.encoder_settings)
        default_geometry = "observed_QM9S_geometry_with_H" if self.task == "ir" else "SECS_structure_conformer_heavy_atoms"
        self.config = dict(task=self.task, method=method, seed=self.seed,
            decoder=copy.deepcopy(self.spectrum_head.config),
            encoder=copy.deepcopy(self.encoder_settings),
            geometry_provenance=spec.get("geometry_kind", spec.get("geometry_provenance", default_geometry)))
        self.initialization = dict(kind="random_pending_explicit_initialization",
                                   seed=self.seed, pretrained_encoder=False)

    def forward(self, inputs):
        expected = ({"tokens", "positions", "valid"} if self.method != "detanet_common"
                    else {"atomic_numbers", "positions", "valid"})
        if not isinstance(inputs, Mapping) or set(inputs) != expected:
            raise ValueError(f"Structure-to-spectrum forward accepts only {sorted(expected)}")
        if self.method == "detanet_common":
            latent = self.molecule(inputs).global_latent
        else:
            latent = self.molecule(inputs, native_only=True).native_global_latent
        return self.spectrum_head(latent)

    def initialize_jepa(self, checkpoint=SOURCE_CHECKPOINT, *, expected_sha256=SOURCE_SHA256):
        if self.method != "jepa" or self.initialization["kind"] != "random_pending_explicit_initialization":
            raise ValueError("Unexpected or repeated JEPA initialization")
        if self.jepa_source_contract is None:
            state, _, provenance = _verified_source(checkpoint, expected_sha256)
            budget = dict(pretraining_successful_update_budget=10000)
        else:
            if expected_sha256 != self.jepa_source_sha256:
                raise ValueError("Explicit JEPA source differs from the configured SHA256")
            state, _, provenance = _verified_audited_source(checkpoint, expected_sha256, self.jepa_source_contract)
            budget = dict(pretraining_successful_updates=self.jepa_source_contract["updates"])
        selected = _selected_state(state, "online.molecule.", self.molecule,
                                   omitted_prefixes=("global_adapter.",))
        self.molecule.load_state_dict(selected, strict=True)
        self.initialization = dict(provenance, kind="jepa_native_online_unimol",
            seed=self.seed, pretrained_encoder=True,
            **budget,
            encoder_state_sha256=tensor_state_sha256(self.molecule.state_dict()),
            loaded_tensors=len(selected), new_modules=["spectrum_head"],
            omitted_source_modules=["global_adapter", "cross", "spectral_encoders", "EMA", "A", "B"])

    def initialize_official(self, checkpoint, *, expected_sha256):
        if self.method != "unimol_official" or self.initialization["kind"] != "random_pending_explicit_initialization":
            raise ValueError("Unexpected or repeated official-Uni-Mol initialization")
        if expected_sha256 != OFFICIAL_UNIMOL_SHA256:
            raise ValueError("Official Uni-Mol checkpoint differs from the common experiment source")
        provenance = self.molecule.load_official(checkpoint, expected_sha256)
        self.initialization = dict(kind="official_unimol_no_local_jepa", seed=self.seed,
            pretrained_encoder=True, local_jepa_pretraining_updates=0,
            checkpoint=str(Path(checkpoint).expanduser().resolve()),
            checkpoint_sha256=expected_sha256, official_loader=provenance,
            encoder_state_sha256=tensor_state_sha256(self.molecule.state_dict()),
            new_modules=["spectrum_head"])

    def initialize_random_detanet(self):
        if self.method != "detanet_common" or self.initialization["kind"] != "random_pending_explicit_initialization":
            raise ValueError("Unexpected or repeated DetaNet initialization")
        self.initialization = dict(kind="random_detanet_common_direct_head", seed=self.seed,
            pretrained_encoder=False, local_jepa_pretraining_updates=0,
            encoder_state_sha256=tensor_state_sha256(self.molecule.state_dict()),
            upstream_commit="4f92e643ab64651b91c4a1392cf389ddfd0d89f0",
            scope="DetaNet_interaction_core_plus_common_direct_spectrum_decoder; not derivative-chain paper reproduction")

    @property
    def transfer_provenance(self):
        return copy.deepcopy(self.initialization)

    def provenance(self):
        return dict(format=FORMAT, config=copy.deepcopy(self.config),
            initialization=copy.deepcopy(self.initialization),
            decoder_initial_state_sha256=self.initial_head_sha256,
            parameters=sum(p.numel() for p in self.parameters()),
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            spectrum_decoder_parameters=sum(p.numel() for p in self.spectrum_head.parameters()),
            input_contract=("atomic_numbers, positions, valid" if self.method == "detanet_common"
                            else "heavy-atom tokens, positions, valid"),
            target_spectrum_in_forward=False, native_molecule_readout=True,
            cross_modal_transformer_in_forward=False, ema_in_forward=False)

    def checkpoint_metadata(self):
        return self.provenance()

    def restore_checkpoint_metadata(self, metadata):
        if (not isinstance(metadata, Mapping) or metadata.get("format") != FORMAT
                or metadata.get("config") != self.config
                or metadata.get("decoder_initial_state_sha256") != self.initial_head_sha256):
            raise ValueError("Forward-spectrum checkpoint architecture/head initialization differs")
        initialization = metadata.get("initialization", {})
        expected_kind = {"jepa": "jepa_native_online_unimol",
            "unimol_official": "official_unimol_no_local_jepa",
            "detanet_common": "random_detanet_common_direct_head"}[self.method]
        if initialization.get("kind") != expected_kind or initialization.get("seed") != self.seed:
            raise ValueError("Forward-spectrum checkpoint initialization provenance differs")
        if self.method == "jepa":
            if self.jepa_source_contract is None:
                if (initialization.get("checkpoint_sha256") != SOURCE_SHA256
                        or initialization.get("successful_updates") != SOURCE_UPDATES
                        or initialization.get("pretraining_successful_update_budget") != 10000
                        or initialization.get("pretraining_source_contract") is not None):
                    raise ValueError("Forward-spectrum checkpoint JEPA pretraining source differs")
            elif (initialization.get("checkpoint_sha256") != self.jepa_source_sha256
                    or initialization.get("successful_updates") != self.jepa_source_contract["updates"]
                    or initialization.get("pretraining_successful_updates") != self.jepa_source_contract["updates"]
                    or initialization.get("pretraining_data_sha256") != self.jepa_source_contract["data_sha256"]
                    or initialization.get("pretraining_source_contract") != self.jepa_source_contract):
                raise ValueError("Forward-spectrum checkpoint audited JEPA source differs")
        if self.method == "unimol_official" and initialization.get("checkpoint_sha256") != OFFICIAL_UNIMOL_SHA256:
            raise ValueError("Forward-spectrum checkpoint official pretraining source differs")
        digest = initialization.get("encoder_state_sha256", "")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Forward-spectrum checkpoint lacks encoder initialization digest")
        self.initialization = copy.deepcopy(initialization)


def build_forward_model(config, task, method, initialize=True):
    """Build an end-to-end downstream model; return outputs [B,*target_shape]."""
    if type(initialize) is not bool:
        raise TypeError("initialize must be a boolean")
    model = ForwardSpectraModel(config, task, method)
    if initialize:
        if method == "jepa":
            model.initialize_jepa(config.get("jepa_checkpoint", SOURCE_CHECKPOINT),
                                  expected_sha256=config.get("jepa_checkpoint_sha256", SOURCE_SHA256))
        elif method == "unimol_official":
            if not config.get("official_unimol_path"):
                raise ValueError("Official-Uni-Mol control requires official_unimol_path")
            model.initialize_official(config["official_unimol_path"],
                expected_sha256=config.get("official_unimol_sha256", OFFICIAL_UNIMOL_SHA256))
        else:
            model.initialize_random_detanet()
    return model
