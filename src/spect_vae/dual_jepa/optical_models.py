"""Independent optical downstream models with explicit JEPA transfer boundaries.

The selected six-modality checkpoint contains no Raman/UV encoder. Forward
transfer uses its native online Uni-Mol CLS. Reverse transfer optionally uses
only its cross Transformer and named context tokens; every optical input
encoder and the autoregressive SMILES decoder are newly initialized.

Constructors never read checkpoints. Build paired random/JEPA models with the
same configuration and seed, then call ``initialize_from_pretraining`` only on
the JEPA member. No upstream training model, EMA model or decoder is constructed.
"""
from __future__ import annotations

from contextlib import contextmanager

from collections.abc import Mapping
import copy
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .unimol_encoder import UniMolEncoder


SOURCE_CHECKPOINT = "checkpoints/spectjepa_pretrained.pt"
SOURCE_SHA256 = "990828ea1c1f343d18d1af0d694eeec90585d7b9987a51232f9b9a9af1371882"
SOURCE_UPDATES = 8257
FORMAT = "optical_downstream_models_v1"
_SOURCE_MODALITIES = ("molecule", "ms", "ir", "h_nmr", "c_nmr", "hsqc")
_UNIMOL_SETTINGS = dict(kind="unimol_v1", width=512, layers=15, heads=64,
                        ffn_dim=2048, dropout=0.1, global_adapter="mlp_v1")
_MOLECULE_SPEC = dict(max_atoms=256, representation="unimol_v1_no_h")


@contextmanager
def peak_attention_context(backend):
    """Versioned peak-only SDPA policy, including FP32 evaluation fastpaths.

    Autograd saves the implementation selected during the forward operation;
    ordinary backward needs no second context. No checkpoint recomputation is
    used by these optical peak encoders. Restore all caller settings, also on
    an exception or when nested inside another attention context.
    """
    if backend == "legacy_v1":
        yield
        return
    if backend != "math_sdpa_v1":
        raise ValueError(f"Unknown optical peak attention backend: {backend}")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    fastpath = torch.backends.mha.get_fastpath_enabled()
    reduced = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    try:
        # The fused no-grad Transformer/MHA paths bypass SDPA selection.
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(reduced)
        torch.backends.mha.set_fastpath_enabled(fastpath)


@dataclass(frozen=True)
class OpticalModelConfig:
    """Strict model-only settings; data transforms and vocabulary are external.

    ``peak_features`` inputs concatenate K positions followed by K intensities.
    Positions must already be divided by their physical upper bound (4000 for
    IR and 15 for UV). Zero intensity denotes a padded, absent peak. Continuous
    inputs retain their fixed spectral-axis order. ``ir_uv`` requires an exact
    ``{'ir': ..., 'uv': ...}`` feature-count mapping; input kinds may use the
    same kind for both spectra or an exact per-spectrum mapping.
    """

    task: str
    modality: str
    spectrum_bins: int | dict[str, int]
    spectrum_input_kind: str | dict[str, str] = "continuous"
    width: int = 512
    spectrum_tokens: int = 64
    spectrum_layers: int = 4
    spectrum_heads: int = 8
    decoder_layers: int = 4
    decoder_heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.1
    head_hidden: int = 512
    output_activation: str = "softplus"
    spectrum_normalization: str = "none"
    vocab_size: int = 0
    pad_token_id: int = 0
    max_sequence_length: int = 256
    use_cross_memory: bool = True
    cross_layers: int = 4
    cross_heads: int = 8
    peak_attention_backend: str = "legacy_v1"

    @classmethod
    def from_mapping(cls, value):
        if isinstance(value, cls):
            value = asdict(value)
        if not isinstance(value, Mapping):
            raise TypeError("Optical model configuration must be a mapping")
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown optical model settings: {sorted(unknown)}")
        config = cls(**copy.deepcopy(dict(value)))
        config.validate()
        return config

    @property
    def spectra(self):
        return ("ir", "uv") if self.modality == "ir_uv" else (self.modality,)

    def bins(self, name):
        return self.spectrum_bins[name] if isinstance(self.spectrum_bins, dict) else self.spectrum_bins

    def input_kind(self, name):
        return (self.spectrum_input_kind[name] if isinstance(self.spectrum_input_kind, dict)
                else self.spectrum_input_kind)

    def to_dict(self):
        value = asdict(self)
        # Preserve the exact historical model-config/metadata representation.
        if value["peak_attention_backend"] == "legacy_v1":
            value.pop("peak_attention_backend")
        return value

    def validate(self):
        if self.peak_attention_backend not in {"legacy_v1", "math_sdpa_v1"}:
            raise ValueError("Unknown optical peak attention backend")
        if self.peak_attention_backend != "legacy_v1" and (
                self.task != "spectrum_to_smiles" or self.modality not in {"uv", "ir_uv"}):
            raise ValueError("Optical math attention is restricted to reverse UV/IR+UV peak encoders")
        if self.peak_attention_backend != "legacy_v1" and any(
                self.input_kind(name) != "peak_features" for name in self.spectra):
            raise ValueError("Math peak attention requires peak_features for every input spectrum")
        if self.task not in {"molecule_to_spectrum", "spectrum_to_smiles"}:
            raise ValueError("Unknown optical downstream task")
        if self.modality not in {"raman", "uv", "ir_uv"}:
            raise ValueError("Optical modality must be raman, uv or ir_uv")
        if self.task == "molecule_to_spectrum" and self.modality == "ir_uv":
            raise ValueError("Forward optical models predict one declared target spectrum")
        for name in ("width", "spectrum_tokens", "spectrum_layers", "spectrum_heads",
                     "decoder_layers", "decoder_heads", "ffn_dim", "head_hidden",
                     "max_sequence_length", "cross_layers", "cross_heads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % 2 or any(self.width % h for h in
                                 (self.spectrum_heads, self.decoder_heads, self.cross_heads)):
            raise ValueError("Model width must be even and divisible by every attention head count")
        if self.task == "molecule_to_spectrum" and self.width != 512:
            raise ValueError("Native Uni-Mol optical generation requires width=512")
        if type(self.dropout) not in {int, float} or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and lie in [0, 1)")
        if type(self.use_cross_memory) is not bool:
            raise ValueError("use_cross_memory must be a boolean")
        if self.output_activation not in {"softplus", "relu", "identity"}:
            raise ValueError("Unknown spectrum head output activation")
        if self.spectrum_normalization not in {"none", "max", "minmax"}:
            raise ValueError("Unknown continuous spectrum normalization")
        for name, value in (("spectrum_bins", self.spectrum_bins),
                            ("spectrum_input_kind", self.spectrum_input_kind)):
            if isinstance(value, dict) and set(value) != set(self.spectra):
                raise ValueError(f"{name} must contain exactly {self.spectra}")
        if self.modality == "ir_uv" and not isinstance(self.spectrum_bins, dict):
            raise ValueError("ir_uv requires separate IR/UV feature counts")
        for name in self.spectra:
            count, kind = self.bins(name), self.input_kind(name)
            if type(count) is not int or count < 2:
                raise ValueError(f"Invalid spectral feature count for {name}")
            if kind not in {"continuous", "peak_features"}:
                raise ValueError(f"Unknown spectral input kind for {name}")
            if kind == "peak_features" and count % 2:
                raise ValueError("Peak feature vectors need K positions followed by K intensities")
            if (self.task == "spectrum_to_smiles" and kind != "peak_features"
                    and (name, count) in {("uv", 10), ("ir", 82)}):
                raise ValueError("The declared IR/UV position-intensity vectors require peak_features tokenization")
        if self.task == "spectrum_to_smiles":
            if type(self.vocab_size) is not int or self.vocab_size < 4:
                raise ValueError("SMILES decoder requires a vocabulary with at least four tokens")
            if type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < self.vocab_size:
                raise ValueError("Invalid SMILES padding token ID")


class OpticalEncoding(NamedTuple):
    """Encoder plugin contract: batch-first local tokens, validity and global."""

    tokens: torch.Tensor
    valid: torch.Tensor
    global_latent: torch.Tensor


def _transformer(width, heads, layers, dropout, ffn_dim):
    layer = nn.TransformerEncoderLayer(width, heads, ffn_dim, dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                 enable_nested_tensor=False)


def _positions(length, width, reference):
    p = torch.arange(length, device=reference.device, dtype=torch.float32)[:, None]
    f = torch.exp(torch.arange(0, width, 2, device=reference.device, dtype=torch.float32)
                  * (-math.log(10000.0) / width))
    value = torch.empty(length, width, device=reference.device, dtype=torch.float32)
    value[:, 0::2], value[:, 1::2] = torch.sin(p * f), torch.cos(p * f)
    return value.to(reference.dtype)


def _spectral_values(value, features):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError("Optical inputs must be floating-point spectrum tensors")
    if value.ndim == 3 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] != features:
        raise ValueError(f"Expected nonempty [batch, {features}] optical inputs")
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite optical inputs")
    return value


class OpticalSpectrumEncoder(nn.Module):
    """New continuous-axis CNN or peak-pair MLP, followed by self-attention."""

    def __init__(self, name, config):
        super().__init__()
        self.name, self.config = name, config
        self.features, self.kind = config.bins(name), config.input_kind(name)
        width = config.width
        if self.kind == "continuous":
            self.tokenizer = nn.Sequential(
                nn.Conv1d(1, width // 2, 9, stride=4, padding=4), nn.GELU(),
                nn.Conv1d(width // 2, width, 7, stride=4, padding=3), nn.GELU())
        else:
            self.tokenizer = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
            self.peak_rank_embedding = nn.Parameter(torch.randn(1, self.features // 2, width) * .02)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.blocks = _transformer(width, config.spectrum_heads, config.spectrum_layers,
                                   config.dropout, config.ffn_dim)
        self.global_project = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, values):
        values = _spectral_values(values, self.features)
        if self.kind == "continuous":
            x = values
            if self.config.spectrum_normalization == "max":
                x = x / x.abs().amax(1, keepdim=True).clamp_min(1e-8)
            elif self.config.spectrum_normalization == "minmax":
                low = x.amin(1, keepdim=True)
                x = (x - low) / (x.amax(1, keepdim=True) - low).clamp_min(1e-8)
            x = self.tokenizer(x[:, None])
            count = min(self.config.spectrum_tokens, x.shape[-1])
            x = F.adaptive_avg_pool1d(x, count).transpose(1, 2)
            x = x + _positions(count, self.config.width, x)
            valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        else:
            positions, intensities = values.chunk(2, dim=1)
            if (positions < 0).any() or (positions > 1).any() or (intensities < 0).any():
                raise ValueError("Peak positions must be scaled to [0,1] and intensities nonnegative")
            valid = intensities > 0
            if not valid.any(1).all():
                raise ValueError("Every peak-feature observation needs at least one positive-intensity peak")
            pairs = torch.stack((positions, intensities), dim=-1).masked_fill(~valid[..., None], 0)
            x = self.tokenizer(pairs) + self.peak_rank_embedding
        x = torch.cat((self.cls.expand(len(values), -1, -1), x), dim=1)
        backend = self.config.peak_attention_backend if self.kind == "peak_features" else "legacy_v1"
        with peak_attention_context(backend):
            x = self.blocks(x, src_key_padding_mask=~F.pad(valid, (1, 0), value=True))
        return OpticalEncoding(x[:, 1:].masked_fill(~valid[..., None], 0), valid,
                               self.global_project(x[:, 0]))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_source_contract(value):
    """Explicit periodic-source binding; omitted contracts keep best8257 pinned."""
    if value is None:
        return None
    keys = {"kind", "updates", "checkpoint_sha256", "config_sha256", "data_sha256"}
    if (not isinstance(value, Mapping) or set(value) != keys
            or value["kind"] != "audited_six_modal_periodic_v1"
            or type(value["updates"]) is not int or value["updates"] <= 0):
        raise ValueError("Invalid audited optical pretraining source contract")
    for name in ("checkpoint_sha256", "config_sha256", "data_sha256"):
        digest = value[name]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid optical pretraining source SHA256")
    return copy.deepcopy(dict(value))


def _verified_source(checkpoint, expected_sha256, source_contract=None):
    contract = _validated_source_contract(source_contract)
    if contract is None and expected_sha256 != SOURCE_SHA256:
        raise ValueError("This optical transfer version is pinned to the selected best8257 SHA256")
    if contract is not None and expected_sha256 != contract["checkpoint_sha256"]:
        raise ValueError("Optical checkpoint and audited source contract differ")
    path = Path(checkpoint).expanduser().resolve(strict=True)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"Optical pretraining SHA256 mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("format") != "dual_jepa_v1":
        raise ValueError("Optical transfer requires a first-version dual JEPA checkpoint")
    state, model = payload["model"], payload["config"]["model"]
    expected_updates = SOURCE_UPDATES if contract is None else contract["updates"]
    update = state.get("updates")
    if not isinstance(update, torch.Tensor) or update.numel() != 1 or int(update) != expected_updates:
        raise ValueError("Optical transfer successful-update count differs")
    if contract is not None:
        config_sha = hashlib.sha256(json.dumps(payload["config"], sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
        if config_sha != contract["config_sha256"] or payload.get("data_sha256") != contract["data_sha256"]:
            raise ValueError("Optical source configuration/data lineage differs")
    if tuple(model["modalities"]) != _SOURCE_MODALITIES:
        raise ValueError("Optical transfer source modality provenance differs")
    if model["modalities"]["molecule"] != _MOLECULE_SPEC:
        raise ValueError("Optical transfer source molecule inputs differ")
    if model["encoder_configs"]["molecule"] != _UNIMOL_SETTINGS:
        raise ValueError("Optical transfer source Uni-Mol architecture differs")
    if model.get("generation") or payload.get("bounded_execution_check", False):
        raise ValueError("Optical source must be formal pretraining without downstream heads")
    provenance = dict(checkpoint=str(path), checkpoint_sha256=actual, successful_updates=expected_updates,
                      pretraining_modalities=list(_SOURCE_MODALITIES),
                      pretraining_data_sha256=payload.get("data_sha256"),
                      source_initialization=copy.deepcopy(payload.get("initialization", {})),
                      selection="fixed internal monitor-best; not optical downstream performance")
    if contract is not None:
        provenance.update(pretraining_source_contract=contract,
                          selection="prespecified periodic pretraining step; downstream validation selects fine-tuning epoch")
    return state, model, provenance


def _selected_state(state, prefix, module, *, omitted_prefixes=()):
    selected = {key[len(prefix):]: value for key, value in state.items()
                if key.startswith(prefix)
                and not key[len(prefix):].startswith(omitted_prefixes)}
    expected = module.state_dict()
    if set(selected) != set(expected):
        missing, extra = set(expected) - set(selected), set(selected) - set(expected)
        raise ValueError(f"Optical transfer state differs for {prefix}: missing={sorted(missing)}, extra={sorted(extra)}")
    for key, value in selected.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid optical transfer tensor: {prefix}{key}")
    return selected


class _OpticalTask(nn.Module):
    def _setup(self, config, seed, task):
        self.architecture = OpticalModelConfig.from_mapping(config)
        if self.architecture.task != task:
            raise ValueError(f"Expected task={task}")
        if type(seed) is not int or not 0 <= seed < 2 ** 63:
            raise ValueError("Model initialization seed must be an integer in [0, 2**63)")
        self.config, self.seed = self.architecture.to_dict(), seed
        self.initialization = dict(kind="random_same_architecture", seed=seed, transferred_tensors=[])
        self.jepa_source_contract = None
        self.plugin_provenance = {}

    @property
    def transfer_provenance(self):
        return copy.deepcopy(self.initialization)

    def provenance(self):
        return dict(format=FORMAT, config=copy.deepcopy(self.config), seed=self.seed,
                    initialization=copy.deepcopy(self.initialization),
                    encoder_plugins=copy.deepcopy(self.plugin_provenance),
                    query_inputs=("molecule tokens, positions and valid mask" if
                                  self.architecture.task == "molecule_to_spectrum" else
                                  list(self.architecture.spectra)),
                    jepa_pretrained_optical_input_encoders=False,
                    optical_encoder_initialization={name: copy.deepcopy(self.plugin_provenance.get(
                        name, {"kind": "new_random_optical_input_encoder"}))
                        for name in self.architecture.spectra}
                        if self.architecture.task == "spectrum_to_smiles" else {},
                    target_smiles_in_query_encoder=False)

    def checkpoint_metadata(self):
        """Store alongside ``state_dict``; restoring never rereads pretraining."""
        return self.provenance()

    def restore_checkpoint_metadata(self, metadata):
        if not isinstance(metadata, Mapping) or metadata.get("format") != FORMAT:
            raise ValueError("Invalid optical checkpoint metadata")
        if metadata.get("config") != self.config or metadata.get("seed") != self.seed:
            raise ValueError("Optical checkpoint architecture/initialization seed differs")
        if metadata.get("encoder_plugins", {}) != self.plugin_provenance:
            raise ValueError("Optical checkpoint encoder plugins differ")
        initialization = metadata.get("initialization")
        allowed = {"random_same_architecture", "jepa_native_online_unimol" if
                   self.architecture.task == "molecule_to_spectrum" else
                   "jepa_cross_memory_new_optical_encoders"}
        if (not isinstance(initialization, dict) or initialization.get("kind") not in allowed
                or initialization.get("seed") != self.seed):
            raise ValueError("Optical checkpoint lacks initialization provenance")
        if initialization.get("kind") != "random_same_architecture":
            contract = self.jepa_source_contract
            if contract is None:
                if (initialization.get("checkpoint_sha256") != SOURCE_SHA256
                        or initialization.get("successful_updates") != SOURCE_UPDATES
                        or initialization.get("pretraining_source_contract") is not None):
                    raise ValueError("Optical checkpoint pretraining source differs")
            elif (initialization.get("checkpoint_sha256") != contract["checkpoint_sha256"]
                  or initialization.get("successful_updates") != contract["updates"]
                  or initialization.get("pretraining_data_sha256") != contract["data_sha256"]
                  or initialization.get("pretraining_source_contract") != contract):
                raise ValueError("Optical checkpoint audited pretraining source differs")
        self.initialization = copy.deepcopy(initialization)


class MoleculeToOptical(_OpticalTask):
    """Native Uni-Mol CLS directly predicts one optical spectrum/feature vector."""

    def __init__(self, config, seed=42):
        super().__init__()
        self._setup(config, seed, "molecule_to_spectrum")
        cfg = self.architecture
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            settings = {key: value for key, value in _UNIMOL_SETTINGS.items() if key != "global_adapter"}
            self.molecule = UniMolEncoder(cfg.width, settings)
            self.spectrum_head = nn.Sequential(nn.Linear(cfg.width, cfg.head_hidden), nn.GELU(),
                                                nn.Dropout(cfg.dropout),
                                                nn.Linear(cfg.head_hidden, cfg.bins(cfg.modality)))

    def forward(self, molecule_inputs):
        if not isinstance(molecule_inputs, Mapping) or set(molecule_inputs) != {"tokens", "positions", "valid"}:
            raise ValueError("Forward optical generation accepts only molecule tokens/positions/valid")
        latent = self.molecule(molecule_inputs, native_only=True).native_global_latent
        result = self.spectrum_head(latent)
        activation = self.architecture.output_activation
        if activation == "softplus":
            result = F.softplus(result)
        elif activation == "relu":
            result = F.relu(result)
        return result[:, None]

    def initialize_from_pretraining(self, checkpoint=SOURCE_CHECKPOINT, *, expected_sha256=SOURCE_SHA256):
        if self.initialization["kind"] != "random_same_architecture":
            raise ValueError("Optical model has already received pretrained initialization")
        state, _, provenance = _verified_source(checkpoint, expected_sha256, self.jepa_source_contract)
        selected = _selected_state(state, "online.molecule.", self.molecule,
                                   omitted_prefixes=("global_adapter.",))
        self.molecule.load_state_dict(selected, strict=True)
        self.initialization = dict(provenance, kind="jepa_native_online_unimol", seed=self.seed,
                                   transferred_tensors=["online.molecule." + key for key in sorted(selected)],
                                   omitted_source_modules=["global_adapter", "cross", "spectral_encoders", "EMA", "A", "B"],
                                   new_modules=["spectrum_head"], molecule_input_spec=copy.deepcopy(_MOLECULE_SPEC))
        return copy.deepcopy(self.initialization)


class OpticalToSmiles(_OpticalTask):
    """Spectrum-only query encoder plus teacher-forced autoregressive decoder.

    Encoder plugins replace individual spectrum encoders and must return
    ``OpticalEncoding`` (or an object with the same named attributes). They are
    installed after deterministic default construction so they cannot change
    decoder/new-head initialization. Plugins never receive SMILES or structures.
    """

    def __init__(self, config, seed=42, *, encoder_plugins=None, plugin_provenance=None):
        super().__init__()
        self._setup(config, seed, "spectrum_to_smiles")
        cfg = self.architecture
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.spectrum_encoders = nn.ModuleDict({name: OpticalSpectrumEncoder(name, cfg) for name in cfg.spectra})
            self.spectrum_embedding = nn.ParameterDict({
                name: nn.Parameter(torch.randn(1, 1, cfg.width) * .02) for name in cfg.spectra})
            if cfg.use_cross_memory:
                self.cross = _transformer(cfg.width, cfg.cross_heads, cfg.cross_layers, cfg.dropout, cfg.ffn_dim)
                self.cross_cls = nn.Parameter(torch.randn(1, 1, cfg.width) * .02)
                self.molecule_hidden = nn.Parameter(torch.randn(1, 1, cfg.width) * .02)
                self.molecule_embedding = nn.Parameter(torch.randn(1, 1, cfg.width) * .02)
            self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width, padding_idx=cfg.pad_token_id)
            self.decoder_dropout = nn.Dropout(cfg.dropout)
            decoder_layer = nn.TransformerDecoderLayer(cfg.width, cfg.decoder_heads, cfg.ffn_dim,
                                                        cfg.dropout, activation="gelu", batch_first=True,
                                                        norm_first=True)
            self.decoder = nn.TransformerDecoder(decoder_layer, cfg.decoder_layers, norm=nn.LayerNorm(cfg.width))
            self.smiles_head = nn.Linear(cfg.width, cfg.vocab_size)
        encoder_plugins = {} if encoder_plugins is None else encoder_plugins
        plugin_provenance = {} if plugin_provenance is None else plugin_provenance
        if encoder_plugins and cfg.peak_attention_backend != "legacy_v1":
            raise ValueError("Math peak attention policy requires the stock optical peak encoders")
        if (not isinstance(encoder_plugins, Mapping) or not isinstance(plugin_provenance, Mapping)
                or set(encoder_plugins) - set(cfg.spectra) or set(plugin_provenance) != set(encoder_plugins)):
            raise ValueError("Encoder plugin modules and provenance must name the same declared spectra")
        for name, module in encoder_plugins.items():
            if not isinstance(module, nn.Module) or not isinstance(plugin_provenance[name], Mapping):
                raise TypeError("Encoder plugins require torch modules and explicit provenance mappings")
            self.spectrum_encoders[name] = module
        self.plugin_provenance = copy.deepcopy(dict(plugin_provenance))

    def _inputs(self, spectra):
        names = self.architecture.spectra
        if isinstance(spectra, torch.Tensor) and len(names) == 1:
            spectra = {names[0]: spectra}
        if not isinstance(spectra, Mapping) or set(spectra) != set(names):
            raise ValueError(f"Query encoder accepts exactly optical spectrum tensors {names}")
        values = {name: _spectral_values(spectra[name], self.architecture.bins(name)) for name in names}
        first = values[names[0]]
        if any(value.shape[0] != first.shape[0] or value.device != first.device for value in values.values()):
            raise ValueError("All query spectra must share batch size and device")
        return values

    def encode_spectrum(self, spectra):
        """Return ``(memory[B,S,D], memory_padding_mask[B,S])`` for beam decoding."""
        values, cfg = self._inputs(spectra), self.architecture
        local, valid, globals_ = [], [], []
        for name in cfg.spectra:
            encoded = self.spectrum_encoders[name](values[name])
            tokens, exists, global_ = encoded.tokens, encoded.valid, encoded.global_latent
            if (tokens.ndim != 3 or tokens.shape[0] != len(values[name]) or tokens.shape[2] != cfg.width
                    or exists.shape != tokens.shape[:2] or exists.dtype != torch.bool
                    or global_.shape != (len(values[name]), cfg.width)
                    or tokens.device != values[name].device or exists.device != tokens.device
                    or global_.device != tokens.device or not exists.any(1).all()
                    or not torch.isfinite(tokens).all() or not torch.isfinite(global_).all()):
                raise ValueError(f"Invalid optical encoder plugin output for {name}")
            local.append(tokens + self.spectrum_embedding[name])
            valid.append(exists)
            globals_.append(global_[:, None] + self.spectrum_embedding[name])
        if cfg.use_cross_memory:
            batch = len(next(iter(values.values())))
            context = torch.cat([self.cross_cls.expand(batch, -1, -1),
                                 (self.molecule_hidden + self.molecule_embedding).expand(batch, -1, -1),
                                 *globals_], dim=1)
            context = self.cross(context)
            local.insert(0, context)
            valid.insert(0, torch.ones(context.shape[:2], device=context.device, dtype=torch.bool))
        return torch.cat(local, dim=1), ~torch.cat(valid, dim=1)

    def decode_tokens(self, memory, decoder_input_ids, *, memory_padding_mask=None, decoder_padding_mask=None):
        """Decode BOS-prefixed tokens; the trainer supplies the shifted targets."""
        cfg = self.architecture
        ids = decoder_input_ids
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.dtype != torch.long:
            raise ValueError("SMILES decoder inputs must be batch-first int64 token IDs")
        if (not isinstance(memory, torch.Tensor) or memory.ndim != 3 or memory.shape[0] != ids.shape[0]
                or memory.shape[1] < 1 or memory.shape[2] != cfg.width or memory.device != ids.device
                or not torch.isfinite(memory).all()):
            raise ValueError("Invalid batch-first optical decoder memory")
        if not 0 < ids.shape[1] <= cfg.max_sequence_length or ids.shape[0] < 1:
            raise ValueError("SMILES sequence length exceeds its explicit model context")
        if (ids < 0).any() or (ids >= cfg.vocab_size).any():
            raise ValueError("SMILES token ID is outside the model vocabulary")
        padding = ids.eq(cfg.pad_token_id)
        if padding[:, 0].any() or (padding[:, :-1] & ~padding[:, 1:]).any():
            raise ValueError("SMILES decoder inputs require a real first token and right padding")
        if decoder_padding_mask is not None:
            if (not isinstance(decoder_padding_mask, torch.Tensor) or decoder_padding_mask.dtype != torch.bool
                    or decoder_padding_mask.shape != ids.shape or decoder_padding_mask.device != ids.device
                    or not torch.equal(decoder_padding_mask, padding)):
                raise ValueError("SMILES decoder padding mask differs from padding token IDs")
        if memory_padding_mask is not None:
            if (not isinstance(memory_padding_mask, torch.Tensor) or memory_padding_mask.dtype != torch.bool
                    or memory_padding_mask.shape != memory.shape[:2] or memory_padding_mask.device != memory.device
                    or memory_padding_mask.all(1).any()):
                raise ValueError("Invalid optical memory padding mask")
        x = self.token_embedding(ids) * math.sqrt(cfg.width)
        x = self.decoder_dropout(x + _positions(ids.shape[1], cfg.width, x))
        causal = torch.ones(ids.shape[1], ids.shape[1], device=ids.device, dtype=torch.bool).triu(1)
        x = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=padding,
                         memory_key_padding_mask=memory_padding_mask)
        return self.smiles_head(x)

    def forward(self, spectra, decoder_input_ids, decoder_padding_mask=None):
        memory, padding = self.encode_spectrum(spectra)
        return self.decode_tokens(memory, decoder_input_ids, memory_padding_mask=padding,
                                  decoder_padding_mask=decoder_padding_mask)

    def initialize_from_pretraining(self, checkpoint=SOURCE_CHECKPOINT, *, expected_sha256=SOURCE_SHA256):
        if self.initialization["kind"] != "random_same_architecture":
            raise ValueError("Optical model has already received pretrained initialization")
        cfg = self.architecture
        if not cfg.use_cross_memory:
            raise ValueError("Reverse JEPA transfer requires its explicit cross-memory path")
        state, model, provenance = _verified_source(checkpoint, expected_sha256, self.jepa_source_contract)
        source_cross = dict(width=model.get("latent", 512), heads=model.get("heads", 8),
                            layers=model.get("cross_layers", 4), dropout=model.get("dropout", .1),
                            ffn_dim=4 * model.get("latent", 512))
        requested = dict(width=cfg.width, heads=cfg.cross_heads, layers=cfg.cross_layers,
                         dropout=cfg.dropout, ffn_dim=cfg.ffn_dim)
        if source_cross != requested:
            raise ValueError("Optical cross-memory architecture differs from selected pretraining")
        selected = _selected_state(state, "cross.", self.cross)
        names = tuple(model["modalities"])
        index = names.index("molecule")
        copies = [(self.cross_cls, state["cross_cls"], "cross_cls"),
                  (self.molecule_hidden, state["hidden_embedding"][index:index + 1, None], "hidden_embedding[molecule]"),
                  (self.molecule_embedding, state["modality_embedding"][index:index + 1, None], "modality_embedding[molecule]")]
        # IR remains an IR token, but a peak-feature encoder never loads the
        # source continuous SECS IR CNN. Raman/UV tokens have no source rows.
        for name in cfg.spectra:
            if name in names:
                j = names.index(name)
                copies.append((self.spectrum_embedding[name], state["modality_embedding"][j:j + 1, None],
                               f"modality_embedding[{name}]"))
        for destination, source, name in copies:
            if source.shape != destination.shape or source.dtype != destination.dtype or not torch.isfinite(source).all():
                raise ValueError(f"Invalid optical context token transfer: {name}")
        # Validate everything before mutating any downstream parameter.
        self.cross.load_state_dict(selected, strict=True)
        with torch.no_grad():
            for destination, source, _ in copies:
                destination.copy_(source)
        self.initialization = dict(provenance, kind="jepa_cross_memory_new_optical_encoders", seed=self.seed,
                                   transferred_tensors=["cross." + key for key in sorted(selected)] +
                                                       [name for _, _, name in copies],
                                   new_modules=["spectrum_encoders", "token_embedding", "decoder", "smiles_head"],
                                   random_optical_modality_embeddings=[name for name in cfg.spectra if name not in names],
                                   pretrained_optical_input_encoders=False,
                                   molecule_input_in_query=False, formula_input_in_query=False,
                                   omitted_source_modules=["online", "EMA", "A", "cross_out", "retrieval_head"])
        return copy.deepcopy(self.initialization)


def create_optical_model(config, *, seed=42, initialization="random", checkpoint=None,
                         expected_sha256=SOURCE_SHA256, encoder_plugins=None, plugin_provenance=None,
                         source_contract=None):
    """Factory for architecture-matched random and selected-JEPA comparisons."""
    cfg = OpticalModelConfig.from_mapping(config)
    if initialization not in {"random", "jepa"}:
        raise ValueError("Optical initialization must be random or jepa")
    if initialization == "random" and checkpoint is not None:
        raise ValueError("Random optical controls cannot receive a pretraining checkpoint")
    if cfg.task == "molecule_to_spectrum":
        if encoder_plugins is not None or plugin_provenance is not None:
            raise ValueError("Spectrum encoder plugins apply only to reverse optical models")
        model = MoleculeToOptical(cfg, seed=seed)
    else:
        model = OpticalToSmiles(cfg, seed=seed, encoder_plugins=encoder_plugins,
                                plugin_provenance=plugin_provenance)
    model.jepa_source_contract = _validated_source_contract(source_contract)
    if initialization == "jepa":
        model.initialize_from_pretraining(checkpoint or SOURCE_CHECKPOINT, expected_sha256=expected_sha256)
    return model
