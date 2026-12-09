from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from .extensions import PeakEncoder, PaiNNEncoder, SpectrumDecoder, STRUCTURES, CONDITION_DIM
from .paper_encoders import DreaMSPeakEncoder
from .secs_encoders import SECSEncoder
from .massformer_head import make_spectrum_decoder

from spect_vae.dual_jepa.graph import (
    MolecularGraphEncoderConfig, MolecularGraphTransformerEncoder,
)


@dataclass
class Encoding:
    tokens: torch.Tensor
    valid: torch.Tensor
    global_latent: torch.Tensor
    native_global_latent: torch.Tensor | None = None


def transformer(width, heads, layers, dropout):
    layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                 enable_nested_tensor=False)


def position(n, d, device, dtype):
    pos = torch.arange(n, device=device).float()[:, None]
    freq = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000) / d))
    out = torch.zeros(n, d, device=device)
    out[:, 0::2], out[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return out.to(dtype)


def encoder_settings(config, name):
    """Resolve architecture separately from indexed raw modality definitions."""
    defaults = dict(width=config.get("width", 256), heads=config.get("heads", 8),
                    layers=config.get("layers", 4), dropout=config.get("dropout", .1))
    defaults["kind"] = {"molecule": "graph", "ms": "peaks", "geometry": "painn"}.get(name, "spectrum")
    overrides = config.get("encoder_configs", {}).get(name, {})
    kind = overrides.get("kind", defaults["kind"])
    if kind == "dreams_pretrained_v1":
        defaults.update(width=1024, heads=8, layers=7, dropout=0.1)
    allowed = set(defaults)
    if name == "molecule" or (name == "ms" and kind in {"dreams", "dreams_pretrained_v1"}):
        allowed.add("ffn_dim")
    if kind == "dreams":
        allowed.update(["fourier_dim", "peak_dim", "fourier_hidden", "fourier_depth",
                        "fourier_minimum", "fourier_maximum", "fourier_bias_mode"])
    if kind == "dreams_pretrained_v1":
        allowed.update(["fourier_dim", "peak_dim", "fourier_hidden", "fourier_depth",
                        "fourier_minimum", "fourier_maximum", "native_max_peaks",
                        "precursor_intensity", "unknown_precursor", "precision_policy"])
    if kind in {"unimol_v1", "dreams_pretrained_v1"}:
        allowed.add("global_adapter")
    if kind.startswith("secs_"):
        allowed.add("native_latent")
        allowed.add("activation_checkpointing")
        allowed.update({"secs_ir": ["ir_channels", "ir_hidden"],
                        "secs_c_nmr": ["input_bins"],
                        "secs_h_nmr": ["channels", "blocks"],
                        "secs_hsqc": ["channels", "blocks"]}.get(kind, []))
    if kind == "detanet":
        allowed.update(["max_degree", "radial", "cutoff", "max_atomic_number"])
    if set(overrides) - allowed:
        raise ValueError(f"Unknown encoder settings for {name}: {sorted(set(overrides) - allowed)}")
    defaults.update(overrides)
    expected = {"molecule": {"graph", "unimol_v1"}, "ms": {"peaks", "dreams", "dreams_pretrained_v1"}, "geometry": {"painn", "detanet"},
                "ir": {"spectrum", "secs_ir"}, "h_nmr": {"spectrum", "secs_h_nmr"},
                "c_nmr": {"spectrum", "secs_c_nmr"}, "hsqc": {"spectrum", "secs_hsqc"}}.get(name, {"spectrum"})
    if kind not in expected:
        raise ValueError(f"Unsupported encoder kind {kind} for {name}")
    width, heads = defaults["width"], defaults["heads"]
    if any(type(defaults[key]) is not int or defaults[key] < 1 for key in ["width", "heads", "layers"]):
        raise ValueError(f"Encoder dimensions/layers must be positive integers: {name}")
    if ((not kind.startswith("secs_") and width % 4) or width % heads
            or not 0 <= defaults["dropout"] < 1):
        raise ValueError(f"Invalid width, heads or dropout for {name}")
    if "ffn_dim" in allowed:
        defaults.setdefault("ffn_dim", 4 * width)
        if type(defaults["ffn_dim"]) is not int or defaults["ffn_dim"] < 1:
            raise ValueError(f"Invalid FFN width for {name}")
    if kind == "dreams":
        for key, value in dict(fourier_dim=980, peak_dim=44, fourier_hidden=512,
                               fourier_depth=5, fourier_minimum=1e-4, fourier_maximum=1000.,
                               fourier_bias_mode="legacy_sum").items():
            defaults.setdefault(key, value)
        if defaults["fourier_bias_mode"] not in ("legacy_sum", "mean_v1"):
            raise ValueError("DreaMS fourier_bias_mode must be legacy_sum or mean_v1")
    if kind == "dreams_pretrained_v1":
        for key, value in dict(fourier_dim=980, peak_dim=44, fourier_hidden=512,
                               fourier_depth=5, fourier_minimum=1e-4, fourier_maximum=1000.,
                               native_max_peaks=60, precursor_intensity=1.1,
                               unknown_precursor="mask_token_v1").items():
            defaults.setdefault(key, value)
    if kind.startswith("secs_"):
        if type(defaults.get("activation_checkpointing", False)) is not bool:
            raise ValueError("SECS activation_checkpointing must be boolean")
        reference = {
            "secs_ir": dict(ir_channels=[45, 45, 90, 90], ir_hidden=512, native_latent=512),
            "secs_c_nmr": dict(input_bins=512, native_latent=256),
            "secs_h_nmr": dict(channels=[128, 256, 512, 1024, 2048], blocks=[6, 12, 18, 9], native_latent=1024),
            "secs_hsqc": dict(channels=[96, 192, 384, 768, 1536], blocks=[3, 5, 7, 10], native_latent=1024),
        }[kind]
        for key, value in reference.items():
            defaults.setdefault(key, value)
        for key in ["native_latent", "ir_hidden", "input_bins"]:
            if key in defaults and (type(defaults[key]) is not int or defaults[key] < 1):
                raise ValueError(f"Invalid SECS dimension {key}: {name}")
        for key in ["channels", "blocks", "ir_channels"]:
            if key in defaults and (not isinstance(defaults[key], (list, tuple)) or
                                   not defaults[key] or any(type(v) is not int or v < 1 for v in defaults[key])):
                raise ValueError(f"Invalid SECS stage specification {key}: {name}")
        if kind == "secs_ir" and (len(defaults["ir_channels"]) != 4 or width != defaults["ir_channels"][-1]):
            raise ValueError("SECS IR token width must equal the last of four convolution channels")
        if kind in {"secs_h_nmr", "secs_hsqc"}:
            if (len(defaults["channels"]) != len(defaults["blocks"]) + 1 or
                    width != defaults["channels"][-1] or any(c % 4 for c in defaults["channels"])):
                raise ValueError(f"Invalid SECS bottleneck channels/blocks: {name}")
            if defaults["dropout"] >= .5:
                raise ValueError("SECS head doubles dropout, which must be below .5")
        if kind == "secs_c_nmr":
            bins = defaults["input_bins"]
            tokens = min(config["modalities"][name].get("tokens", 128), bins)
            if bins % tokens:
                raise ValueError("SECS C-NMR physical token count must divide MLP bins")
        depth = (sum(defaults["blocks"]) if "blocks" in defaults else
                 4 if kind == "secs_ir" else 2)
        if "layers" in overrides and defaults["layers"] != depth:
            raise ValueError(f"SECS layers must match actual convolution/MLP/block count {depth}: {name}")
        defaults["layers"] = depth
    if kind == "detanet":
        for key, value in dict(max_degree=3, radial=32, cutoff=5., max_atomic_number=9).items():
            defaults.setdefault(key, value)
    return defaults


class GraphEncoder(MolecularGraphTransformerEncoder):
    """Topology remains visible; all masked-atom attributes and incident bond types are hidden."""

    def __init__(self, width, latent, layers, heads, dropout, ffn_dim=None):
        super().__init__(MolecularGraphEncoderConfig(
            d_model=width, z_dim=latent, num_layers=layers, num_heads=heads,
            dim_feedforward=4 * width if ffn_dim is None else ffn_dim, dropout=dropout))
        self.mask_atom = nn.Parameter(torch.randn(width) * .02)
        self.mask_bond_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, data, local_mask=None, perturb=None):
        atoms, bonds, distances, valid = (data[k] for k in ("atoms", "bonds", "distances", "valid"))
        mask = torch.zeros_like(valid) if local_mask is None else local_mask & valid
        safe_atoms = atoms.masked_fill(mask[..., None], 0)
        x = sum(emb(safe_atoms[..., i]) for i, emb in enumerate(self.atom_embeddings))
        if perturb is not None:
            if local_mask is not None or perturb.shape != x.shape:
                raise ValueError("FLAG requires clean atom embeddings and matching perturbation shape")
            # Like MassFormer, perturb atom features before input normalization;
            # exclude padding and the graph token. Only downstream passes this.
            x = x + perturb * valid[..., None]
        x = self.input_norm(torch.where(mask[..., None], self.mask_atom, x))
        x = torch.cat([self.graph_token.expand(len(x), -1, -1), x], 1)
        incident = mask[:, :, None] | mask[:, None, :]
        b = self.bond_bias(bonds.masked_fill(incident, 0).clamp(0, 5))
        b = torch.where(incident[..., None], self.mask_bond_bias, b)
        pair = self.distance_bias(distances.clamp(0, self.config.max_distance + 1)) + b
        pair = F.pad(pair, (0, 0, 1, 0, 1, 0))
        node_valid = F.pad(valid, (1, 0), value=True)
        for layer in self.layers:
            x = layer(x, pair, ~node_valid).masked_fill(~node_valid[..., None], 0)
        x = self.output_norm(x)
        return Encoding(x[:, 1:], valid, self.to_z(x[:, 0]))


class Residual1D(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(width, width, 5, padding=2),
                                 nn.GroupNorm(1, width), nn.GELU(),
                                 nn.Conv1d(width, width, 3, padding=1))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class SpectrumEncoder(nn.Module):
    """Raw-input masking with an explicit channel; fixed spatial token coordinates.

    Normalization uses visible values for a masked view, preventing a hidden peak
    maximum/minimum from entering the context through per-record normalization.
    """
    def __init__(self, name, spec, width, latent, layers, heads, dropout):
        super().__init__()
        self.name, self.spec = name, spec
        self.is_image = name == "hsqc"
        if self.is_image:
            self.stem = nn.Sequential(nn.Conv2d(2, width // 2, 7, stride=4, padding=3),
                                     nn.GELU(), nn.Conv2d(width // 2, width, 5, stride=4, padding=2),
                                     nn.GELU())
        elif name == "c_nmr":
            interval = spec.get("interval", 16)
            self.stem = nn.Sequential(nn.Conv1d(2, width, interval, stride=interval), nn.GELU())
        else:
            self.stem = nn.Sequential(nn.Conv1d(2, width // 2, 9, stride=4, padding=4),
                                     nn.GELU(), nn.Conv1d(width // 2, width, 7, stride=4, padding=3),
                                     nn.GELU(), Residual1D(width) if name == "h_nmr" else nn.Identity())
        self.blocks = transformer(width, heads, layers, dropout)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.project = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, latent))

    def forward(self, data, local_mask=None):
        raw = data["values"]
        mask = torch.zeros_like(raw, dtype=torch.bool) if local_mask is None else local_mask
        x = raw.masked_fill(mask, 0)
        dims = tuple(range(1, raw.ndim))
        if self.spec.get("normalization", "max") == "minmax":
            low = raw.masked_fill(mask, float("inf")).amin(dims, keepdim=True)
            high = raw.masked_fill(mask, -float("inf")).amax(dims, keepdim=True)
            x = ((x - low) / (high - low).clamp_min(1e-8)).masked_fill(mask, 0)
        elif self.spec.get("normalization", "max") == "max":
            x = x / x.abs().amax(dims, keepdim=True).clamp_min(1e-8)
        x = self.stem(torch.cat([x, mask.to(x.dtype)], 1))
        if self.is_image:
            grid = self.spec.get("token_grid", 16)
            x = F.adaptive_avg_pool2d(x, (grid, grid))
            d = x.size(1)
            row = position(grid, d // 2, x.device, x.dtype)[:, None, :].expand(-1, grid, -1)
            col = position(grid, d // 2, x.device, x.dtype)[None, :, :].expand(grid, -1, -1)
            pos = torch.cat([row, col], -1).reshape(grid * grid, d)
            x = x.flatten(2).transpose(1, 2) + pos
        else:
            # Adaptive pooling bins have a fixed mapping to the CNN output axis.
            n = min(self.spec.get("tokens", 128), x.size(-1))
            x = F.adaptive_avg_pool1d(x, n).transpose(1, 2)
            x = x + position(n, x.size(-1), x.device, x.dtype)
        x = self.blocks(torch.cat([self.cls.expand(len(x), -1, -1), x], 1))
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)[:, 1:]
        return Encoding(x[:, 1:], valid, self.project(x[:, 0]))


class LocalPredictor(nn.Module):
    def __init__(self, width, latent, layers, heads, dropout, input_width=None):
        super().__init__()
        self.input_project = (nn.Linear(input_width, width) if input_width is not None and input_width != width
                              else nn.Identity())
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.blocks = transformer(width, heads, layers, dropout)
        self.out = nn.Linear(width, latent)

    def forward(self, encoded):
        x = torch.cat([self.cls.expand(len(encoded.tokens), -1, -1), self.input_project(encoded.tokens)], 1)
        valid = F.pad(encoded.valid, (1, 0), value=True)
        return self.out(self.blocks(x, src_key_padding_mask=~valid)[:, 0])


class DualJEPA(nn.Module):
    format_version = "dual_jepa_v1"

    def __init__(self, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.names = tuple(config["modalities"])
        if "molecule" not in self.names or set(self.names) - {"molecule", "geometry", "ms", "ir", "raman", "uv", "h_nmr", "c_nmr", "hsqc"}:
            raise ValueError("Unsupported modality")
        self.cross_conditioning = config.get("cross_conditioning", "none")
        if self.cross_conditioning not in {"none", "ms_known_v1"}:
            raise ValueError("Unsupported cross-modality condition protocol")
        if self.cross_conditioning == "ms_known_v1" and "ms" not in self.names:
            raise ValueError("MS target conditioning requires an MS modality")
        self.generation_readout = config.get("generation_readout", "cross_cls_v1")
        if self.generation_readout not in {"cross_cls_v1", "molecule_global_v1", "ms_prediction_v1", "molecule_native_v1"}:
            raise ValueError("Unsupported spectrum-generation readout")
        if self.generation_readout == "ms_prediction_v1" and (
                set(self.names) != {"molecule", "ms"} or self.cross_conditioning != "ms_known_v1"
                or set(config.get("generation", {})) != {"ms"}):
            raise ValueError("MS prediction readout requires molecule/MS, known MS conditions and only an MS decoder")
        width, latent = config.get("width", 256), config.get("latent", 512)
        heads, layers, dropout = config.get("heads", 8), config.get("layers", 4), config.get("dropout", .1)
        if width % 4 or width % heads or latent % heads:
            raise ValueError("width must be divisible by 4 and heads; latent by heads")
        if set(config.get("encoder_configs", {})) - set(self.names):
            raise ValueError("Encoder settings refer to an absent modality")
        self.encoder_settings = {name: encoder_settings(config, name) for name in self.names}
        if self.generation_readout == "molecule_global_v1":
            if (set(self.names) != {"molecule", "ms"}
                    or set(config.get("generation", {})) != {"ms"}
                    or self.encoder_settings["molecule"]["kind"] != "unimol_v1"
                    or self.encoder_settings["molecule"].get("global_adapter", "legacy") != "legacy"):
                raise ValueError("molecule_global_v1 requires native Uni-Mol and only molecule/MS modalities with an MS decoder")
        if self.generation_readout == "molecule_native_v1" and (
                set(self.names) != {"molecule", "ms"} or set(config.get("generation", {})) != {"ms"}
                or self.encoder_settings["molecule"]["kind"] != "unimol_v1"
                or self.encoder_settings["molecule"].get("global_adapter") != "mlp_v1"):
            raise ValueError("molecule_native_v1 requires an adapted Uni-Mol; explicitly bypass its adapter")
        encoders = {}
        for name, spec in config["modalities"].items():
            settings = self.encoder_settings[name]
            w, h, depth, drop = (settings[key] for key in ["width", "heads", "layers", "dropout"])
            if settings['kind']=='unimol_v1':
                from .unimol_encoder import UniMolEncoder
                encoders[name]=UniMolEncoder(latent,settings)
                continue
            if settings['kind'] == 'dreams_pretrained_v1':
                from .dreams_encoder import DreaMSPretrainedEncoder
                encoders[name] = DreaMSPretrainedEncoder(spec, latent, settings)
                continue
            if settings["kind"] == "detanet":
                # Keep e3nn optional for legacy configurations/checkpoints.
                from .detanet_encoder import DetaNetEncoder
                encoders[name] = DetaNetEncoder(spec, latent, settings)
                continue
            encoders[name] = (
                GraphEncoder(w, latent, depth, h, drop, settings["ffn_dim"]) if name == "molecule" else
                PaiNNEncoder({**spec, "stability": config.get("geometry_stability", "legacy")}, w, latent, depth) if name == "geometry" else
                SECSEncoder(name, spec, latent, settings) if settings["kind"].startswith("secs_") else
                DreaMSPeakEncoder(spec, latent, settings) if settings["kind"] == "dreams" else
                PeakEncoder(spec, w, latent, depth, h, drop) if name == "ms" else
                SpectrumEncoder(name, spec, w, latent, depth, h, drop))
        self.online = nn.ModuleDict(encoders)
        self.teacher = copy.deepcopy(self.online).requires_grad_(False).eval()
        self.local_predictors = nn.ModuleDict({name: LocalPredictor(
            width, latent, config.get("local_layers", 2), heads, dropout,
            input_width=self.encoder_settings[name]["width"]) for name in self.names})
        self.cross = transformer(latent, heads, config.get("cross_layers", 4), dropout)
        self.modality_embedding = nn.Parameter(torch.randn(len(self.names), latent) * .02)
        self.hidden_embedding = nn.Parameter(torch.randn(len(self.names), latent) * .02)
        self.cross_cls = nn.Parameter(torch.randn(1, 1, latent) * .02)
        self.cross_out = nn.ModuleList([nn.Linear(latent, latent) for _ in self.names])
        self.retrieval_head = nn.Sequential(nn.Linear(latent, latent), nn.GELU(), nn.Linear(latent, latent))
        self.decoders = nn.ModuleDict({name: make_spectrum_decoder(name, latent, spec) for name, spec in config.get("generation", {}).items()})
        if set(self.decoders) - (set(self.names) - STRUCTURES):
            raise ValueError("Generation heads must correspond to spectral modalities")
        # Create nothing in legacy mode: preserve old state keys and initialization RNG.
        if self.cross_conditioning == "ms_known_v1":
            self.ms_target_conditions = nn.Linear(CONDITION_DIM, latent, bias=False)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        if config.get("paired_ir_initialization_seed") is not None:
            from .ir_ablation import initialize_paired_common
            initialize_paired_common(self)
        if self.generation_readout in {"molecule_global_v1", "molecule_native_v1"}:
            # Retain the complete legacy construction order and state layout so
            # the molecule encoder and decoder have identical initialization
            # for a fixed seed. Inactive compatibility modules cannot enter the
            # optimizer; the prediction path below never evaluates them.
            self.requires_grad_(False)
            self.online["molecule"].requires_grad_(True)
            self.decoders["ms"].requires_grad_(True)
            if self.generation_readout == "molecule_native_v1":
                self.online["molecule"].global_adapter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def encode_clean(self, batch, molecule_perturbation=None, *, deterministic=False):
        """Encode complete inputs, optionally without encoder dropout.

        Eval mode changes stochastic layers, not autograd: B targets and SIGReg
        must still train the online encoders. Restore every submodule's previous
        mode so masked A inputs and downstream generation retain their recipe.
        """
        available = batch["available"]
        # This zero dependency also permits differentiable global statistics on an empty rank.
        full = self.cross_cls.new_zeros(len(available), len(self.names), self.cross_cls.size(-1))
        full = full + self.cross_cls.sum() * 0
        modes = [(module, module.training) for module in self.online.modules()] if deterministic else []
        try:
            if deterministic:
                self.online.eval()
            for j, name in enumerate(self.names):
                if available[:, j].any():
                    kwargs = {"perturb": molecule_perturbation} if name == "molecule" and molecule_perturbation is not None else {}
                    from .activation_recompute import recompute
                    def clean_view(data, encoder=self.online[name], keyword_args=kwargs):
                        return encoder(data, **keyword_args).global_latent
                    full[available[:, j], j] = recompute(
                        clean_view, batch["inputs"][name], modules=(self.online[name],),
                        enabled=self.config.get('pretraining_view_recompute', False)).to(full.dtype)
        finally:
            for module, training in modes:
                module.training = training
        return full

    def predict_cross(self, full, visible, targets=None, *, conditions=None):
        if targets is None:
            targets = torch.zeros_like(visible)
        if (visible & targets).any():
            raise ValueError("A modality cannot be both context and target")
        # Hidden or missing entries never flow into the predictor, even if full contains their values.
        x = torch.where(visible[..., None], full, self.hidden_embedding)
        if self.cross_conditioning == "ms_known_v1":
            ms_index = self.names.index("ms")
            hidden_ms = targets[:, ms_index]
            if hidden_ms.any():
                # Acquisition metadata is explicitly known even when the raw MS is hidden.
                # It must come from the observation metadata, never from target peaks/latents.
                if conditions is None or "ms" not in conditions:
                    raise ValueError("Hidden MS targets require explicit known conditions")
                known = conditions["ms"]
                if (not isinstance(known, torch.Tensor)
                        or known.shape != (len(full), CONDITION_DIM)
                        or not torch.isfinite(known).all()):
                    raise ValueError("MS target conditions require finite batch-aligned 16-D vectors")
                acquisition = self.ms_target_conditions(known.to(device=x.device, dtype=x.dtype))
                addition = torch.zeros_like(x)
                addition[:, ms_index] = acquisition * hidden_ms[:, None]
                x = x + addition
        x = x + self.modality_embedding
        x = torch.cat([self.cross_cls.expand(len(x), -1, -1), x], 1)
        valid = F.pad(visible | targets, (1, 0), value=True)
        x = self.cross(x, src_key_padding_mask=~valid)
        predictions = torch.stack([head(x[:, j + 1]) for j, head in enumerate(self.cross_out)], 1)
        return predictions, x[:, 0]

    def retrieval(self, full, visible):
        if not visible.any(1).all():
            raise ValueError("Retrieval requires at least one observed modality per row")
        _, cls = self.predict_cross(full, visible)
        return F.normalize(self.retrieval_head(cls), dim=-1)

    def generate(self, batch, molecule_perturbation=None):
        if self.generation_readout in {"molecule_global_v1", "molecule_native_v1"}:
            # The native Uni-Mol CLS goes straight into the unchanged spectrum
            # head. No projection, cross-modality token or spectral encoder is
            # part of this versioned downstream ablation.
            eligible = batch["available"][:, self.names.index("molecule")]
            reference = next(self.decoders["ms"].parameters())
            latent = reference.new_zeros(len(eligible), self.config.get("latent", 512))
            if eligible.any():
                kwargs = ({"perturb": molecule_perturbation}
                          if molecule_perturbation is not None else {})
                if self.generation_readout == "molecule_native_v1":
                    kwargs["native_only"] = True
                latent[eligible] = self.online["molecule"](batch["inputs"]["molecule"], **kwargs).global_latent.to(latent.dtype)
            conditions = batch.get("conditions", {}).get("ms")
            if conditions is None:
                conditions = latent.new_zeros(len(latent), CONDITION_DIM)
            return {"ms": self.decoders["ms"](latent, conditions)}, eligible
        # Only structure encoders are evaluated. Spectral targets cannot enter this path.
        visible = batch["available"].clone()
        for j, name in enumerate(self.names):
            if name not in STRUCTURES:
                visible[:, j] = False
        eligible = visible.any(1)
        full = self.encode_clean({"available": visible, "inputs": batch["inputs"]}, molecule_perturbation)
        if self.generation_readout == "ms_prediction_v1":
            targets = torch.zeros_like(visible)
            targets[:, self.names.index("ms")] = eligible
            predictions, _ = self.predict_cross(full, visible, targets, conditions=batch.get("conditions"))
            latent = predictions[:, self.names.index("ms")]
        else:
            _, latent = self.predict_cross(full, visible)
        result = {}
        for name, head in self.decoders.items():
            conditions = batch.get("conditions", {}).get(name)
            if conditions is None:
                conditions = latent.new_zeros(len(latent), CONDITION_DIM)
            result[name] = head(latent, conditions)
        return result, eligible

    @torch.no_grad()
    def update_teacher(self, tau):
        if not 0 <= tau <= 1:
            raise ValueError("EMA tau must be in [0,1]")
        for teacher, online in zip(self.teacher.parameters(), self.online.parameters()):
            teacher.lerp_(online, 1 - tau)
        for teacher, online in zip(self.teacher.buffers(), self.online.buffers()):
            if teacher.is_floating_point():
                teacher.lerp_(online, 1 - tau)
            else:
                teacher.copy_(online)
        self.updates.add_(1)
