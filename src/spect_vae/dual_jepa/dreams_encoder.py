"""Trainable official DreaMS SSL backbone with explicit JEPA input adapters.

Adapted from pluskal-lab/DreaMS dbec3a0b514a99e5056cfccde4559fda8cfe8129,
MIT license (docs/licenses/DreaMS_MIT.txt). Construction never loads weights.
Known-precursor clean inputs preserve the released model's preprocessing and
core forward, including its query-axis padding mask. JEPA additions are outside
the pretrained core: safe whole-peak masking, an explicit unknown precursor,
and a 1024-D-plus-metadata to latent projection.
"""
from __future__ import annotations

import math
import pickle
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .global_adapter import adapter_policy, global_adapter


DREAMS_LEGACY_PRECISION = "legacy_amp_v1"
DREAMS_FP32_PRECISION = "local_fp32_v1"


class _LegacyDataFormatA:
    """Inert compatibility metadata for the released msml-namespaced pickle."""
    max_mz = 1000.
    max_prec_mz = 1000.
    max_tbxic_stdev = 1e-4


class _LegacySpectrumPreprocessor:
    """Checkpoint metadata only; its old executable implementation is not used."""
    pass


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        aliases = {
            ("msml.utils.dformats", "DataFormatA"): _LegacyDataFormatA,
            ("dreams.utils.dformats", "DataFormatA"): _LegacyDataFormatA,
            ("msml.utils.data", "SpectrumPreprocessor"): _LegacySpectrumPreprocessor,
            ("dreams.utils.data", "SpectrumPreprocessor"): _LegacySpectrumPreprocessor,
        }
        if (module, name) in aliases:
            return aliases[module, name]
        if module.startswith(("msml.", "dreams.")):
            raise pickle.UnpicklingError(f"Unsupported DreaMS checkpoint object: {module}.{name}")
        return super().find_class(module, name)


_COMPAT_PICKLE = ModuleType("spect_jepa_dreams_checkpoint_pickle")
_COMPAT_PICKLE.Unpickler = _CheckpointUnpickler
_COMPAT_PICKLE.Pickler = pickle.Pickler
_COMPAT_PICKLE.load = pickle.load
_COMPAT_PICKLE.loads = pickle.loads
_COMPAT_PICKLE.dump = pickle.dump
_COMPAT_PICKLE.dumps = pickle.dumps


class _FourierFeatures(nn.Module):
    def __init__(self, minimum, maximum):
        super().__init__()
        frequencies = ([1 / (minimum * i) for i in range(2, math.ceil(1 / minimum), 2)]
                       + [1 / i for i in range(2, math.ceil(maximum))])
        # Official b is a frozen Parameter, also serialized under a second name.
        # One persistent buffer preserves its exact values without duplicate state.
        self.register_buffer("b", torch.tensor(frequencies).unsqueeze(0))

    def forward(self, mz):
        with torch.autocast(mz.device.type, enabled=False):
            phase = (2 * torch.pi * mz.float()) @ self.b.float()
            return torch.cat([phase.cos(), phase.sin()], dim=-1)


class _FeedForward(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, depth, dropout):
        super().__init__()
        layers = []
        for i in range(depth):
            before = in_dim if i == 0 else hidden_dim
            after = out_dim if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(before, after))
            if i != depth - 1:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x):
        return self.ff(x)


class _Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.width, self.heads, self.dropout = width, heads, dropout
        self.scale = (width // heads) ** -.5
        self.weights = nn.Parameter(torch.empty(4 * width, width))
        nn.init.normal_(self.weights, std=math.sqrt(2 / (5 * width)))

    def forward(self, x, padding_mask, pair_bias):
        batch, length, width = x.shape
        q, k, v = F.linear(x, self.weights[:3 * width]).chunk(3, dim=-1)
        def split(value):
            return value.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
        q, k, v = map(split, (q, k, v))
        # Official weights were trained in FP32. Keep its logit/softmax arithmetic
        # in FP32 under AMP too; -1e9 would overflow a half masked_fill value.
        with torch.autocast(x.device.type, enabled=False):
            scores = torch.einsum("bhnd,bhdm->bhnm", q.float(), k.float().transpose(-2, -1)) * self.scale
            scores = scores + pair_bias[:, None].float()
            # Preserve the pinned official query-axis padding semantics. Input
            # preparation fixes sequence length and sanitizes all padding values.
            scores = scores.masked_fill(padding_mask[:, None, :, None], -1e9)
            attention = F.dropout(F.softmax(scores, dim=-1), self.dropout, self.training)
        output = torch.bmm(attention.reshape(-1, length, length),
                           v.reshape(batch * self.heads, length, width // self.heads).float())
        output = output.reshape(batch, self.heads, length, width // self.heads)
        output = output.transpose(1, 2).reshape(batch, length, width)
        return F.linear(output, self.weights[3 * width:])


class _TransformerFF(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.dropout = dropout
        self.in_proj = nn.Linear(width, 4 * width, bias=False)
        self.out_proj = nn.Linear(4 * width, width, bias=False)
        for linear in (self.in_proj, self.out_proj):
            nn.init.normal_(linear.weight, std=math.sqrt(2 / (5 * width)))

    def forward(self, x):
        return self.out_proj(F.dropout(F.relu(self.in_proj(x)), self.dropout, self.training))


class _Transformer(nn.Module):
    def __init__(self, width, heads, layers, dropout, precision_policy=DREAMS_LEGACY_PRECISION):
        super().__init__()
        self.dropout = dropout
        self.precision_policy = precision_policy
        self.atts = nn.ModuleList([_Attention(width, heads, dropout) for _ in range(layers)])
        self.ffs = nn.ModuleList([_TransformerFF(width, dropout) for _ in range(layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(width) for _ in range(2 * layers + 1)])

    def forward(self, x, padding_mask, pair_bias):
        if self.precision_policy == DREAMS_FP32_PRECISION:
            # Unnormalized Fourier activations can exceed FP16's range after
            # inverted dropout. Keep this stream and residual branches in FP32;
            # only normalized attention/FFN matrix products use the outer AMP.
            with torch.autocast(x.device.type, enabled=False):
                x = F.dropout(x.float(), self.dropout, self.training)
            for i, (attention, ff) in enumerate(zip(self.atts, self.ffs)):
                with torch.autocast(x.device.type, enabled=False):
                    normalized = self.scales[2 * i](x)
                delta = attention(normalized, padding_mask, pair_bias)
                with torch.autocast(x.device.type, enabled=False):
                    x = x + F.dropout(delta.float(), self.dropout, self.training)
                    normalized = self.scales[2 * i + 1](x)
                delta = ff(normalized)
                with torch.autocast(x.device.type, enabled=False):
                    x = x + F.dropout(delta.float(), self.dropout, self.training)
            with torch.autocast(x.device.type, enabled=False):
                return self.scales[-1](x)
        x = F.dropout(x, self.dropout, self.training)
        for i, (attention, ff) in enumerate(zip(self.atts, self.ffs)):
            x = x + F.dropout(attention(self.scales[2 * i](x), padding_mask, pair_bias),
                              self.dropout, self.training)
            x = x + F.dropout(ff(self.scales[2 * i + 1](x)), self.dropout, self.training)
        return self.scales[-1](x)


class _DreaMSCore(nn.Module):
    def __init__(self, settings, mz_scale):
        super().__init__()
        width, heads, dropout = settings["width"], settings["heads"], settings["dropout"]
        self.mz_scale = mz_scale
        self.precision_policy = settings.get("precision_policy", DREAMS_LEGACY_PRECISION)
        if self.precision_policy not in {DREAMS_LEGACY_PRECISION, DREAMS_FP32_PRECISION}:
            raise ValueError("Unknown DreaMS precision_policy")
        self.fourier_dim = settings["fourier_dim"]
        self.fourier_enc = _FourierFeatures(settings["fourier_minimum"], settings["fourier_maximum"])
        self.ff_fourier = _FeedForward(2 * self.fourier_enc.b.numel(), self.fourier_dim,
                                      settings["fourier_hidden"], settings["fourier_depth"], dropout)
        self.ff_peak = _FeedForward(2, settings["peak_dim"], settings["peak_dim"], 1, dropout)
        self.transformer_encoder = _Transformer(width, heads, settings["layers"], dropout, self.precision_policy)

    def forward(self, spec, valid, unknown_rows=None, unknown_embedding=None):
        peak = self.ff_peak(spec / spec.new_tensor([self.mz_scale, 1.]))
        if self.precision_policy == DREAMS_FP32_PRECISION:
            # Protect all Fourier MLP layers, including their internal dropout,
            # rather than casting an already overflowed final output to FP32.
            with torch.autocast(spec.device.type, enabled=False):
                fourier = self.ff_fourier(self.fourier_enc(spec[..., [0]]).float())
        else:
            fourier = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak, fourier], dim=-1)
        mass_score = fourier.sum(-1)
        pair_bias = mass_score[:, :, None] - mass_score[:, None, :]
        if unknown_rows is not None:
            if unknown_embedding is None:
                raise ValueError("Unknown precursor requires its explicit adapter")
            master = torch.where(unknown_rows[:, None], unknown_embedding[None].to(x.dtype), x[:, 0])
            x = torch.cat([master[:, None], x[:, 1:]], dim=1)
            # A zero Fourier master score can exponentially suppress fragment
            # keys. Unknown masters use neutral incident bias; known masters and
            # all fragment/fragment edges retain the official unscaled sum.
            incident = torch.zeros_like(pair_bias, dtype=torch.bool)
            incident[:, 0, :] = unknown_rows[:, None]
            incident[:, :, 0] = unknown_rows[:, None]
            pair_bias = pair_bias.masked_fill(incident, 0)
        return self.transformer_encoder(x, ~valid, pair_bias)


class DreaMSPretrainedEncoder(nn.Module):
    """Raw paired MS inputs -> local tokens and clean unnormalized JEPA global.

The native SSL precursor token is retained when its metadata is observed. For
SECS unknown precursors, a separately learned token is used, never an inferred
precursor from structure or target peaks. Metadata enters only after the core.
"""
    def __init__(self, spec, latent, settings):
        super().__init__()
        self.settings = dict(settings)
        self.width = settings["width"]
        self.config = SimpleNamespace(d_model=self.width)
        self.condition_dim = 16
        self.mz_scale = float(spec.get("mz_scale", 1000.))
        self.native_max_peaks = settings.get("native_max_peaks", 60)
        self.precursor_intensity = float(settings.get("precursor_intensity", 1.1))
        self.unknown_precursor = settings.get("unknown_precursor", "mask_token_v1")
        if (type(self.native_max_peaks) is not int or self.native_max_peaks < 1
                or self.unknown_precursor not in {"mask_token_v1", "error"}
                or not math.isfinite(self.mz_scale) or self.mz_scale <= 2
                or not math.isfinite(self.precursor_intensity) or self.precursor_intensity <= 0
                or settings["width"] != settings["fourier_dim"] + settings["peak_dim"]
                or settings["ffn_dim"] != 4 * settings["width"]
                or settings["width"] % settings["heads"]
                or min(settings["layers"], settings["fourier_depth"], settings["fourier_hidden"],
                       settings["fourier_dim"], settings["peak_dim"], latent) <= 0
                or not 0 < settings["fourier_minimum"] < 1
                or settings["fourier_maximum"] != self.mz_scale):
            raise ValueError("Invalid official DreaMS encoder dimensions or preprocessing")
        if settings.get("fourier_bias_mode", "legacy_sum") != "legacy_sum":
            raise ValueError("The pretrained DreaMS core requires official unscaled Fourier bias")
        self.core = _DreaMSCore(settings, self.mz_scale)
        self.unknown_master = nn.Parameter(torch.randn(self.width) * .02)
        self.project = nn.Linear(self.width + self.condition_dim, latent)
        self.adapter_policy = adapter_policy(settings)
        if self.adapter_policy == "mlp_v1":
            self.project = global_adapter(self.width + self.condition_dim, latent)

    def preprocess(self, data, local_mask=None):
        valid = data["valid"]
        mz, intensity = data["mz"], data["intensity"]
        if (valid.dtype != torch.bool or valid.ndim != 2 or mz.shape != valid.shape
                or intensity.shape != valid.shape or len(valid) < 1):
            raise ValueError("Invalid raw DreaMS peak input shapes")
        if local_mask is not None and (local_mask.dtype != torch.bool or local_mask.shape != valid.shape):
            raise ValueError("Local MS mask must match raw valid peaks")
        hidden = torch.zeros_like(valid) if local_mask is None else local_mask & valid
        visible = valid & ~hidden
        clean_mz = mz.float().masked_fill(~visible, 0)
        clean_intensity = intensity.float().masked_fill(~visible, 0)
        if (not torch.isfinite(clean_mz).all() or not torch.isfinite(clean_intensity).all()
                or (clean_mz[visible] <= 0).any() or (clean_intensity[visible] < 0).any()):
            raise ValueError("Visible peak m/z must be finite positive and intensity finite nonnegative")
        conditions = data.get("conditions")
        if conditions is None or conditions.shape != (len(valid), self.condition_dim):
            raise ValueError("DreaMS requires explicit 16-D known-condition metadata")
        conditions = conditions.float()
        if not ((conditions[:, 1] == 0) | (conditions[:, 1] == 1)).all():
            raise ValueError("Invalid condition metadata or precursor observation flag")
        precursor_known = conditions[:, 1].bool()
        # An unobserved precursor value is unavailable data, including at the
        # metadata adapter. Do not let stale/NaN values become an implicit input.
        conditions = torch.cat([conditions[:, :1].masked_fill(~precursor_known[:, None], 0),
                                conditions[:, 1:]], dim=-1)
        if not torch.isfinite(conditions).all():
            raise ValueError("Nonfinite observed condition metadata")
        if (conditions[precursor_known, 0] <= 0).any():
            raise ValueError("Observed precursor m/z must be positive")
        if self.unknown_precursor == "error" and not precursor_known.all():
            raise ValueError("Unknown precursor is forbidden by the configured strict policy")
        out_mz, out_intensity, out_valid, out_hidden = [], [], [], []
        for row in range(len(valid)):
            hidden_ids = hidden[row].nonzero().flatten()
            visible_ids = visible[row].nonzero().flatten()
            n = min(self.native_max_peaks, int(valid[row].sum()))
            hidden_n = (min(len(hidden_ids), max(1, round(n * len(hidden_ids) / max(1, int(valid[row].sum())))))
                        if len(hidden_ids) else 0)
            hidden_n = min(hidden_n, n - 1) if len(visible_ids) else n
            visible_n = min(len(visible_ids), n - hidden_n)
            # Top intensity selection sees visible peaks only. Sort retained
            # indices back to the input order, as the official clean preprocessor.
            # Match np.argsort's default quicksort, including equal-intensity
            # cutoff ties in the author's preprocessor. Selection is discrete;
            # the gathered values below still retain their input gradients.
            order = torch.as_tensor(np.argsort(clean_intensity[row, visible_ids].detach().cpu().numpy()),
                                    dtype=torch.long, device=valid.device)
            chosen_visible = visible_ids[order[-visible_n:]] if visible_n else visible_ids[:0]
            chosen = torch.cat([chosen_visible, hidden_ids[:hidden_n]]).sort().values
            pad = self.native_max_peaks - len(chosen)
            selected_hidden = hidden[row, chosen]
            mass = clean_mz[row, chosen].masked_fill(selected_hidden, -1.)
            signal = clean_intensity[row, chosen]
            # Full clean targets use all retained fragments; masked views use
            # only visible fragments for the base-peak normalization denominator.
            signal = signal / signal.amax().clamp_min(1e-8) if len(signal) else signal
            out_mz.append(F.pad(mass, (0, pad)))
            out_intensity.append(F.pad(signal, (0, pad)))
            out_valid.append(F.pad(torch.ones(len(chosen), dtype=torch.bool, device=valid.device), (0, pad)))
            out_hidden.append(F.pad(selected_hidden, (0, pad)))
        peaks = torch.stack([torch.stack(out_mz), torch.stack(out_intensity)], dim=-1)
        precursor = torch.stack([conditions[:, 0].masked_fill(~precursor_known, 0) * 1000.,
                                 torch.full_like(conditions[:, 0], self.precursor_intensity)], dim=-1)
        precursor[:, 1] = precursor[:, 1].masked_fill(~precursor_known, 0)
        return dict(spec=torch.cat([precursor[:, None], peaks], dim=1),
                    valid=F.pad(torch.stack(out_valid), (1, 0), value=True),
                    hidden=F.pad(torch.stack(out_hidden), (1, 0), value=False),
                    conditions=conditions, precursor_known=precursor_known)

    def native_tokens(self, data, local_mask=None):
        prepared = self.preprocess(data, local_mask)
        return self.core(prepared["spec"], prepared["valid"], ~prepared["precursor_known"], self.unknown_master)

    def forward(self, data, local_mask=None):
        from .model import Encoding
        prepared = self.preprocess(data, local_mask)
        tokens = self.core(prepared["spec"], prepared["valid"], ~prepared["precursor_known"], self.unknown_master)
        global_input = torch.cat([tokens[:, 0], prepared["conditions"].to(tokens.dtype)], dim=-1)
        return Encoding(tokens[:, 1:].masked_fill(~prepared["valid"][:, 1:, None], 0),
                        prepared["valid"][:, 1:], self.project(global_input), tokens[:, 0])

    def load_official(self, path, expected_sha256=None):
        from .data import expanded, sha256
        path = expanded(path)
        digest = sha256(path)
        if not expected_sha256 or digest != expected_sha256:
            raise ValueError("DreaMS weight SHA256 mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_COMPAT_PICKLE)
        if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
            raise ValueError("Expected the official DreaMS SSL state_dict checkpoint")
        source = payload["state_dict"]
        expected = self.core.state_dict()
        allowed_unused = {"fourier_enc.Fourier frequencies", "ff_out.ff.0.weight", "ff_out.ff.0.bias", "ro_out.weight"}
        if set(source) - set(expected) - allowed_unused or set(expected) - set(source):
            raise ValueError("Missing or unexpected DreaMS backbone/SSL head keys")
        if "fourier_enc.Fourier frequencies" in source and not torch.equal(
                source["fourier_enc.b"], source["fourier_enc.Fourier frequencies"]):
            raise ValueError("The two official frozen Fourier aliases differ")
        for name, destination in expected.items():
            value = source[name]
            if (not isinstance(value, torch.Tensor) or value.shape != destination.shape
                    or value.dtype != destination.dtype or not torch.isfinite(value).all()):
                raise ValueError(f"Incompatible or nonfinite DreaMS tensor: {name}")
        if not torch.equal(source["fourier_enc.b"], self.core.fourier_enc.b.cpu()):
            raise ValueError("Official Fourier frequencies differ from the configured physical scale")
        hyper = payload.get("hyper_parameters")
        if not isinstance(hyper, dict) or "args" not in hyper or "spec_preproc" not in hyper:
            raise ValueError("Official DreaMS architecture and preprocessing metadata are required")
        args = hyper["args"]
        preprocessor = hyper["spec_preproc"]
        missing = object()
        def field(obj, key, default=None):
            return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
        checks = dict(d_model=self.width, d_fourier=self.settings["fourier_dim"], d_peak=self.settings["peak_dim"],
                      n_layers=self.settings["layers"], n_heads=self.settings["heads"],
                      ff_fourier_depth=self.settings["fourier_depth"], ff_fourier_d=self.settings["fourier_hidden"],
                      ff_peak_depth=1, max_peaks_n=self.native_max_peaks, prec_intens=self.precursor_intensity,
                      pre_norm=True, no_transformer_bias=True, no_ffs_bias=False, scnorm=False,
                      charge_feature=False, graphormer_mz_diffs=True, graphormer_parametrized=False,
                      vanilla_transformer=False, attn_mech="dot-product", fourier_strategy="lin_float_int",
                      fourier_trainable=False, d_mz_token=0, dropout=self.settings["dropout"],
                      att_dropout=self.settings["dropout"], residual_dropout=self.settings["dropout"],
                      ff_dropout=self.settings["dropout"], train_regime="pre-training", model="DreaMS")
        for name, value in checks.items():
            declared = field(args, name, missing)
            if declared is missing or declared != value:
                raise ValueError(f"Official checkpoint architecture/preprocessing differs: {name}")
        objective = field(args, "train_objective")
        if objective != "mask_mz_hot":
            raise ValueError("Use the self-supervised mask_mz_hot backbone, not a downstream embedding checkpoint")
        data_format = field(args, "dformat", missing)
        minimum = field(args, "fourier_min_freq", missing)
        if data_format is missing or minimum is missing:
            raise ValueError("Official physical Fourier data-format metadata is required")
        minimum = field(data_format, "max_tbxic_stdev", missing) if minimum is None else minimum
        if minimum != self.settings["fourier_minimum"] or field(data_format, "max_mz", missing) != self.mz_scale:
            raise ValueError("Official physical m/z/Fourier scale differs")
        for name, value in dict(n_highest_peaks=self.native_max_peaks, prec_intens=self.precursor_intensity,
                                normalize_mzs=False, precision=32, spec_entropy_cleaning=False).items():
            if field(preprocessor, name, missing) != value:
                raise ValueError(f"Official precursor/fragment preprocessing differs: {name}")
        self.core.load_state_dict({name: source[name] for name in expected}, strict=True)
        return dict(path=str(path), sha256=digest, loaded_tensors=len(expected),
                    loaded_trainable_parameters=sum(p.numel() for p in self.core.parameters()),
                    ignored_ssl_heads=sorted(set(source) - set(expected)),
                    random_adapters=["unknown_master", "project"], trainable=True,
                    native_preprocessing="top60_or_configured + fixed padding + linear base-peak intensity + precursor1.1; no sqrt",
                    unknown_precursor=self.unknown_precursor,
                    precision_policy=self.core.precision_policy,
                    unknown_master_bias="neutral incident edges; fragment/fragment bias remains official sum",
                    source_training_objective=objective,
                    checkpoint_external_pretraining_overlap="not audited")
