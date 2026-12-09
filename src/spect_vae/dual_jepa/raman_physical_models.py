"""Versioned Raman physical-property models; historical optics stay unchanged.

The JEPA model keeps the native pretrained Uni-Mol and differentiates through
it. Its invariant molecular potential yields *exact* Cartesian Hessian blocks.
The author's split-coordinate derivative shortcut is not transplanted: native
Uni-Mol features already depend globally on the coordinates, invalidating that
shortcut. Consequently JEPA Hessians are considerably more expensive. The
streaming API shares only the potential/first-coordinate-gradient graph across
rows and releases each row's higher-order branch after backward. It never
detaches features and preserves the full elementwise MSE objective. A versioned
recompute-per-row alternative remains available for gradient/memory parity.

The independent reference loads byte-verified, unmodified CodeOcean v3 source
and preserves the author's original derivative implementation. This deliberate
derivative implementation difference is recorded in model metadata.
"""
from __future__ import annotations

import copy
import hashlib
import math
import warnings

import torch
from torch import nn

from .detanet_aligned_models import UNIMOL_SETTINGS, unimol_inputs
from .optical_data import ATOM_MASSES
from .detanet_encoder import DetaNetInteraction, Swish, TrainableBessel, detanet_o3
from .optical_models import SOURCE_CHECKPOINT, SOURCE_SHA256, _selected_state, _verified_source
from .unimol_encoder import SYMBOLS, UniMolEncoder
from .unimol_vendor.gaussian import GaussianLayer


FORMAT = "raman_exact_global_coordinate_properties_v3"
HESSIAN_STREAMING_POLICY = "shared_base_v2"
HESSIAN_STREAMING_POLICIES = ("shared_base_v2", "recompute_per_row_v1")
METHODS = ("jepa",)
COMPONENTS = ("Hi", "Hij", "depolar")
POLAR_COMPONENTS = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))


class HighOrderGaussianLayer(GaussianLayer):
    """Preserve the legacy FP32 path and permit genuine FP64 diagnostics.

    Upstream explicitly casts Gaussian inputs/weights to FP32. Merely calling
    model.double() would therefore not test high-order derivatives in FP64.
    """

    def forward(self, x, edge_type):
        resolution = getattr(self, "distance_resolution_angstrom", 0.)
        if self.means.weight.dtype != torch.float64 and resolution == 0.:
            return super().forward(x, edge_type)
        dtype = self.means.weight.dtype
        mul = self.mul(edge_type).to(dtype)
        transformed = mul * x.to(dtype).unsqueeze(-1) + self.bias(edge_type).to(dtype)
        mean = self.means.weight.view(-1)
        std = self.stds.weight.view(-1).abs() + 1e-5
        if resolution:
            # A fixed physical distance resolution, transformed through each
            # pair-type affine map. Smooth quadrature avoids a clamp kink and
            # leaves the raw pretrained parameters unchanged. This explicitly
            # changes the Raman encoder function, not just floating precision.
            std = (std.square() + (mul * resolution).square()).sqrt()
        return (torch.exp(-.5 * ((transformed - mean) / std).square())
                / ((2 * 3.14159) ** .5 * std))


class HighOrderUniMolEncoder(UniMolEncoder):
    """Same native weights/positive distances, finite derivatives at exact zero.

    CLS/SEP, padding, and self distances are identically zero. Evaluating sqrt
    there creates undefined derivatives even when a later mask hides them.
    Substitute one *before* sqrt and restore exact zero afterward. This is a
    new Raman-only distance policy; the legacy Uni-Mol implementation is not
    patched. No positive distances are clamped or shifted.
    """

    def __init__(self, latent, settings):
        super().__init__(latent, settings)
        # Preserve construction RNG and every initial tensor for old runs.
        with torch.random.fork_rng(devices=[]):
            gaussian = HighOrderGaussianLayer(128, len(SYMBOLS) ** 2)
        gaussian.load_state_dict(self.gbf.state_dict(), strict=True)
        self.gbf = gaussian
        self.key_bias_gauge_history = []
        self._key_bias_gauge_handles = []
        for layer in self.encoder.layers:
            attention = layer.self_attn
            width = attention.embed_dim
            if attention.in_proj.bias.shape != (3 * width,):
                raise ValueError("Raman key-bias gauge requires native Q,K,V projection order")
            # q.(k+b_k) adds q.b_k equally to every key in each query row.
            # Softmax cancels that scalar, including when row-constant pair
            # biases propagate across layers. The native token output has no
            # dependency on this analytical null direction. Hooks prevent
            # floating-point Hessian noise from moving it through Adam.
            def zero_key_gradient(gradient, width=width):
                result = gradient.clone()
                result[width:2 * width] = 0
                return result
            self._key_bias_gauge_handles.append(attention.in_proj.bias.register_hook(zero_key_gradient))
        self.apply_key_bias_gauge("random_construction")

    def apply_key_bias_gauge(self, phase):
        """Explicit initialization-only gauge transform; Q/V stay byte-identical.

        No optimizer state or input latent is detached. Source-state loading
        must call this again because the verified pretrained QKV bias includes
        its original key-bias values. This alters only an analytically absent
        softmax direction; the finite-precision representation parity is
        separately measured rather than claimed bitwise.
        """
        records = []
        with torch.no_grad():
            for number, layer in enumerate(self.encoder.layers):
                attention = layer.self_attn
                width = attention.embed_dim
                bias = attention.in_proj.bias
                prior = bias[width:2 * width].detach().cpu().contiguous()
                records.append(dict(layer=number, elements=width,
                    prior_sha256=hashlib.sha256(prior.numpy().tobytes()).hexdigest(),
                    prior_dtype=str(prior.dtype), prior_nonzero=int(torch.count_nonzero(prior)),
                    prior_max_abs=float(prior.abs().max())))
                bias[width:2 * width].zero_()
        event = dict(phase=str(phase), policy="softmax_key_bias_zero_and_zero_gradient_v1",
            qkv_order="Q[0:W],K[W:2W],V[2W:3W]", layers=records,
            transformed_elements=sum(r["elements"] for r in records),
            preserved="all Q and V bias entries; every weight and other parameter",
            rationale="analytically null per-query softmax row-constant direction; suppress high-order floating-point Adam drift",
            finite_precision_bitwise_equivalence=False)
        self.key_bias_gauge_history.append(event)
        return copy.deepcopy(event)

    def key_bias_gauge_metadata(self):
        return dict(policy="softmax_key_bias_zero_and_zero_gradient_v1",
            history=copy.deepcopy(self.key_bias_gauge_history),
            gradient_hooks=len(self._key_bias_gauge_handles),
            native_output_equivalence="exact in real arithmetic; measured finite-precision parity",
            unused_pair_auxiliary_norm_equivalence="not claimed; not consumed by native atom/CLS readout")

    def prepared(self, data, local_mask=None):
        valid, tokens = data["valid"], data["tokens"].long()
        coordinates = data["positions"]
        if coordinates.dtype not in (torch.float32, torch.float64):
            raise ValueError("Raman coordinates require FP32 or explicit diagnostic FP64")
        if tokens.shape != valid.shape or coordinates.shape != (*valid.shape, 3):
            raise ValueError("Invalid high-order Uni-Mol inputs")
        if (not valid.any(1).all() or tokens[valid].min() < 0
                or tokens[valid].max() >= len(SYMBOLS)):
            raise ValueError("Invalid high-order Uni-Mol tokens")
        mask = torch.zeros_like(valid) if local_mask is None else local_mask & valid
        visible = valid & ~mask
        center = (coordinates.masked_fill(~visible[..., None], 0).sum(1, keepdim=True)
                  / visible.sum(1)[:, None, None].clamp_min(1))
        xyz = (coordinates - center).masked_fill(~visible[..., None], 0)
        batch, atoms = valid.shape
        lengths = valid.sum(1)
        seq = torch.full((batch, atoms + 2), 2, dtype=torch.long, device=tokens.device)
        seq[:, 0] = 0
        seq[:, 1:atoms + 1] = tokens.masked_fill(mask, 30).masked_fill(~valid, 2)
        seq[torch.arange(batch, device=tokens.device), lengths + 1] = 3
        coords = torch.nn.functional.pad(xyz, (0, 0, 1, 1))
        square = (coords[:, :, None].double() - coords[:, None, :].double()).square().sum(-1)
        positive = square > 0
        distances = square.masked_fill(~positive, 1).sqrt().masked_fill(~positive, 0).to(coordinates.dtype)
        masked = torch.nn.functional.pad(mask, (1, 1))
        distances = distances.masked_fill(masked[:, :, None] | masked[:, None, :], 0)
        edges = seq[:, :, None] * len(SYMBOLS) + seq[:, None, :]
        return seq, coords, distances, edges


class HighOrderBessel(TrainableBessel):
    """Raman-only analytic sinc near zero, including trainable alpha==0.

    The inherited alpha=0 radial channel must have finite derivatives with
    respect to coordinates *and* alpha. A masked quotient at exactly zero is
    insufficient for higher derivatives. The order-eight analytic Taylor
    expansion below has absolute value error below 3e-16 for |argument|<.05;
    the denominator in the other branch is sanitized before division.
    """

    def forward(self, distance):
        argument = distance[:, None] * self.alpha / self.cutoff
        x = math.pi * argument
        small = argument.abs() < .05
        square = x.square()
        series = 1 + square * (-1 / 6 + square * (1 / 120 + square * (-1 / 5040 + square / 362880)))
        safe = x.masked_fill(small, 1.)
        sinc = torch.where(small, series, torch.sin(safe) / safe)
        return ((2. / self.cutoff) ** .5 * math.pi / self.cutoff * self.alpha
                * sinc / torch.nn.functional.softplus(self.beta).clamp_min(1e-8))


def packed_inputs(data, positions=None):
    """Validate packed all-H observations, preserving original directed edges."""
    z, pos, edges = data.z, data.pos if positions is None else positions, data.edge_index
    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(len(z), dtype=torch.long, device=z.device)
    if (z.ndim != 1 or z.dtype != torch.long or len(z) == 0
            or pos.shape != (len(z), 3) or pos.dtype not in (torch.float32, torch.float64)
            or batch.shape != z.shape or batch.dtype != torch.long
            or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long
            or any(t.device != pos.device for t in (z, batch, edges))):
        raise ValueError("Raman requires packed FP32/diagnostic-FP64 all-H z/pos/edge_index/batch")
    if (not torch.isfinite(pos).all() or not torch.isin(z, z.new_tensor((1, 6, 7, 8, 9))).all()
            or batch.min() != 0 or (batch[1:] < batch[:-1]).any()
            or not torch.equal(batch.unique(), torch.arange(int(batch.max()) + 1, device=z.device))):
        raise ValueError("Invalid finite CHONF geometry or noncontiguous graph assignments")
    if edges.numel() and (edges.min() < 0 or edges.max() >= len(z)
            or (edges[0] == edges[1]).any() or (batch[edges[0]] != batch[edges[1]]).any()):
        raise ValueError("Invalid directed within-molecule nonself Raman edges")
    counts = torch.bincount(batch)
    starts = torch.cumsum(counts, 0) - counts
    local = torch.arange(len(z), device=z.device) - starts[batch]
    return z, pos, edges, batch, counts, local


def dense_inputs(z, pos, batch, counts, local):
    atoms = int(counts.max())
    valid = torch.arange(atoms, device=z.device)[None] < counts[:, None]
    numbers = z.new_zeros((len(counts), atoms)).index_put((batch, local), z)
    # index_put is differentiable; native Uni-Mol keeps full coordinate paths.
    coords = pos.new_zeros((len(counts), atoms, 3)).index_put((batch, local), pos)
    return unimol_inputs(dict(atomic_numbers=numbers, positions=coords, valid=valid))


def _linear(inputs, outputs):
    layer = nn.Linear(inputs, outputs)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def physical_stability_settings(value):
    """Only opt-in Raman models change geometry or output initialization."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Explicit versioned Raman stability settings required")
    version = value.get("format")
    if version not in ("raman_distance_resolution_v1", "raman_distance_resolution_v2"):
        raise ValueError("Unknown Raman stability version")
    scale_name = "initial_property_head_scale" if version.endswith("_v1") else "property_output_scale"
    if set(value) != {"format", "radial_distance_resolution_angstrom", scale_name}:
        raise ValueError("Explicit versioned Raman stability settings required")
    resolution = value["radial_distance_resolution_angstrom"]
    scale = value[scale_name]
    if (isinstance(resolution, bool) or isinstance(scale, bool)
            or not isinstance(resolution, (float, int)) or not isinstance(scale, (float, int))
            or not math.isfinite(resolution) or not math.isfinite(scale)
            or not 0. < resolution <= .5 or not 0. < scale <= 1.):
        raise ValueError("Invalid Raman resolution or head scale")
    return copy.deepcopy(value)


class RamanPhysicalModel(nn.Module):
    """Independent Hi, Hij or polar-derivative model, without a spectrum head."""

    def __init__(self, method, component, seed=42, *, stability=None):
        super().__init__()
        if method not in METHODS or component not in COMPONENTS:
            raise ValueError("Unknown Raman physical method/component")
        if type(seed) is not int or not 0 <= seed < 2 ** 63:
            raise ValueError("Raman seed must be an integer in [0,2**63)")
        self.method, self.component, self.seed = method, component, seed
        self.stability = physical_stability_settings(stability)
        self.property_output_scale = (float(self.stability["property_output_scale"])
            if self.stability is not None and "property_output_scale" in self.stability else 1.)
        self.initialization = dict(kind="random", seed=seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if True:
                o3 = detanet_o3()
                from e3nn.io import CartesianTensor
                self.molecule = HighOrderUniMolEncoder(512, dict(UNIMOL_SETTINGS))
                self.bridge = _linear(512, 128)
                self.irreps = o3.Irreps([(128, (l, (-1) ** l)) for l in (1, 2, 3)])
                self.spherical_irreps = o3.Irreps.spherical_harmonics(3, p=-1)[1:]
                self.radial = HighOrderBessel(32, 5.)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning,
                        message="The TorchScript type system doesn't support instance-level annotations.*",
                        module=r"torch\.jit\._check")
                    self.blocks = nn.ModuleList([
                        DetaNetInteraction(128, 32, 8, self.irreps, self.spherical_irreps, 0.)
                        for _ in range(3)])
                self.scalar_out = nn.Sequential(_linear(128, 128), Swish(128),
                                                _linear(128, 2 if component == "depolar" else 1))
                if component == "depolar":
                    # A genuine l=2e tensor plus scalar trace, author convention.
                    self.tensor_out = o3.Linear(self.irreps, "2e")
                    self.cartesian = CartesianTensor("ij=ji")
                    masses_vec = torch.zeros(max(ATOM_MASSES) + 1, dtype=torch.float32)
                    for z_k, m_v in ATOM_MASSES.items():
                        masses_vec[z_k] = float(m_v)
                    self.register_buffer("atom_masses", masses_vec)
        if self.stability is not None:
            self.molecule.gbf.distance_resolution_angstrom = float(
                self.stability["radial_distance_resolution_angstrom"])
            if "initial_property_head_scale" in self.stability:
                with torch.no_grad():
                    self.scalar_out[-1].weight.mul_(self.stability["initial_property_head_scale"])
                    if component == "depolar":
                        for parameter in self.tensor_out.parameters():
                            parameter.mul_(self.stability["initial_property_head_scale"])

    def _apply(self, function, recurse=True):
        super()._apply(function, recurse=recurse)
        return self

    def initialize_jepa(self, checkpoint=SOURCE_CHECKPOINT, *, expected_sha256=SOURCE_SHA256):
        if self.method != "jepa" or self.initialization["kind"] != "random":
            raise ValueError("Only a fresh JEPA Raman model can receive source weights")
        state, _, provenance = _verified_source(checkpoint, expected_sha256)
        selected = _selected_state(state, "online.molecule.", self.molecule,
                                   omitted_prefixes=("global_adapter.",))
        self.molecule.load_state_dict(selected, strict=True)
        gauge = self.molecule.apply_key_bias_gauge("verified_pretraining_initialization")
        self.initialization = dict(provenance, kind="six_modal_jepa_native_unimol",
            transferred_tensors=len(selected), new_modules=["bridge", "radial", "blocks", "property_heads"],
            omitted_modules=["cross", "global_adapter", "spectral_encoders", "EMA"],
            input_shift="no_H_source_to_observed_all_H_downstream",
            initial_weight_gauge_transform=gauge)
        return copy.deepcopy(self.initialization)

    def base_properties(self, data, positions=None):
        """JEPA graph energy [B] or symmetric polarizability [B,3,3].

        Exposed for coordinate finite differences and invariance checks. The
        reference intentionally retains its own unmodified derivative code.
        """
        if self.method != "jepa":
            raise ValueError("Original author reference owns its derivative implementation")
        z, pos, edges, batch, counts, local = packed_inputs(data, positions)
        atom_inputs = dense_inputs(z, pos, batch, counts, local)
        encoding = self.molecule(atom_inputs, native_only=True)
        scalar = self.bridge(encoding.tokens[atom_inputs["valid"]])
        tensor = scalar.new_zeros((len(z), self.irreps.dim))
        source, target = edges
        direction = pos[target] - pos[source]
        squares = direction.square().sum(-1)
        if (squares <= 0).any():
            raise ValueError("Coincident distinct atoms cannot define physical Raman geometry")
        distance = squares.sqrt()
        o3 = detanet_o3()
        spherical = o3.spherical_harmonics(self.spherical_irreps, direction,
                                          normalize=True, normalization="component")
        radial = self.radial(distance)
        for block in self.blocks:
            scalar, tensor = block(scalar, tensor, radial, spherical, (source, target))
        atom_scalars = self.scalar_out(scalar)
        if self.component != "depolar":
            potential = atom_scalars[:, 0].new_zeros(len(counts)).index_add(0, batch, atom_scalars[:, 0])
            return potential * self.property_output_scale if self.property_output_scale != 1. else potential
        # Matching the author's scalar+traceless l=2 construction and observed
        # all-H center of mass, including derivatives of that center.
        masses = self.atom_masses[z, None]
        center = (pos.new_zeros((len(counts), 3)).index_add(0, batch, pos * masses)
                  / pos.new_zeros((len(counts), 1)).index_add(0, batch, masses))
        relative = pos - center[batch]
        anisotropic = (self.tensor_out(tensor)
                       + o3.spherical_harmonics("2e", relative, normalize=False)
                       * atom_scalars[:, :1])
        per_atom = self.cartesian.to_cartesian(torch.cat((atom_scalars[:, 1:], anisotropic), dim=-1))
        polar = per_atom.new_zeros((len(counts), 3, 3)).index_add(0, batch, per_atom)
        return polar * self.property_output_scale if self.property_output_scale != 1. else polar

    def forward(self, data, *, create_graph=True):
        return forward_component(self, data, create_graph=create_graph)

    def metadata(self):
        result = dict(format=FORMAT, method=self.method, component=self.component, seed=self.seed,
            initialization=copy.deepcopy(self.initialization), author=copy.deepcopy(self.author),
            architecture=(dict(unimol=copy.deepcopy(UNIMOL_SETTINGS), bridge=[512, 128],
                geometry_blocks=3, width=128, max_degree=3, radial=32, heads=8, cutoff=5.,
                dropout=0., atom_input="observed_all_H_CHONF", frozen_backbone=False,
                latent_detach=False, coordinate_policy="exact_positive_distances_mask_zero_before_sqrt_v1",
                radial_policy="analytic_sinc_Taylor_order8_for_abs_argument_below_0.05_v1",
                key_bias_gauge=self.molecule.key_bias_gauge_metadata())
                if self.method == "jepa" else dict(kind="unchanged_original_author_DetaNet",
                    features=128, blocks=3, max_degree=3, radial=32, heads=8)),
            derivative=("exact_global_E_coordinate_Hessian; chain_rule_through_UniMol_and_geometry_blocks"
                if self.method == "jepa" and self.component != "depolar" else
                "negative_coordinate_Jacobian_of_summed_symmetric_polarizability"
                if self.method == "jepa" else "unchanged_author_split_coordinate_Hessian_or_polar_Jacobian"),
            outputs=dict(Hi="d2E/dR_i[a]dR_i[b], [N,3,3]",
                Hij="d2E/dR_j[a]dR_i[b], [E,3,3], original edge=(i,j)",
                depolar="-d_alpha[xx,yx,yy,zx,zy,zz]/dR, [N,3,6]"),
            derivative_difference="reference preserves author split-coordinate shortcut; JEPA global-coordinate features require exact Hessian",
            streaming=dict(default_policy=HESSIAN_STREAMING_POLICY,
                supported_policies=list(HESSIAN_STREAMING_POLICIES),
                shared_base_v2="one complete potential and first coordinate gradient; backward each second-gradient row with retain_graph=True; release row references before next row",
                recompute_per_row_v1="recompute complete potential and first coordinate gradient per row; independent backward without retain_graph",
                objective="unchanged elementwise MSE normalized by full target.numel",
                stop_gradient=False))
        if self.stability is not None:
            result["format"] = ("raman_exact_global_coordinate_properties_stable_v2"
                if "property_output_scale" in self.stability else "raman_exact_global_coordinate_properties_stable_v1")
            result["stability"] = copy.deepcopy(self.stability)
            result["stability_boundary"] = (
                "Raman-only smooth distance resolution and explicit physical-output scaling; "
                "full coordinate chain remains differentiable; no latent cache or independent teacher")
        return result


def make_raman_model(method, component, device="cpu", seed=42,
                     initialize=None, initialize_sha256=None, *, stability=None):
    model = RamanPhysicalModel(method, component, seed=seed, stability=stability)
    if initialize is not None:
        if initialize_sha256 is None:
            raise ValueError("Explicit Raman initialization requires an expected SHA256")
        model.initialize_jepa(initialize, expected_sha256=initialize_sha256)
    elif initialize_sha256 is not None:
        raise ValueError("SHA256 without an initialization checkpoint")
    return model.to(device)


def _fresh_positions(data):
    return data.pos.detach().clone().requires_grad_(True)


def _hessian_row(model, data, pos, component, slot, axis, create_graph):
    _, _, edges, batch, counts, local = packed_inputs(data, pos)
    energy = model.base_properties(data, pos)
    first = torch.autograd.grad(energy.sum(), pos, create_graph=True)[0]
    nodes = (local == slot).nonzero(as_tuple=True)[0]
    second = torch.autograd.grad(first[nodes, axis].sum(), pos,
        create_graph=create_graph, retain_graph=create_graph)[0]
    if component == "Hi":
        return second[nodes], nodes
    edge_indices = (local[edges[1]] == slot).nonzero(as_tuple=True)[0]
    return second[edges[0, edge_indices]], edge_indices


def forward_component(model, data, create_graph=True):
    """Full property tensor. Use streaming for realistic JEPA Hessian training.

    Evaluation still needs coordinate autograd even under an outer no_grad.
    create_graph=False only discards parameter derivative graphs *after* the
    required coordinate derivatives have been evaluated.
    """
    with torch.enable_grad(), torch.autocast(data.pos.device.type, enabled=False):
        pos = _fresh_positions(data)
        _, _, edges, batch, counts, local = packed_inputs(data, pos)
        if model.component == "depolar":
            polar = model.base_properties(data, pos)
            derivatives = [
                -torch.autograd.grad(polar[:, i, j].sum(), pos,
                    create_graph=create_graph, retain_graph=True)[0]
                for i, j in POLAR_COMPONENTS]
            result = torch.stack(derivatives, dim=-1)
        else:
            energy = model.base_properties(data, pos)
            first = torch.autograd.grad(energy.sum(), pos, create_graph=True)[0]
            size = len(pos) if model.component == "Hi" else edges.shape[1]
            result = pos.new_zeros((size, 3, 3))
            for slot in range(int(counts.max())):
                nodes = (local == slot).nonzero(as_tuple=True)[0]
                if model.component == "Hi":
                    indices, destinations = nodes, nodes
                else:
                    indices = (local[edges[1]] == slot).nonzero(as_tuple=True)[0]
                    destinations = edges[0, indices]
                if not len(indices):
                    continue
                rows = [torch.autograd.grad(first[nodes, axis].sum(), pos,
                        create_graph=create_graph, retain_graph=True)[0][destinations]
                        for axis in range(3)]
                result = result.index_copy(0, indices, torch.stack(rows, dim=1))
        expected = ((edges.shape[1], 3, 3) if model.component == "Hij" else
                    (len(pos), 3, 6) if model.component == "depolar" else (len(pos), 3, 3))
        if result.shape != expected or not torch.isfinite(result).all():
            raise FloatingPointError(f"Invalid Raman {model.component} prediction {tuple(result.shape)}")
        return result if create_graph else result.detach()


def iter_component_chunks(model, data, create_graph=True, *, policy=None):
    """Yield exact-MSE pieces, enabling one backward then free per Hessian row.

    For Hi/Hij JEPA, each dictionary has prediction[K,3], indices[K], axis and
    normalizer. Train with ``((prediction-target[indices,axis,:])**2).sum()
    / normalizer`` and backward *inside* the iteration; optimizer.step once
    after every piece. Respect ``chunk['retain_graph']`` in that backward: the
    default shares only the base/first-gradient graph across rows. The caller
    must release prediction/loss/chunk references after backward. The generator
    also drops its row references immediately when resumed, before computing
    another row. Parameter gradients must accumulate with create_graph=False
    (the ordinary backward default), and optimizer.step must follow exhaustion.

    ``indices=None`` means full-tensor output for reference and polar. Explicit
    policy='recompute_per_row_v1' restores the original independent row graphs
    for parity checks or a memory fallback. No optimizer action or backward is
    performed by this generator. The whole molecular coordinate chain remains
    differentiable for both policies.
    """
    policy = HESSIAN_STREAMING_POLICY if policy is None else policy
    if policy not in HESSIAN_STREAMING_POLICIES:
        raise ValueError(f"Unknown Raman Hessian streaming policy: {policy}")
    _, _, edges, _, counts, local = packed_inputs(data)
    if model.method != "jepa" or model.component == "depolar":
        prediction = forward_component(model, data, create_graph=create_graph)
        yield dict(prediction=prediction, indices=None, axis=None, normalizer=prediction.numel(),
                   retain_graph=False, streaming_policy="full_component")
        return
    size = len(data.z) if model.component == "Hi" else edges.shape[1]
    if not size:
        raise ValueError("Cannot train an empty Raman Hessian component")
    with torch.enable_grad(), torch.autocast(data.pos.device.type, enabled=False):
        if policy == "shared_base_v2":
            pos = _fresh_positions(data)
            energy = model.base_properties(data, pos)
            first = torch.autograd.grad(energy.sum(), pos, create_graph=True)[0]
        for slot in range(int(counts.max())):
            nodes = (local == slot).nonzero(as_tuple=True)[0]
            if model.component == "Hi":
                indices, destinations = nodes, nodes
            else:
                indices = (local[edges[1]] == slot).nonzero(as_tuple=True)[0]
                destinations = edges[0, indices]
            if not len(indices):
                continue
            for axis in range(3):
                if policy == "shared_base_v2":
                    second = torch.autograd.grad(first[nodes, axis].sum(), pos,
                        create_graph=create_graph, retain_graph=True)[0]
                    prediction = second[destinations]
                else:
                    pos = _fresh_positions(data)
                    prediction, indices = _hessian_row(model, data, pos, model.component,
                                                       slot, axis, create_graph)
                if not torch.isfinite(prediction).all():
                    raise FloatingPointError("Nonfinite streamed Raman Hessian row")
                yield dict(prediction=prediction if create_graph else prediction.detach(),
                           indices=indices, axis=axis, normalizer=size * 9,
                           retain_graph=(policy == "shared_base_v2" and create_graph),
                           streaming_policy=policy)
                # Autograd parents do not hold their child derivative branches.
                # With ordinary non-differentiable parameter.grad accumulation,
                # dropping these row tensors frees their saved third-order
                # intermediates while preserving the shared first-gradient DAG.
                del prediction
                if policy == "shared_base_v2":
                    del second
