"""SpectJEPA all-hydrogen 3D Uni-Mol UV--Vis forward simulation model."""
from __future__ import annotations

import copy
import torch
from torch import nn

from .detanet_optical_readout import DetaNetUVReadout
from .optical_models import SOURCE_CHECKPOINT, SOURCE_SHA256, _selected_state, _verified_source
from .unimol_encoder import SYMBOLS, UniMolEncoder

FORMAT = "spectjepa_uv_models_v1"
METHODS = ("jepa",)
UNIMOL_SETTINGS = dict(kind="unimol_v1", width=512, layers=15, heads=64, ffn_dim=2048, dropout=0.0)
ALLOWED_Z = (1, 6, 7, 8, 9)


def validate_geometry(inputs):
    if not isinstance(inputs, dict) or set(inputs) != {"atomic_numbers", "positions", "valid"}:
        raise ValueError("UV model requires atomic_numbers, positions and valid")
    z, xyz, valid = (inputs[k] for k in ("atomic_numbers", "positions", "valid"))
    if (
        z.ndim != 2
        or valid.shape != z.shape
        or xyz.shape != (*z.shape, 3)
        or valid.dtype != torch.bool
        or z.dtype != torch.long
        or not xyz.is_floating_point()
        or len(z) < 1
        or not valid.any(1).all()
    ):
        raise ValueError("Invalid dense all-hydrogen molecular batch")
    if not ((z[valid][:, None] == z.new_tensor(ALLOWED_Z)).any(-1)).all():
        raise ValueError("Only CHONF atoms are supported on QM9S UV--Vis")
    if not torch.isfinite(xyz[valid]).all():
        raise ValueError("Nonfinite valid molecular coordinates")
    expected = torch.arange(z.shape[1], device=z.device)[None] < valid.sum(1)[:, None]
    if not torch.equal(valid, expected):
        raise ValueError("Molecular padding must be contiguous on the right")
    return z, xyz.masked_fill(~valid[..., None], 0.0), valid


def unimol_inputs(inputs):
    z, xyz, valid = validate_geometry(inputs)
    table = z.new_full((10,), 1)
    for atomic_number, symbol in ((1, "H"), (6, "C"), (7, "N"), (8, "O"), (9, "F")):
        table[atomic_number] = SYMBOLS.index(symbol)
    tokens = table[z.masked_fill(~valid, 0)].masked_fill(~valid, 2)
    return dict(tokens=tokens, positions=xyz, valid=valid)


class AlignedUVModel(nn.Module):
    """SpectJEPA 3D molecular backbone coupled to atomwise UV--Vis readout."""

    def __init__(self, method="jepa", seed=42):
        super().__init__()
        if method != "jepa":
            raise ValueError(f"Unsupported UV method: {method}; only 'jepa' is included")
        self.method, self.seed = "jepa", int(seed)
        self.initialization = {"kind": "random", "seed": self.seed}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.readout = DetaNetUVReadout(input_dim=512)
            self.molecule = UniMolEncoder(512, dict(UNIMOL_SETTINGS))
            self.architecture = {
                "kind": "spectjepa_unimol_all_h_uv_readout",
                "unimol": copy.deepcopy(UNIMOL_SETTINGS),
                "readout": self.readout.metadata(),
            }

    def forward(self, inputs):
        prepared = unimol_inputs(inputs)
        encoding = self.molecule(prepared, native_only=True)
        output = self.readout(encoding.tokens, prepared["valid"])
        if output.shape != (inputs["valid"].shape[0], 240):
            raise ValueError("UV model did not return [batch, 240]")
        return output

    def initialize_jepa(self, checkpoint=SOURCE_CHECKPOINT, *, expected_sha256=SOURCE_SHA256):
        if self.initialization["kind"] != "random":
            raise ValueError("JEPA initialization is explicit and may occur only once")
        state, _, provenance = _verified_source(checkpoint, expected_sha256)
        selected = _selected_state(state, "online.molecule.", self.molecule, omitted_prefixes=("global_adapter.",))
        self.molecule.load_state_dict(selected, strict=True)
        self.initialization = dict(provenance, kind="jepa_native_online_unimol", transferred_tensors=len(selected))
        return copy.deepcopy(self.initialization)

    def metadata(self):
        return {
            "format": FORMAT,
            "method": self.method,
            "seed": self.seed,
            "architecture": copy.deepcopy(self.architecture),
            "initialization": copy.deepcopy(self.initialization),
        }
