"""Arbitrary-subset (1->4) SECS multimodal retrieval and controlled self.cross ablations.

Standalone module that reuses certified SECS raw inputs and SIX-PM online encoders
read-only without altering any existing SHA-pinned pretraining or retrieval file.

Contract compliance (AGENTS.md):
- Query branch receives visible spectra ONLY; candidate branch receives molecule ONLY.
- Missing modalities ([O]), artificial target hiding ([H] on molecule), and atom
  padding remain strictly distinct.
- No fixed learned-embedding disk cache is ever created or read.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import yaml

from .data import sha256
from .ir_retrieval import checked, symmetric_loss
from .model import transformer
from .preprocessing import rasterize_hsqc_peaks
from .retrieval_cache import capture_rng_state, restore_buffers, restore_rng_state, snapshot_buffers
from .secs_encoders import SECSEncoder
from .secs_spectra_data import (
    BINARY_REPRESENTATION,
    FORMAT,
    HSQC_FIELDS,
    MODALITIES,
    SPLITS,
    validate_input_provenance,
)
from .secs_spectra_model import validate_carbon_source_spec
from .unimol_encoder import UniMolEncoder
from .unimol_secs import conformer_input


PROTOCOL_FORMAT = "secs_cross_multimodal_retrieval_v1"
# MODALITIES from secs_spectra_data is ('ir', 'h_nmr', 'c_nmr', 'hsqc') -> indices (0, 1, 2, 3).
ACTIVE_SIX_NAMES = ("molecule", "ir", "h_nmr", "c_nmr", "hsqc")
SIX_MODALITIES_EXPECTED = ("molecule", "ms", "ir", "h_nmr", "c_nmr", "hsqc")
SIX_ACTIVE_SLOTS = (0, 2, 3, 4, 5)

# Canonical presentation order of all 15 non-empty subsets (grouped by cardinality 1 -> 2 -> 3 -> 4).
ALL_SUBSETS_15 = (
    ("ir",),
    ("c_nmr",),
    ("h_nmr",),
    ("hsqc",),
    ("ir", "c_nmr"),
    ("ir", "h_nmr"),
    ("ir", "hsqc"),
    ("c_nmr", "h_nmr"),
    ("c_nmr", "hsqc"),
    ("h_nmr", "hsqc"),
    ("ir", "c_nmr", "h_nmr"),
    ("ir", "c_nmr", "hsqc"),
    ("ir", "h_nmr", "hsqc"),
    ("c_nmr", "h_nmr", "hsqc"),
    ("ir", "c_nmr", "h_nmr", "hsqc"),
)


def subset_key(subset: tuple[str, ...]) -> str:
    return "+".join(subset)


def subset_to_mask(subset: tuple[str, ...]) -> np.ndarray:
    mask = np.zeros(len(MODALITIES), dtype=np.bool_)
    for name in subset:
        mask[MODALITIES.index(name)] = True
    if not mask.any():
        raise ValueError("Subset must be non-empty")
    return mask


def mask_to_bits(mask: np.ndarray) -> int:
    bits = 0
    for idx, flag in enumerate(mask):
        if bool(flag):
            bits |= 1 << idx
    return bits


def bits_to_mask(bits: int) -> np.ndarray:
    if not 0 < int(bits) < (1 << len(MODALITIES)):
        raise ValueError(f"Subset bits must be in 1..15, got {bits}")
    return np.array([bool((int(bits) >> idx) & 1) for idx in range(len(MODALITIES))], dtype=np.bool_)


SUBSET_KEYS_15 = tuple(subset_key(s) for s in ALL_SUBSETS_15)
SUBSET_MASKS_15 = {subset_key(s): subset_to_mask(s) for s in ALL_SUBSETS_15}


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        schema = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update(schema.encode() + b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def full_rng_state(devices=None):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": capture_rng_state(devices),
    }


def restore_full_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    restore_rng_state(state["torch"])


def _projection_head(input_width: int, output_width: int, seed: int) -> nn.Sequential:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, output_width))


def sample_epoch_subset_bits(
    availability: np.ndarray,
    order: list[int],
    seed: int,
    epoch: int,
    *,
    global_batch: int = 0,
    batch_per_rank: int = 0,
    single_prob: float = 0.5,
) -> list[tuple[int, int]]:
    """Sample balanced 1->4 visible spectrum subsets strictly within true availability.

    Default policy (single_prob=0.5):
    - 50% single-spectrum queries (uniform over available modalities -> 12.5% each when all 4 exist)
    - 50% multi-spectrum queries (stratified equally across sizes {2, 3, 4} -> 16.7% each,
      giving exact 50.0% marginal visibility for every individual spectrum!).
    Unavailable modalities (availability[row, m] == False) can NEVER be sampled.
    """
    if availability.ndim != 2 or availability.shape[1] != len(MODALITIES):
        raise ValueError("availability must have shape (N, 4)")
    gen = np.random.Generator(np.random.PCG64(int(seed) * 10007 + int(epoch) * 97 + 13))
    pairs: list[tuple[int, int]] = []
    for row in order:
        avail_idx = np.flatnonzero(availability[row])
        k_max = len(avail_idx)
        if k_max == 0:
            raise ValueError(f"Training row {row} has zero available spectra")
        if k_max == 1 or gen.random() < single_prob:
            chosen = avail_idx[int(gen.integers(0, k_max))]
            bits = 1 << int(chosen)
        else:
            target_size = min(int(gen.integers(2, 5)), k_max)
            chosen_arr = gen.choice(avail_idx, size=target_size, replace=False)
            bits = 0
            for c in chosen_arr:
                bits |= 1 << int(c)
        pairs.append((int(row), int(bits)))

    # Ensure every rank's local batch exercises all available modalities when per_rank >= 4.
    if global_batch > 0 and batch_per_rank >= len(MODALITIES):
        n_batches = len(pairs) // global_batch
        world = global_batch // batch_per_rank
        for b in range(n_batches):
            for r in range(world):
                start = b * global_batch + r * batch_per_rank
                end = start + batch_per_rank
                present_bits = 0
                for _, bits in pairs[start:end]:
                    present_bits |= bits
                for m_idx in range(len(MODALITIES)):
                    bit = 1 << m_idx
                    if not (present_bits & bit):
                        for pos in range(start, end):
                            row_id, old_bits = pairs[pos]
                            if availability[row_id, m_idx]:
                                pairs[pos] = (row_id, old_bits | bit)
                                break
    return pairs


class MultiSpectrumDataset(Dataset):
    """Aligned clean SECS 4-spectrum + Uni-Mol conformer dataset without embedding caches."""

    def __init__(self, config: dict, split: str, limit: int = 0):
        if split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        data_root = Path(config["data_root"])
        input_index = Path(config["input_index"])
        self.root = input_index if input_index.is_absolute() else data_root / input_index
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if config.get("c_nmr_representation") != BINARY_REPRESENTATION:
            raise ValueError("Multimodal SIX-PM retrieval requires certified binary512 C-NMR")
        validate_input_provenance(config, self.provenance, group="jepa", modality="c_nmr")
        if any(self.provenance["pretraining_eval_overlap"].values()):
            raise ValueError("Pretraining/evaluation zero-overlap audit failed")

        self.ir_root = Path(self.provenance["ir_index"])
        configured_ir = (
            Path(config["ir_index"])
            if Path(config.get("ir_index", self.ir_root)).is_absolute()
            else data_root / config.get("ir_index", self.ir_root)
        ).resolve()
        if configured_ir != self.ir_root.resolve():
            raise ValueError("Configured ir_index differs from certified provenance")
        if sha256(self.ir_root / "provenance.json") != self.provenance["ir_provenance_sha256"]:
            raise ValueError("Original IR provenance SHA256 changed")

        metadata_path = self.ir_root / f"{split}.parquet"
        if sha256(metadata_path) != self.provenance["ir_artifacts"][metadata_path.name]:
            raise ValueError(f"Original IR {split} metadata SHA256 changed")

        self.split = split
        full_frame = pd.read_parquet(metadata_path)
        prepared_count = int(self.provenance["counts"][split]["rows"])
        original_count = int(self.provenance.get("original_counts", {}).get(split, len(full_frame)))
        if len(full_frame) != original_count or not 0 < prepared_count <= original_count:
            raise ValueError("Prepared input counts differ from original IR rows")
        if prepared_count != original_count and not self.provenance.get("bounded_preparation", False):
            raise ValueError("Truncated input index is not declared bounded")
        full_frame = full_frame.iloc[:prepared_count].copy()

        suffix = "common" if config.get("availability_profile", "common_legacy") == "common_legacy" else "shift"
        avail_raw = np.asarray(np.load(self.root / f"{split}_availability_{suffix}.npy", mmap_mode="r"), dtype=np.bool_)
        if avail_raw.shape != (prepared_count, len(MODALITIES)):
            raise ValueError("Availability mask shape mismatch")
        if split != "train" and not avail_raw.all():
            raise ValueError(f"Held-out {split} split must have 100% 4-spectrum availability")

        valid_rows = avail_raw.any(axis=1)
        self.positions = np.flatnonzero(valid_rows)
        if limit:
            self.positions = self.positions[: int(limit)]
        self.availability = avail_raw[self.positions].copy()
        self.frame = full_frame.iloc[self.positions].reset_index(drop=True)

        self.ir_values = np.load(self.ir_root / f"{split}_ir.npy", mmap_mode="r")
        self.h_values = np.load(self.root / f"{split}_h_nmr.npy", mmap_mode="r")
        self.c_values = np.load(self.root / f"{split}_c_nmr_binary.npy", mmap_mode="r")
        if self.c_values.shape != (prepared_count, 512) or self.c_values.dtype != np.uint8:
            raise ValueError("Certified binary512 C-NMR array shape/dtype mismatch")
        self.hsqc_offsets = np.load(self.root / f"{split}_hsqc_offsets.npy", mmap_mode="r")
        self.hsqc_peaks = np.load(self.root / f"{split}_hsqc_peaks.npy", mmap_mode="r")

        self.connection = None
        self.connection_pid = None
        self.conformer_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.frame)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(connection=None, connection_pid=None, conformer_cache=OrderedDict())
        return state

    def _load_conformer(self, smiles: str, record_id: str) -> dict[str, np.ndarray]:
        pid = os.getpid()
        if self.connection is None or self.connection_pid != pid:
            if self.connection is not None:
                self.connection.close()
            self.connection = sqlite3.connect(f"file:{self.ir_root}/conformers.sqlite?mode=ro", uri=True)
            self.connection_pid = pid
            self.conformer_cache.clear()
        if smiles not in self.conformer_cache:
            found = self.connection.execute("SELECT payload FROM conformers WHERE smiles=?", (smiles,)).fetchone()
            if found is None:
                raise ValueError(f"Missing conformer for {record_id}")
            self.conformer_cache[smiles] = conformer_input(found[0])
            while len(self.conformer_cache) > 1024:
                self.conformer_cache.popitem(last=False)
        self.conformer_cache.move_to_end(smiles)
        return {k: v.copy() for k, v in self.conformer_cache[smiles].items()}

    def _load_modality(self, m_name: str, position: int) -> np.ndarray:
        if m_name == "ir":
            arr = np.asarray(self.ir_values[position], dtype=np.float32).copy()
        elif m_name == "h_nmr":
            arr = np.asarray(self.h_values[position], dtype=np.float32).copy()
        elif m_name == "c_nmr":
            arr = np.asarray(self.c_values[position], dtype=np.float32).copy()
        elif m_name == "hsqc":
            start, end = self.hsqc_offsets[position : position + 2]
            peaks = [dict(zip(HSQC_FIELDS, p)) for p in self.hsqc_peaks[start:end]]
            arr = rasterize_hsqc_peaks(peaks, resolution=512, augment=False)
        else:
            raise ValueError(f"Unknown modality: {m_name}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite raw spectrum for {m_name} at position {position}")
        return arr

    def __getitem__(self, item):
        if isinstance(item, tuple):
            index, bits = int(item[0]), int(item[1])
            mask = bits_to_mask(bits)
            avail = self.availability[index]
            if (mask & ~avail).any():
                raise ValueError(f"Requested unavailable spectrum at dataset index {index}")
        else:
            index = int(item)
            mask = self.availability[index].copy()
            if not mask.any():
                raise ValueError(f"Dataset index {index} has no available spectra")

        row = self.frame.iloc[index]
        position = int(self.positions[index])
        mol = self._load_conformer(row.smiles, str(row.record_id))
        # Load ONLY visible spectra so hidden/missing spectra never leave disk!
        spectra = {}
        for m_idx, m_name in enumerate(MODALITIES):
            if mask[m_idx]:
                spectra[m_name] = self._load_modality(m_name, position)
        return mol, spectra, mask, index


class MultiSpectrumCollator:
    """Pack Uni-Mol conformers and sparse visible-only spectra without unobserved leakage."""

    def __call__(self, rows):
        mols, spec_dicts, masks, indices = zip(*rows)
        batch_size = len(mols)
        max_atoms = max(len(x["tokens"]) for x in mols)
        mol_inputs = {
            "tokens": torch.full((batch_size, max_atoms), 2, dtype=torch.long),
            "positions": torch.zeros((batch_size, max_atoms, 3), dtype=torch.float32),
            "valid": torch.zeros((batch_size, max_atoms), dtype=torch.bool),
        }
        for i, mol in enumerate(mols):
            n = len(mol["tokens"])
            mol_inputs["tokens"][i, :n] = torch.from_numpy(mol["tokens"])
            mol_inputs["positions"][i, :n] = torch.from_numpy(mol["positions"])
            mol_inputs["valid"][i, :n] = torch.from_numpy(mol["valid"])

        visible_mask = torch.from_numpy(np.stack(masks, axis=0))
        packed_spectra = {}
        for m_idx, m_name in enumerate(MODALITIES):
            row_to_pos = torch.full((batch_size,), -1, dtype=torch.long)
            values_list = []
            for i, sd in enumerate(spec_dicts):
                if bool(visible_mask[i, m_idx]):
                    row_to_pos[i] = len(values_list)
                    values_list.append(sd[m_name])
                elif m_name in sd:
                    raise AssertionError("Hidden spectrum was unexpectedly present in sample dict")
            if values_list:
                values_tensor = torch.from_numpy(np.stack(values_list, axis=0))
            else:
                empty_shape = (0, 512, 512) if m_name == "hsqc" else (
                    (0, 1600) if m_name == "ir" else ((0, 10000) if m_name == "h_nmr" else (0, 512))
                )
                values_tensor = torch.empty(empty_shape, dtype=torch.float32)
            packed_spectra[m_name] = {"values": values_tensor, "row_to_pos": row_to_pos}

        return mol_inputs, packed_spectra, visible_mask, torch.tensor(indices, dtype=torch.long)


def move_batch_to_device(mol_inputs, packed_spectra, visible_mask, device):
    mol_dev = {k: v.to(device, non_blocking=True) for k, v in mol_inputs.items()}
    spec_dev = {
        m_name: {
            "values": item["values"].to(device, non_blocking=True),
            "row_to_pos": item["row_to_pos"].to(device, non_blocking=True),
        }
        for m_name, item in packed_spectra.items()
    }
    return mol_dev, spec_dev, visible_mask.to(device, non_blocking=True)


def slice_microbatch(mol_inputs, packed_spectra, visible_mask, start: int, end: int):
    valid_slice = mol_inputs["valid"][start:end]
    max_atoms = max(1, int(valid_slice.sum(dim=1).max().item()))
    mb_mol = {
        "tokens": mol_inputs["tokens"][start:end, :max_atoms],
        "positions": mol_inputs["positions"][start:end, :max_atoms],
        "valid": valid_slice[:, :max_atoms],
    }
    mb_mask = visible_mask[start:end]
    mb_specs = {}
    for m_idx, m_name in enumerate(MODALITIES):
        pos = packed_spectra[m_name]["row_to_pos"][start:end]
        active = mb_mask[:, m_idx]
        active_pos = pos[active]
        if (active_pos < 0).any():
            raise RuntimeError(f"Missing packed spectrum entry for visible {m_name}")
        mb_specs[m_name] = packed_spectra[m_name]["values"][active_pos]
    return mb_mol, mb_specs, mb_mask


def validate_pretraining_source(config: dict, data_provenance: dict, checkpoint: dict) -> dict:
    control = checkpoint.get("training_control", {})
    if not isinstance(control, dict) or control.get("bounded_execution_check", False) is not False:
        raise ValueError("Bounded-check pretraining checkpoint cannot initialize retrieval")
    if checkpoint.get("format") != "dual_jepa_v1":
        raise ValueError("Expected dual_jepa_v1 pretraining checkpoint")
    state = checkpoint.get("model")
    expected_updates = int(config["jepa_expected_updates"])
    if not isinstance(state, dict) or int(state.get("updates", -1)) != expected_updates:
        raise ValueError(f"Expected {expected_updates} pretraining updates, got {state.get('updates') if isinstance(state, dict) else None}")

    source_cfg_path = checked(Path(config["jepa_config"]), config["jepa_config_sha256"])
    source_model = yaml.safe_load(source_cfg_path.read_text())["model"]
    saved_model = checkpoint.get("config", {}).get("model", {})
    strip = lambda d: {k: v for k, v in d.items() if k != "pretraining_view_recompute"}
    if strip(saved_model) != strip(source_model):
        raise ValueError("Checkpoint model architecture/input specification differs from pinned jepa_config")
    if tuple(source_model["modalities"].keys()) != SIX_MODALITIES_EXPECTED:
        raise ValueError("Expected six-modality SIX-PM architecture")
    validate_carbon_source_spec(source_model, checkpoint)

    jepa_index_rel = config.get("jepa_input_index", "secs_cnmr_consistent_v1_20261016/unimol_inputs")
    jepa_prov_path = Path(config["data_root"]) / jepa_index_rel / "provenance.json"
    jepa_prov_sha = sha256(jepa_prov_path)
    jepa_prov = json.loads(jepa_prov_path.read_text())
    if jepa_prov_sha != checkpoint.get("data_sha256"):
        raise ValueError("Checkpoint data_sha256 differs from pinned pretraining input provenance")
    if data_provenance["pretraining_index_sha256"] != jepa_prov["source_index_sha256"]:
        raise ValueError("Downstream exclusion audit and pretraining source_index_sha256 differ")

    return {
        "architecture_path": str(source_cfg_path),
        "architecture_sha256": config["jepa_config_sha256"],
        "checkpoint_path": str(config["jepa_checkpoint"]),
        "checkpoint_sha256": config["jepa_checkpoint_sha256"],
        "verified_updates": expected_updates,
        "pretraining_input_provenance": str(jepa_prov_path),
        "pretraining_data_sha256": jepa_prov_sha,
        "source_index_sha256": jepa_prov["source_index_sha256"],
    }


def build_six_pm_encoders(source_model: dict, *, activation_checkpointing: bool = True) -> nn.ModuleDict:
    """Build active SIX-PM online encoders keeping global_adapter and project intact."""
    latent = int(source_model["latent"])
    if latent != 512:
        raise ValueError("SIX-PM multimodal retrieval expects 512-D latent space")
    encoders = {}
    mol_settings = dict(source_model["encoder_configs"]["molecule"])
    if mol_settings.get("global_adapter") != "mlp_v1":
        raise ValueError("SIX-PM molecule encoder must retain global_adapter=mlp_v1")
    encoders["molecule"] = UniMolEncoder(latent, mol_settings)
    for m_name in MODALITIES:
        spec_settings = dict(source_model["encoder_configs"][m_name])
        if not activation_checkpointing:
            spec_settings["activation_checkpointing"] = False
        encoders[m_name] = SECSEncoder(m_name, source_model["modalities"][m_name], latent, spec_settings)
    return nn.ModuleDict(encoders)


def load_six_pm_encoders_strict(encoders: nn.ModuleDict, state: dict) -> dict:
    loaded = {}
    for name, module in encoders.items():
        prefix = f"online.{name}."
        selected = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        module.load_state_dict(selected, strict=True)
        loaded[name] = {
            "tensors": len(selected),
            "parameters": sum(p.numel() for p in module.parameters()),
            "state_sha256": state_digest(module.state_dict()),
        }
    return loaded


def encode_clean_modalities(
    encoders: nn.ModuleDict,
    mol_inputs: dict[str, torch.Tensor],
    mb_specs: dict[str, torch.Tensor],
    mb_mask: torch.Tensor,
    *,
    deterministic_encoders: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode structure -> (B, 512) and visible spectra ONLY -> (B, 4, 512).

    Non-visible spectra are never passed through any encoder; their placeholder slots
    remain exact zeros and are masked out in readout.
    """
    modes = [(m, m.training) for m in encoders.modules()] if deterministic_encoders else []
    try:
        if deterministic_encoders:
            encoders.eval()
        mol_latent = encoders["molecule"](mol_inputs).global_latent
        b = len(mb_mask)
        spec_latents = mol_latent.new_zeros((b, len(MODALITIES), mol_latent.size(-1)))
        for m_idx, m_name in enumerate(MODALITIES):
            active = mb_mask[:, m_idx]
            if active.any():
                raw = mb_specs[m_name]
                if len(raw) != int(active.sum().item()):
                    raise ValueError(f"Packed {m_name} length mismatch")
                formatted = raw[:, None]
                out = encoders[m_name]({"values": formatted}).global_latent
                spec_latents[active, m_idx] = out.to(spec_latents.dtype)
        return mol_latent, spec_latents
    finally:
        for m, training in modes:
            m.training = training


class CrossReadout(nn.Module):
    """Exact DualJEPA self.cross + cross_out[molecule] readout for 1->4 spectra -> molecule.

    Matches DualJEPA.predict_cross(full, visible, targets={molecule}) bit-for-bit:
    - Token 0: cross_cls (valid=True)
    - Token 1: [H]_molecule = molecule_hidden_embedding + modality_embedding[0] (valid=True)
    - Tokens 2..5: spec_latents[:, m] + modality_embedding[m+1] when visible_mask[:, m] is True;
      when False (unselected or genuinely missing [O]), zeroed BEFORE embedding addition AND
      excluded from attention via src_key_padding_mask=True!
    """

    def __init__(
        self,
        source_model: dict,
        *,
        head_seed: int,
        cross_init: str = "pretrained",
        cross_seed: int = 7042,
        checkpoint_state: dict | None = None,
    ):
        super().__init__()
        if cross_init not in ("pretrained", "random"):
            raise ValueError(f"Unsupported cross_init: {cross_init}")
        self.cross_init = cross_init
        latent = int(source_model["latent"])
        heads = int(source_model["heads"])
        layers = int(source_model.get("cross_layers", 4))
        dropout = float(source_model["dropout"])

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cross_seed))
            self.cross = transformer(latent, heads, layers, dropout)
            self.modality_embedding = nn.Parameter(torch.randn(len(ACTIVE_SIX_NAMES), latent) * 0.02)
            self.molecule_hidden_embedding = nn.Parameter(torch.randn(1, latent) * 0.02)
            self.cross_cls = nn.Parameter(torch.randn(1, 1, latent) * 0.02)
            self.molecule_cross_out = nn.Linear(latent, latent)

        self.cls_gate = nn.Parameter(torch.zeros(latent))
        self.candidate_head = _projection_head(latent, latent, int(head_seed) + 17)
        self.query_head = _projection_head(latent, latent, int(head_seed) + 31)

        if cross_init == "pretrained" and checkpoint_state is not None:
            self.load_pretrained_cross(checkpoint_state)

    @torch.no_grad()
    def load_pretrained_cross(self, state: dict) -> dict:
        cross_state = {k[len("cross.") :]: v for k, v in state.items() if k.startswith("cross.")}
        self.cross.load_state_dict(cross_state, strict=True)
        mol_out_state = {k[len("cross_out.0.") :]: v for k, v in state.items() if k.startswith("cross_out.0.")}
        self.molecule_cross_out.load_state_dict(mol_out_state, strict=True)
        slots = list(SIX_ACTIVE_SLOTS)
        if state["modality_embedding"].shape != (len(SIX_MODALITIES_EXPECTED), self.modality_embedding.size(1)):
            raise ValueError("Unexpected source modality_embedding shape")
        if state["hidden_embedding"].shape != (len(SIX_MODALITIES_EXPECTED), self.modality_embedding.size(1)):
            raise ValueError("Unexpected source hidden_embedding shape")
        self.modality_embedding.copy_(state["modality_embedding"][slots])
        self.molecule_hidden_embedding.copy_(state["hidden_embedding"][0:1])
        self.cross_cls.copy_(state["cross_cls"])
        return {
            "cross_tensors": len(cross_state),
            "cross_state_sha256": state_digest(self.cross.state_dict()),
            "molecule_cross_out_sha256": state_digest(self.molecule_cross_out.state_dict()),
        }

    def raw_cross_prediction(self, spec_latents: torch.Tensor, visible_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if visible_mask.ndim != 2 or visible_mask.size(1) != len(MODALITIES):
            raise ValueError("visible_mask must have shape (B, 4)")
        if not visible_mask.any(dim=1).all():
            raise ValueError("Query retrieval requires at least one visible spectrum per row")
        b, _, d = spec_latents.shape
        mol_tok = (self.molecule_hidden_embedding + self.modality_embedding[0:1]).expand(b, 1, d)
        clean_specs = torch.where(visible_mask[..., None], spec_latents, spec_latents.new_zeros(()))
        spec_tok = clean_specs + self.modality_embedding[1:][None, :, :]
        cls_tok = self.cross_cls.expand(b, 1, d)
        tokens = torch.cat([cls_tok, mol_tok, spec_tok], dim=1)
        valid = F.pad(visible_mask, (2, 0), value=True)
        encoded = self.cross(tokens, src_key_padding_mask=~valid)
        mol_pred = self.molecule_cross_out(encoded[:, 1])
        cls_out = encoded[:, 0]
        return mol_pred, cls_out

    def encode_candidates(self, mol_latent: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.candidate_head(mol_latent).float(), dim=-1)

    def fuse_spectra(self, spec_latents: torch.Tensor, visible_mask: torch.Tensor) -> torch.Tensor:
        mol_pred, cls_out = self.raw_cross_prediction(spec_latents, visible_mask)
        fused = mol_pred + self.cls_gate * cls_out
        return F.normalize(self.query_head(fused).float(), dim=-1)

    def forward(self, mol_latent: torch.Tensor, spec_latents: torch.Tensor, visible_mask: torch.Tensor):
        return self.encode_candidates(mol_latent), self.fuse_spectra(spec_latents, visible_mask)


class MeanPoolReadout(nn.Module):
    """Cross-free baseline readout: independent per-modality adapters + visible mean pooling."""

    def __init__(self, source_model: dict, *, head_seed: int, adapter_seed: int = 8042):
        super().__init__()
        self.cross_init = "none_mean_pool"
        latent = int(source_model["latent"])
        self.modality_adapters = nn.ModuleList(
            [_projection_head(latent, latent, int(adapter_seed) + 100 * i) for i in range(len(MODALITIES))]
        )
        self.candidate_head = _projection_head(latent, latent, int(head_seed) + 17)
        self.query_head = _projection_head(latent, latent, int(head_seed) + 31)

    def encode_candidates(self, mol_latent: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.candidate_head(mol_latent).float(), dim=-1)

    def fuse_spectra(self, spec_latents: torch.Tensor, visible_mask: torch.Tensor) -> torch.Tensor:
        if visible_mask.ndim != 2 or visible_mask.size(1) != len(MODALITIES):
            raise ValueError("visible_mask must have shape (B, 4)")
        counts = visible_mask.sum(dim=1, keepdim=True)
        if (counts <= 0).any():
            raise ValueError("Query retrieval requires at least one visible spectrum per row")
        clean_specs = torch.where(visible_mask[..., None], spec_latents, spec_latents.new_zeros(()))
        projected = torch.stack(
            [adapter(clean_specs[:, i]) for i, adapter in enumerate(self.modality_adapters)],
            dim=1,
        )
        masked_proj = torch.where(visible_mask[..., None], projected, projected.new_zeros(()))
        pooled = masked_proj.sum(dim=1) / counts.to(masked_proj.dtype)
        return F.normalize(self.query_head(pooled).float(), dim=-1)

    def forward(self, mol_latent: torch.Tensor, spec_latents: torch.Tensor, visible_mask: torch.Tensor):
        return self.encode_candidates(mol_latent), self.fuse_spectra(spec_latents, visible_mask)


def build_readout_variant(
    variant: str,
    source_model: dict,
    *,
    head_seed: int,
    seed: int,
    checkpoint_state: dict | None,
) -> nn.Module:
    if variant == "pretrained_cross":
        return CrossReadout(
            source_model,
            head_seed=head_seed,
            cross_init="pretrained",
            cross_seed=seed + 7000,
            checkpoint_state=checkpoint_state,
        )
    if variant == "random_cross":
        return CrossReadout(
            source_model,
            head_seed=head_seed,
            cross_init="random",
            cross_seed=seed + 7000,
            checkpoint_state=None,
        )
    if variant == "mean_pool":
        return MeanPoolReadout(
            source_model,
            head_seed=head_seed,
            adapter_seed=seed + 8000,
        )
    raise ValueError(f"Unknown readout variant: {variant}")


class UnifiedCrossRetrievalModel(nn.Module):
    """End-to-end multimodal SIX-PM + readout retrieval model (Tier 2)."""

    def __init__(self, config: dict, data_provenance: dict, *, variant: str = "pretrained_cross", initialize: bool = True):
        super().__init__()
        source_cfg_path = checked(Path(config["jepa_config"]), config["jepa_config_sha256"])
        source_model = yaml.safe_load(source_cfg_path.read_text())["model"]
        self.variant = variant
        self.deterministic_encoders = bool(config.get("training", {}).get("deterministic_clean_encoders", True))
        self.online = build_six_pm_encoders(source_model, activation_checkpointing=True)

        checkpoint_state = None
        self.transfer_provenance = {
            "mode": "tier2_end_to_end",
            "variant": variant,
            "deterministic_clean_encoders": self.deterministic_encoders,
            "initialized": bool(initialize),
        }
        if initialize:
            ckpt_path = checked(Path(config["jepa_checkpoint"]), config["jepa_checkpoint_sha256"])
            ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
            source_binding = validate_pretraining_source(config, data_provenance, ckpt)
            checkpoint_state = ckpt["model"]
            loaded_encoders = load_six_pm_encoders_strict(self.online, checkpoint_state)
            self.transfer_provenance.update(source_binding=source_binding, loaded_encoders=loaded_encoders)

        head_seed = int(config.get("head_seed", config.get("seed", 42)))
        base_seed = int(config.get("seed", 42))
        self.readout = build_readout_variant(
            variant,
            source_model,
            head_seed=head_seed,
            seed=base_seed,
            checkpoint_state=checkpoint_state,
        )
        self.transfer_provenance.update(
            head_seed=head_seed,
            candidate_head_initial_sha256=state_digest(self.readout.candidate_head.state_dict()),
            query_head_initial_sha256=state_digest(self.readout.query_head.state_dict()),
            readout_initial_sha256=state_digest(self.readout.state_dict()),
            total_parameters=sum(p.numel() for p in self.parameters()),
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
        )
        del checkpoint_state

    def _zero_touch(self) -> torch.Tensor:
        # Anchor every trainable parameter with 0.0 weight on the final synchronized
        # microbatch so DDP (find_unused_parameters=False) reduces all buckets safely
        # even when a small microbatch omits one spectral modality.
        acc = None
        for p in self.parameters():
            if p.requires_grad:
                term = p.reshape(-1)[0].float() * 0.0
                acc = term if acc is None else acc + term
        return acc if acc is not None else torch.tensor(0.0)

    def forward(
        self,
        mol_inputs: dict[str, torch.Tensor],
        mb_specs: dict[str, torch.Tensor],
        mb_mask: torch.Tensor,
        *,
        touch_all: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mol_latent, spec_latents = encode_clean_modalities(
            self.online,
            mol_inputs,
            mb_specs,
            mb_mask,
            deterministic_encoders=self.deterministic_encoders,
        )
        cand_emb, query_emb = self.readout(mol_latent, spec_latents, mb_mask)
        if touch_all:
            query_emb = query_emb + self._zero_touch().to(query_emb.dtype)
        return cand_emb, query_emb


class FrozenMultiHeadSuite(nn.Module):
    """Frozen SIX-PM encoder backbone driving strictly isolated Tier-1 readout heads."""

    def __init__(self, config: dict, data_provenance: dict, variants: list[str], *, initialize: bool = True):
        super().__init__()
        if not variants or len(set(variants)) != len(variants):
            raise ValueError("Require a non-empty list of distinct readout variants")
        source_cfg_path = checked(Path(config["jepa_config"]), config["jepa_config_sha256"])
        source_model = yaml.safe_load(source_cfg_path.read_text())["model"]
        self.variants = list(variants)
        self.online = build_six_pm_encoders(source_model, activation_checkpointing=False)

        checkpoint_state = None
        self.transfer_provenance = {
            "mode": "tier1_frozen_backbone_suite",
            "variants": self.variants,
            "initialized": bool(initialize),
        }
        if initialize:
            ckpt_path = checked(Path(config["jepa_checkpoint"]), config["jepa_checkpoint_sha256"])
            ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
            source_binding = validate_pretraining_source(config, data_provenance, ckpt)
            checkpoint_state = ckpt["model"]
            loaded_encoders = load_six_pm_encoders_strict(self.online, checkpoint_state)
            self.transfer_provenance.update(source_binding=source_binding, loaded_encoders=loaded_encoders)

        self.online.requires_grad_(False)
        self.online.eval()

        head_seed = int(config.get("head_seed", config.get("seed", 42)))
        base_seed = int(config.get("seed", 42))
        self.heads = nn.ModuleDict(
            {
                v: build_readout_variant(
                    v,
                    source_model,
                    head_seed=head_seed,
                    seed=base_seed,
                    checkpoint_state=checkpoint_state,
                )
                for v in self.variants
            }
        )
        self.transfer_provenance.update(
            head_seed=head_seed,
            frozen_backbone_parameters=sum(p.numel() for p in self.online.parameters()),
            heads={
                v: {
                    "parameters": sum(p.numel() for p in self.heads[v].parameters()),
                    "candidate_head_initial_sha256": state_digest(self.heads[v].candidate_head.state_dict()),
                    "query_head_initial_sha256": state_digest(self.heads[v].query_head.state_dict()),
                    "readout_initial_sha256": state_digest(self.heads[v].state_dict()),
                }
                for v in self.variants
            },
        )
        del checkpoint_state

    def train(self, mode: bool = True):
        super().train(mode)
        self.online.eval()
        return self

    @torch.no_grad()
    def encode_frozen_batch(
        self,
        mol_inputs: dict[str, torch.Tensor],
        packed_spectra: dict[str, dict[str, torch.Tensor]],
        visible_mask: torch.Tensor,
        microbatch: int,
        *,
        amp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.online.eval()
        device = visible_mask.device
        count = len(visible_mask)
        mol_parts, spec_parts = [], []
        for start in range(0, count, microbatch):
            end = min(start + microbatch, count)
            mb_mol, mb_specs, mb_mask = slice_microbatch(mol_inputs, packed_spectra, visible_mask, start, end)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(amp and device.type == "cuda")):
                m_lat, s_lat = encode_clean_modalities(
                    self.online, mb_mol, mb_specs, mb_mask, deterministic_encoders=True
                )
            mol_parts.append(m_lat.detach())
            spec_parts.append(s_lat.detach())
        return torch.cat(mol_parts, dim=0), torch.cat(spec_parts, dim=0)


def build_e2e_parameter_groups(model: UnifiedCrossRetrievalModel, training_cfg: dict) -> list[dict]:
    """Create 7 decoupled optimizer & gradient-clipping groups so GBF never throttles NMR."""
    gbf_lr = float(training_cfg.get("gbf_lr", 1e-6))
    mol_lr = float(training_cfg.get("molecule_lr", 1e-5))
    spec_lr = float(training_cfg.get("spectrum_lr", 5e-5))
    head_lr = float(training_cfg.get("head_lr", 2e-4))
    wd = float(training_cfg.get("weight_decay", 1e-4))
    freeze_updates = int(training_cfg.get("backbone_freeze_updates", 500))

    buckets: dict[str, list[nn.Parameter]] = {
        "molecule_gbf": [],
        "molecule_backbone": [],
        "ir_backbone": [],
        "c_nmr_backbone": [],
        "h_nmr_backbone": [],
        "hsqc_backbone": [],
        "adapters_cross_heads": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("readout.") or ".global_adapter." in name or ".project." in name:
            buckets["adapters_cross_heads"].append(param)
        elif name.startswith(("online.molecule.gbf.", "online.molecule.gbf_proj.")):
            buckets["molecule_gbf"].append(param)
        elif name.startswith("online.molecule."):
            buckets["molecule_backbone"].append(param)
        elif name.startswith("online.ir."):
            buckets["ir_backbone"].append(param)
        elif name.startswith("online.c_nmr."):
            buckets["c_nmr_backbone"].append(param)
        elif name.startswith("online.h_nmr."):
            buckets["h_nmr_backbone"].append(param)
        elif name.startswith("online.hsqc."):
            buckets["hsqc_backbone"].append(param)
        else:
            raise ValueError(f"Unassigned trainable parameter: {name}")

    specs = [
        ("molecule_gbf", gbf_lr, 0.0, float(training_cfg.get("gbf_clip", 0.5)), freeze_updates),
        ("molecule_backbone", mol_lr, wd, float(training_cfg.get("molecule_clip", 1.0)), freeze_updates),
        ("ir_backbone", spec_lr, wd, float(training_cfg.get("spectrum_clip", 2.0)), freeze_updates),
        ("c_nmr_backbone", spec_lr, wd, float(training_cfg.get("spectrum_clip", 2.0)), freeze_updates),
        ("h_nmr_backbone", spec_lr, wd, float(training_cfg.get("spectrum_clip", 2.0)), freeze_updates),
        ("hsqc_backbone", spec_lr, wd, float(training_cfg.get("spectrum_clip", 2.0)), freeze_updates),
        ("adapters_cross_heads", head_lr, wd, float(training_cfg.get("head_clip", 2.0)), 0),
    ]
    groups = []
    for g_name, base_lr, g_wd, g_clip, g_freeze in specs:
        params = buckets[g_name]
        if not params:
            raise ValueError(f"Empty parameter group: {g_name}")
        groups.append(
            {
                "params": params,
                "name": g_name,
                "base_lr": base_lr,
                "lr": base_lr,
                "weight_decay": g_wd,
                "grad_clip": g_clip,
                "freeze_updates": g_freeze,
            }
        )
    return groups


def apply_group_schedule(optimizer: torch.optim.Optimizer, step_index: int, total_steps: int, warmup_updates: int, min_lr_ratio: float = 0.05):
    """Update each parameter group's LR before step `step_index` (0-based)."""
    for group in optimizer.param_groups:
        base_lr = float(group["base_lr"])
        freeze = int(group.get("freeze_updates", 0))
        if step_index < freeze:
            group["lr"] = 0.0
            continue
        effective_step = step_index - freeze
        effective_total = max(1, total_steps - freeze)
        w = max(1, int(warmup_updates))
        if effective_step < w:
            scale = float(effective_step + 1) / float(w)
        else:
            progress = min(1.0, float(effective_step - w) / float(max(1, effective_total - w)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = min_lr_ratio + (1.0 - min_lr_ratio) * cosine
        group["lr"] = base_lr * scale


def clip_decoupled_gradients(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Clip each branch independently and zero frozen-group gradients so Adam moments stay clean."""
    norms = {}
    for group in optimizer.param_groups:
        name = group.get("name", "default")
        params = [p for p in group["params"] if p.grad is not None]
        if float(group["lr"]) == 0.0:
            for p in params:
                p.grad.zero_()
            norms[name] = 0.0
        else:
            norm = torch.nn.utils.clip_grad_norm_(
                group["params"], float(group["grad_clip"]), error_if_nonfinite=True
            )
            norms[name] = float(norm)
    return norms


def cached_multispectrum_backward(
    wrapped: nn.Module,
    mol_inputs: dict[str, torch.Tensor],
    packed_spectra: dict[str, dict[str, torch.Tensor]],
    visible_mask: torch.Tensor,
    microbatch: int,
    temperature: float,
    *,
    amp: bool = True,
) -> torch.Tensor:
    """Exact full-global-batch symmetric InfoNCE backward in microbatches for multimodal queries."""
    distributed = dist.is_available() and dist.is_initialized()
    is_ddp = isinstance(wrapped, DistributedDataParallel)
    group = wrapped.process_group if is_ddp else None
    world = dist.get_world_size(group) if distributed else 1
    if world > 1 and not is_ddp:
        raise ValueError("Distributed GradCache requires a DDP-wrapped model")
    if is_ddp and wrapped.broadcast_buffers:
        raise ValueError("GradCache requires DDP broadcast_buffers=False")

    device = visible_mask.device
    count = len(visible_mask)
    if world > 1:
        size = torch.tensor([count], device=device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world)]
        dist.all_gather(sizes, size, group=group)
        counts = [int(s.item()) for s in sizes]
        if min(counts) <= 0 or len(set(counts)) != 1:
            raise ValueError(f"Equal non-empty local batches required across ranks: {counts}")
    elif count <= 0:
        raise ValueError("Non-empty local batch required")

    model = wrapped.module if is_ddp else wrapped
    spans = [(start, min(start + microbatch, count)) for start in range(0, count, microbatch)]
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    use_amp = bool(amp and device.type == "cuda")

    cached = []
    with torch.no_grad():
        for start, end in spans:
            rng_snap = capture_rng_state(devices)
            buf_snap = snapshot_buffers(model)
            mb_mol, mb_specs, mb_mask = slice_microbatch(mol_inputs, packed_spectra, visible_mask, start, end)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                m_emb, q_emb = model(mb_mol, mb_specs, mb_mask, touch_all=False)
            cached.append((m_emb.detach(), q_emb.detach(), rng_snap, buf_snap))

    final_buffers = snapshot_buffers(model)
    final_rng = capture_rng_state(devices)
    molecule = torch.cat([row[0] for row in cached], dim=0).detach().requires_grad_()
    queries = torch.cat([row[1] for row in cached], dim=0).detach().requires_grad_()
    try:
        if world > 1:
            global_mol = torch.cat(all_gather(molecule, group=group), dim=0)
            global_q = torch.cat(all_gather(queries, group=group), dim=0)
        else:
            global_mol, global_q = molecule, queries
        loss = symmetric_loss(global_mol, global_q, temperature)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite multimodal contrastive loss")
        loss.backward()
        mol_grad = molecule.grad.detach()
        q_grad = queries.grad.detach()
        for idx, ((start, end), (_, _, rng_snap, buf_snap)) in enumerate(zip(spans, cached)):
            is_last = idx == len(spans) - 1
            sync_ctx = nullcontext() if (not is_ddp or is_last) else wrapped.no_sync()
            with torch.random.fork_rng(devices=devices), sync_ctx:
                restore_rng_state(rng_snap)
                restore_buffers(model, buf_snap)
                mb_mol, mb_specs, mb_mask = slice_microbatch(mol_inputs, packed_spectra, visible_mask, start, end)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    rep_m, rep_q = wrapped(mb_mol, mb_specs, mb_mask, touch_all=is_last)
                surrogate = (
                    (rep_m.float() * mol_grad[start:end].float()).sum()
                    + (rep_q.float() * q_grad[start:end].float()).sum()
                )
                surrogate.backward()
        return loss.detach()
    finally:
        restore_buffers(model, final_buffers)
        restore_rng_state(final_rng)


def rank_bank_and_top25(
    candidates: torch.Tensor,
    queries: torch.Tensor,
    frame: pd.DataFrame,
    device: torch.device,
    *,
    chunk: int = 512,
    top_n: int = 25,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Exact full-bank ranking (matching ir_retrieval.retrieval_metrics) + Top-25 indices/scores."""
    n = len(frame)
    k_save = min(int(top_n), n)
    bank = candidates.to(device=device, dtype=torch.float32)
    q_all = queries.to(device=device, dtype=torch.float32)

    smiles_codes, _ = pd.factorize(frame["smiles"], sort=False)
    ik_codes, _ = pd.factorize(frame["inchikey14"], sort=False)
    code_tensors = {
        "exact_smiles": torch.as_tensor(smiles_codes, device=device),
        "inchikey14": torch.as_tensor(ik_codes, device=device),
    }
    ranks_lists = {"exact_smiles": [], "inchikey14": []}
    top_idx_parts, top_score_parts = [], []
    col_indices = torch.arange(n, device=device)

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        scores = q_all[start:end] @ bank.T
        # Deterministic stable tie-break by ascending candidate index:
        # torch.topk with sorted=True can break exact ties arbitrarily on CUDA,
        # so break exact ties gently using rank_order only for top-k extraction
        # after computing exact ranks with strict equality + index order.
        for label, codes in code_tensors.items():
            hits = codes[None, :].eq(codes[start:end, None])
            positives = scores.masked_fill(~hits, float("-inf"))
            best, pos = positives.max(dim=1)
            rank = ((scores > best[:, None]) | ((scores == best[:, None]) & (col_indices[None, :] < pos[:, None]))).sum(dim=1) + 1
            ranks_lists[label].append(rank.cpu())
        vals, idxs = torch.topk(scores, k=k_save, dim=1, largest=True, sorted=True)
        top_score_parts.append(vals.cpu().numpy().astype(np.float32))
        top_idx_parts.append(idxs.cpu().numpy().astype(np.int32))

    metrics: dict = {}
    artifacts: dict[str, np.ndarray] = {
        "top25_indices": np.concatenate(top_idx_parts, axis=0),
        "top25_scores": np.concatenate(top_score_parts, axis=0),
    }
    for label in ("exact_smiles", "inchikey14"):
        ranks = torch.cat(ranks_lists[label], dim=0)
        artifacts[f"{label}_ranks"] = ranks.numpy().astype(np.int32)
        metrics[label] = {f"top{k}": float((ranks <= k).float().mean()) for k in (1, 2, 5, 10, 20, 25, 50, 100)}
        metrics[label].update(
            mrr=float((1.0 / ranks.float()).mean()),
            mrr25=float(torch.where(ranks <= 25, 1.0 / ranks.float(), 0.0).mean()),
        )
    metrics.update(queries=n, candidates=n, candidate_filter="none")
    return metrics, artifacts


def compute_formula_isomer_metrics(
    candidates: torch.Tensor,
    queries: torch.Tensor,
    frame: pd.DataFrame,
    exact_smiles_ranks: np.ndarray,
    device: torch.device,
    *,
    formulas: list[str] | None = None,
    chunk: int = 512,
) -> dict:
    """Compute exact-molecular-formula isomer disambiguation metrics for Fig. 3d."""
    if formulas is None:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        formulas = []
        for smi in frame["smiles"]:
            mol = Chem.MolFromSmiles(smi)
            formulas.append(rdMolDescriptors.CalcMolFormula(mol) if mol is not None else f"UNPARSED:{smi}")

    formula_codes, uniques = pd.factorize(pd.Series(formulas), sort=False)
    counts = np.bincount(formula_codes)
    row_group_sizes = counts[formula_codes]
    isomer_ge2 = row_group_sizes >= 2
    isomer_ge5 = row_group_sizes >= 5

    ranks_t = torch.from_numpy(exact_smiles_ranks)
    out = {
        "total_molecules": len(frame),
        "unique_formulas": int(len(uniques)),
        "isomer_queries_ge2": int(isomer_ge2.sum()),
        "isomer_queries_ge5": int(isomer_ge5.sum()),
    }
    for tag, mask_np in (("unrestricted_bank_isomers_ge2", isomer_ge2), ("unrestricted_bank_isomers_ge5", isomer_ge5)):
        if mask_np.any():
            sub = ranks_t[torch.from_numpy(mask_np)]
            out[tag] = {
                "queries": int(mask_np.sum()),
                "top1": float((sub <= 1).float().mean()),
                "top5": float((sub <= 5).float().mean()),
                "mrr25": float(torch.where(sub <= 25, 1.0 / sub.float(), 0.0).mean()),
            }
        else:
            out[tag] = {"queries": 0, "top1": None, "top5": None, "mrr25": None}

    # Within-formula candidate pool ranking (simulates HRMS exact formula known, MS blind among isomers)
    if isomer_ge2.any():
        n = len(frame)
        bank = candidates.to(device=device, dtype=torch.float32)
        q_all = queries.to(device=device, dtype=torch.float32)
        f_codes = torch.as_tensor(formula_codes, device=device)
        s_codes, _ = pd.factorize(frame["smiles"], sort=False)
        s_codes_t = torch.as_tensor(s_codes, device=device)
        col_indices = torch.arange(n, device=device)
        wf_ranks = []
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            scores = q_all[start:end] @ bank.T
            same_formula = f_codes[None, :].eq(f_codes[start:end, None])
            restricted_scores = scores.masked_fill(~same_formula, float("-inf"))
            hits = s_codes_t[None, :].eq(s_codes_t[start:end, None])
            positives = restricted_scores.masked_fill(~hits, float("-inf"))
            best, pos = positives.max(dim=1)
            rank = (
                (restricted_scores > best[:, None])
                | ((restricted_scores == best[:, None]) & same_formula & (col_indices[None, :] < pos[:, None]))
            ).sum(dim=1) + 1
            wf_ranks.append(rank.cpu())
        wf_all = torch.cat(wf_ranks, dim=0)[torch.from_numpy(isomer_ge2)]
        out["within_formula_pool_isomers_ge2"] = {
            "queries": int(isomer_ge2.sum()),
            "top1": float((wf_all <= 1).float().mean()),
            "top5": float((wf_all <= 5).float().mean()),
            "mrr25": float(torch.where(wf_all <= 25, 1.0 / wf_all.float(), 0.0).mean()),
        }
    return out


def summarize_15_combinations(combo_results: dict[str, dict]) -> dict:
    by_size = {}
    for k_size in (1, 2, 3, 4):
        keys = [subset_key(s) for s in ALL_SUBSETS_15 if len(s) == k_size]
        by_size[f"{k_size}_spectra"] = {
            "combinations": keys,
            "loss": float(np.mean([combo_results[k]["loss"] for k in keys])),
            "exact_smiles_top1": float(np.mean([combo_results[k]["exact_smiles"]["top1"] for k in keys])),
            "exact_smiles_top5": float(np.mean([combo_results[k]["exact_smiles"]["top5"] for k in keys])),
            "exact_smiles_mrr25": float(np.mean([combo_results[k]["exact_smiles"]["mrr25"] for k in keys])),
            "inchikey14_top1": float(np.mean([combo_results[k]["inchikey14"]["top1"] for k in keys])),
        }
    all_keys = list(SUBSET_KEYS_15)
    return {
        "mean_15_loss": float(np.mean([combo_results[k]["loss"] for k in all_keys])),
        "mean_15_exact_smiles_top1": float(np.mean([combo_results[k]["exact_smiles"]["top1"] for k in all_keys])),
        "mean_15_exact_smiles_top5": float(np.mean([combo_results[k]["exact_smiles"]["top5"] for k in all_keys])),
        "mean_15_exact_smiles_mrr25": float(np.mean([combo_results[k]["exact_smiles"]["mrr25"] for k in all_keys])),
        "by_cardinality": by_size,
    }


@contextmanager
def evaluation_guard(modules: list[nn.Module], seed: int, rank: int, world: int, devices):
    saved_rng = full_rng_state(devices)
    saved_buffers = [snapshot_buffers(m) for m in modules]
    saved_modes = [[(sub, sub.training) for sub in m.modules()] for m in modules]
    try:
        if world > 1:
            for m in modules:
                for sub in m.modules():
                    for b_name, buf in list(sub._buffers.items()):
                        if buf is not None:
                            val = buf.contiguous().clone()
                            dist.broadcast(val, 0)
                            sub._buffers[b_name] = val
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        if torch.cuda.is_initialized():
            torch.cuda.manual_seed(seed + rank)
        for m in modules:
            m.eval()
        yield
    finally:
        for m, b_state in zip(modules, saved_buffers):
            restore_buffers(m, b_state)
        restore_full_rng_state(saved_rng)
        for mode_list in saved_modes:
            for sub, mode in mode_list:
                sub.training = mode


@torch.no_grad()
def evaluate_readouts_15combos(
    encoders: nn.ModuleDict,
    readouts: dict[str, nn.Module],
    dataset: MultiSpectrumDataset,
    collate: MultiSpectrumCollator,
    training_cfg: dict,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    *,
    save_dirs: dict[str, Path] | None = None,
) -> dict[str, dict]:
    """Encode clean modalities once across DDP ranks, then evaluate all 15 subsets per readout."""
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    all_modules = [encoders] + list(readouts.values())
    precision = training_cfg["test_precision"] if dataset.split == "test" else training_cfg["validation_precision"]
    use_amp = bool(precision == "bf16" and device.type == "cuda")

    with evaluation_guard(all_modules, seed, rank, world, devices):
        subset = Subset(dataset, range(rank, len(dataset), world))
        eval_workers = int(training_cfg["workers"])
        eval_pf = int(training_cfg.get("prefetch_factor", 2)) if eval_workers > 0 else None
        loader = DataLoader(
            subset,
            batch_size=int(training_cfg["evaluation_batch_size"]),
            shuffle=False,
            collate_fn=collate,
            num_workers=eval_workers,
            prefetch_factor=eval_pf,
            pin_memory=(device.type == "cuda"),
            generator=torch.Generator().manual_seed(0),
        )
        ids_list, mol_lat_list, spec_lat_list = [], [], []
        for mol_in, packed_sp, vis_mask, indices in tqdm(loader, desc=f"{dataset.split} encode", disable=rank != 0):
            mol_dev, sp_dev, mask_dev = move_batch_to_device(mol_in, packed_sp, vis_mask, device)
            mb_mol, mb_specs, mb_mask = slice_microbatch(mol_dev, sp_dev, mask_dev, 0, len(mask_dev))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                m_lat, s_lat = encode_clean_modalities(
                    encoders, mb_mol, mb_specs, mb_mask, deterministic_encoders=True
                )
            ids_list.append(indices.numpy())
            mol_lat_list.append(m_lat.float().cpu().numpy())
            spec_lat_list.append(s_lat.float().cpu().numpy())

        local_part = (
            np.concatenate(ids_list, axis=0),
            np.concatenate(mol_lat_list, axis=0),
            np.concatenate(spec_lat_list, axis=0),
        )
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, local_part)
        else:
            gathered = [local_part]

        results_by_head = None
        if rank == 0:
            all_ids = np.concatenate([g[0] for g in gathered], axis=0)
            order = np.argsort(all_ids)
            if not np.array_equal(all_ids[order], np.arange(len(dataset))):
                raise ValueError("Evaluation row membership or ordering mismatch")
            mol_lat_np = np.concatenate([g[1] for g in gathered], axis=0)[order]
            spec_lat_np = np.concatenate([g[2] for g in gathered], axis=0)[order]
            if not np.isfinite(mol_lat_np).all() or not np.isfinite(spec_lat_np).all():
                raise ValueError("Nonfinite modality latents during evaluation")

            mol_lat_t = torch.from_numpy(mol_lat_np)
            spec_lat_t = torch.from_numpy(spec_lat_np)
            n_rows = len(dataset)
            eval_chunk = 1024
            global_batch = int(training_cfg["global_batch"])
            temperature = float(training_cfg["temperature"])

            formulas = None
            if save_dirs is not None:
                from rdkit import Chem
                from rdkit.Chem import rdMolDescriptors

                formulas = []
                for smi in dataset.frame["smiles"]:
                    m_obj = Chem.MolFromSmiles(smi)
                    formulas.append(rdMolDescriptors.CalcMolFormula(m_obj) if m_obj is not None else f"UNPARSED:{smi}")

            results_by_head = {}
            for h_name, readout in readouts.items():
                readout.eval()
                cand_parts = []
                for s in range(0, n_rows, eval_chunk):
                    e = min(s + eval_chunk, n_rows)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        c_out = readout.encode_candidates(mol_lat_t[s:e].to(device))
                    cand_parts.append(c_out.float().cpu())
                cand_emb = torch.cat(cand_parts, dim=0)
                if not torch.isfinite(cand_emb).all():
                    raise ValueError(f"Nonfinite candidate embeddings for {h_name}")

                combo_reports = {}
                npz_payload = {}
                for combo in ALL_SUBSETS_15:
                    c_key = subset_key(combo)
                    mask_1 = torch.from_numpy(SUBSET_MASKS_15[c_key])[None, :]
                    q_parts = []
                    for s in range(0, n_rows, eval_chunk):
                        e = min(s + eval_chunk, n_rows)
                        vis = mask_1.expand(e - s, -1).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                            q_out = readout.fuse_spectra(spec_lat_t[s:e].to(device), vis)
                        q_parts.append(q_out.float().cpu())
                    q_emb = torch.cat(q_parts, dim=0)
                    if not torch.isfinite(q_emb).all():
                        raise ValueError(f"Nonfinite query embeddings for {h_name} / {c_key}")

                    losses, weights = [], []
                    for s in range(0, n_rows, global_batch):
                        e = min(s + global_batch, n_rows)
                        losses.append(
                            float(symmetric_loss(cand_emb[s:e].to(device), q_emb[s:e].to(device), temperature))
                        )
                        weights.append(e - s)

                    c_metrics, c_art = rank_bank_and_top25(cand_emb, q_emb, dataset.frame, device)
                    c_metrics.update(
                        loss=float(np.average(losses, weights=weights)),
                        subset=list(combo),
                        cardinality=len(combo),
                        direction=f"{c_key}_to_structure",
                        precision=precision,
                        evaluation_seed=seed,
                        embedding_width=int(cand_emb.size(1)),
                    )
                    if save_dirs is not None and h_name in save_dirs:
                        c_metrics["formula_isomers"] = compute_formula_isomer_metrics(
                            cand_emb,
                            q_emb,
                            dataset.frame,
                            c_art["exact_smiles_ranks"],
                            device,
                            formulas=formulas,
                        )
                        npz_payload[f"{c_key}__top25_indices"] = c_art["top25_indices"]
                        npz_payload[f"{c_key}__top25_scores"] = c_art["top25_scores"]
                        npz_payload[f"{c_key}__exact_smiles_ranks"] = c_art["exact_smiles_ranks"]
                        npz_payload[f"{c_key}__inchikey14_ranks"] = c_art["inchikey14_ranks"]
                    combo_reports[c_key] = c_metrics

                summary = summarize_15_combinations(combo_reports)
                head_report = {
                    "variant": h_name,
                    "split": dataset.split,
                    "precision": precision,
                    "evaluation_seed": seed,
                    "queries": n_rows,
                    "candidates": n_rows,
                    "loss": summary["mean_15_loss"],
                    "summary": summary,
                    "combinations": combo_reports,
                }
                if save_dirs is not None and h_name in save_dirs:
                    target_dir = save_dirs[h_name]
                    target_dir.mkdir(parents=True, exist_ok=True)
                    np.save(target_dir / "test_molecule.npy", cand_emb.numpy(), allow_pickle=False)
                    np.save(target_dir / "test_spec_latents.npy", spec_lat_np, allow_pickle=False)
                    rows_out = dataset.frame[["record_id", "smiles", "inchikey14"]].copy()
                    if formulas is not None:
                        rows_out["formula"] = formulas
                    rows_out.to_parquet(target_dir / "test_rows.parquet", index=False)
                    np.savez_compressed(target_dir / "test_top25.npz", **npz_payload)
                results_by_head[h_name] = head_report

        payload = [results_by_head]
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        return payload[0]
