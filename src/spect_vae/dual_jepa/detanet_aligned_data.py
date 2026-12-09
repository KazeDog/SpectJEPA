"""DetaNet-aligned UV supervision on the existing immutable QM9S split.

This is an input view, not a newly prepared dataset. The original authenticated
240-point, unnormalized UV arrays are reused without modifying or rewriting
them. Both model families receive the same observed full-hydrogen geometry.
The author inference axis is recoverable; the original UV training tensors,
evaluation identity lists and metric aggregation are not publicly recovered.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from .optical_data import (
    ATOM_MASSES,
    AUTHOR_COMMIT,
    AUTHOR_SOURCE_SHA256,
    OpticalBenchmarkDataset,
)


FORMAT = "detanet_aligned_uv_data_v1"
UV_TARGET = "uv_forward"
UV_ROUTE = "forward_uv"

_EXPECTED_LABEL_SPEC = {
    "shape": [240],
    "axis": [1.5, 13.5],
    "unit": "eV",
    "grid": "inclusive_numpy_linspace",
    "quantity": "broadened oscillator strength",
    "line_shape": "author_Gaussian_broadening",
    "sigma_parameter": 0.5,
    "normalization": "none",
    "excited_states": 10,
    "gaussian_standard_deviation": "sigma/2*sqrt(2*0.69314718056)",
    "gaussian_denominator": "standard_deviation*2*3.1415926",
    "source_formula_sha256": AUTHOR_SOURCE_SHA256,
    "source_formula": "detanet_model/spectra_simulator.py@" + AUTHOR_COMMIT,
}


def validate_uv_label_spec(spec):
    """Reject silent changes to the authenticated UV kernel, grid or units."""
    if not isinstance(spec, Mapping):
        raise ValueError("DetaNet-aligned UV labels require a mapping specification")
    for key, expected in _EXPECTED_LABEL_SPEC.items():
        if spec.get(key) != expected:
            raise ValueError(
                f"DetaNet-aligned UV label mismatch for {key}: "
                f"expected {expected!r}, observed {spec.get(key)!r}"
            )
    return copy.deepcopy(dict(spec))


def uv_protocol_metadata(label_spec):
    """Return JSON-compatible provenance and unresolved paper details."""
    return {
        "format": FORMAT,
        "task": "structure_to_uv",
        "label_spec": validate_uv_label_spec(label_spec),
        "input": {
            "view": "original_QM9S_full_hydrogen_geometry",
            "fields": ["atomic_numbers", "positions", "valid"],
            "coordinate_unit": "angstrom",
            "hydrogen_policy": "keep_all_source_atoms_without_regeneration",
            "padding": "atomic_number_zero_position_zero_valid_false",
            "same_input_for_JEPA_and_DetaNet": True,
        },
        "labels": {
            "source": "existing_authenticated_optical_common_v1_uv_forward.npy",
            "storage_dtype": "float32",
            "post_load_normalization": "none",
            "post_load_clipping": "none",
            "arrays_rebuilt": False,
            "excitation_energy_unit": "eV",
            "transition_dipole_source_unit": "Debye",
            "oscillator_strength_formula":
                "(2/3)*(energy_eV/27.21138)*sum((dipole_Debye/2.541746)**2)",
            "axis_inference_evidence":
                "author example_calculate_properties_and_spectra.ipynb "
                "UV plotting cell: torch.linspace(1.5,13.5,240)",
            "axis_step_eV": 12.0 / 239.0,
        },
        "split": "unchanged_existing_molecule_assignments_not_original_author_IDs",
        "unrecovered_author_details": [
            "Original_UV_training_broadened_label_tensor_not_present_in_qm9s_pt_schema",
            "Original_UV_training_and_evaluation_molecule_identity_lists",
            "Original_global_metric_aggregation_and_seed_uncertainty",
            "Supplement_0.05_eV_step_differs_from_inclusive_240_point_inference_axis",
        ],
        "comparison_claim":
            "Explicit_common_protocol_with_author_kernel_and_inference_axis; "
            "not_certified_exact_reproduction_of_original_published_scores",
        "raman": "not_enabled; physical_activity_to_intensity_protocol_requires_separate_version",
    }


class DetaNetAlignedUVDataset(Dataset):
    """Read existing UV labels and full-H structures without changing splits.

    ``verify=True`` authenticates every persisted artifact through the existing
    optical dataset. A caller may use ``verify=False`` only after its own source
    binding authenticates those same artifacts; marker, provenance and metadata
    checks still run in ``OpticalBenchmarkDataset``. ``limit`` is exclusively a
    bounded verification view and is recorded in ``protocol_metadata``.
    """

    def __init__(self, root, split, *, verify=True, limit=0):
        if split not in {"train", "val", "test"}:
            raise ValueError("DetaNet-aligned UV requires train, val or test")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("DetaNet-aligned UV limit must be a nonnegative integer")
        self.base = OpticalBenchmarkDataset(
            root, split=split, route=UV_ROUTE, available_only=True, verify=verify
        )
        self.label_spec = validate_uv_label_spec(self.base.specs.get(UV_TARGET))
        author = self.base.provenance.get("author", {})
        if author.get("commit") != AUTHOR_COMMIT or author.get("source_sha256") != AUTHOR_SOURCE_SHA256:
            raise ValueError("DetaNet-aligned UV source formula provenance differs")
        parity = self.base.provenance.get("author_formula_parity", {})
        if not parity.get("passed") or parity.get("source_sha256") != AUTHOR_SOURCE_SHA256:
            raise ValueError("DetaNet-aligned UV requires certified author formula parity")
        metadata = self.base.metadata
        if not len(metadata):
            raise ValueError(f"No authenticated DetaNet-aligned UV {split} records")
        if not metadata["geometry_available"].all() or not metadata["source_identity_available"].all():
            raise ValueError("Available UV records must all have authenticated full-H geometry")
        self.indices = list(range(min(len(metadata), limit) if limit else len(metadata)))
        self.metadata = metadata.iloc[self.indices].reset_index(drop=True).copy()
        self.frame = self.metadata
        self.split = split
        self.root = self.base.root
        self.provenance = copy.deepcopy(self.base.provenance)
        self.protocol_metadata = uv_protocol_metadata(self.label_spec)
        self.protocol_metadata.update({
            "root": str(self.root),
            "requested_split": split,
            "full_available_split_records": len(metadata),
            "selected_records": len(self.indices),
            "bounded": bool(limit or self.base.provenance.get("bounded")),
            "source_formula_parity": copy.deepcopy(self.base.provenance["author_formula_parity"]),
        })

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.base[self.indices[index]]
        if not original["availability"]["geometry"] or not original["availability"][UV_ROUTE]:
            raise ValueError("Unavailable UV labels or full-H geometry reached the aligned view")
        return {
            **{name: original[name] for name in ("id", "smiles", "inchikey14", "split", "qm9_id")},
            "geometry": original["geometry"],
            "targets": original[UV_TARGET],
        }


class DetaNetAlignedUVCollator:
    """Pad full-H structures and preserve the raw 240-point UV amplitudes."""

    def __call__(self, rows):
        if not rows:
            raise ValueError("Cannot collate an empty DetaNet-aligned UV batch")
        geometries = []
        targets = []
        for row in rows:
            geometry = row["geometry"]
            raw_numbers = np.asarray(geometry["atomic_numbers"])
            numbers = raw_numbers.astype(np.int64)
            positions = np.asarray(geometry["positions"], dtype=np.float32)
            if (numbers.ndim != 1 or not len(numbers)
                    or not np.array_equal(raw_numbers, numbers)
                    or not set(numbers.tolist()).issubset(ATOM_MASSES)
                    or positions.shape != (len(numbers), 3)
                    or not np.isfinite(positions).all()):
                raise ValueError("Invalid authenticated full-H QM9S geometry")
            target = np.asarray(row["targets"])
            if (target.shape != (240,) or target.dtype != np.float32
                    or not np.isfinite(target).all() or (target < 0).any()):
                raise ValueError("Invalid raw float32 DetaNet-aligned 240-point UV label")
            geometries.append((numbers, positions))
            targets.append(target)
        length = max(len(numbers) for numbers, _ in geometries)
        atomic_numbers = torch.zeros((len(rows), length), dtype=torch.long)
        positions = torch.zeros((len(rows), length, 3), dtype=torch.float32)
        valid = torch.zeros((len(rows), length), dtype=torch.bool)
        for index, (numbers, coordinates) in enumerate(geometries):
            count = len(numbers)
            atomic_numbers[index, :count] = torch.from_numpy(numbers.copy())
            positions[index, :count] = torch.from_numpy(coordinates.copy())
            valid[index, :count] = True
        return {
            "inputs": {"atomic_numbers": atomic_numbers, "positions": positions, "valid": valid},
            "targets": torch.from_numpy(np.stack(targets).copy()),
            "ids": [row["id"] for row in rows],
            "smiles": [row["smiles"] for row in rows],
            "inchikey14": [row["inchikey14"] for row in rows],
            "splits": [row["split"] for row in rows],
            "qm9_ids": [row["qm9_id"] for row in rows],
        }
