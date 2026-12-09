"""Immutable QM9S optical benchmark data and the pinned author formulae.

This common protocol is not the unpublished DetaNet evaluation split. Raman
targets are activities, without an incident-laser or temperature conversion.
Only the saved source formulae are reproduced; the upstream package is never
imported. All learning inputs remain raw coordinates or spectra, not latents.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


FORMAT = "optical_common_v1"
AUTHOR_COMMIT = "4f92e643ab64651b91c4a1392cf389ddfd0d89f0"
AUTHOR_SOURCE_SHA256 = "cb36131b7dc855cd2c528d532f4d7742fc2da757d078e8732142dbeab4f0b67e"
AUTHOR_LICENSE_SHA256 = "7be03b0862ebaa2bc1bb7e858ee97973038993e3c1acf347100acc5b27bc1a52"
FULL_SPLIT_COUNTS = {"train": 115481, "val": 6336, "test": 6502}
SOURCE_DIRECTORY = Path(__file__).resolve().parents[3] / "docs/provenance/optical_common_v1"

# These are the CHONF masses and conversion constants in the author's constant.py.
ATOM_MASSES = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998403163}
HESSIAN_TO_SI = 1.6021766208e-19 / (1e-20 * 1.660539040e-27)
LIGHT_CM_HZ = 2.99792458e10
RAMAN_COEFFICIENT = 0.021958718449

LABEL_SPECS = {
    "raman_forward": {
        "shape": [3501], "axis": [500.0, 4000.0], "unit": "cm^-1",
        "grid": "inclusive_numpy_linspace", "quantity": "Raman activity",
        "line_shape": "author_Lorenz_broadening", "sigma_parameter": 10.0,
        "frequency_scale": 0.965, "normalization": "per_spectrum_max_to_1",
        "laser_temperature_factor": False,
    },
    "uv_forward": {
        "shape": [240], "axis": [1.5, 13.5], "unit": "eV",
        "grid": "inclusive_numpy_linspace", "quantity": "broadened oscillator strength",
        "line_shape": "author_Gaussian_broadening", "sigma_parameter": 0.5,
        "normalization": "none", "excited_states": 10,
        "gaussian_standard_deviation": "sigma/2*sqrt(2*0.69314718056)",
        "gaussian_denominator": "standard_deviation*2*3.1415926",
    },
    "raman_reverse": {
        "shape": [3000], "axis": [0.0, 4000.0], "unit": "cm^-1",
        "grid": "inclusive_numpy_linspace", "quantity": "Raman activity",
        "line_shape": "author_Lorenz_broadening", "sigma_parameter": 10.0,
        "frequency_scale": 0.965, "normalization": "per_spectrum_max_to_100",
        "laser_temperature_factor": False,
        "protocol_note": "Common Raman reverse input; not certified as an author-released SpectroMol spectrum.",
    },
}

FEATURE_SPECS = {
    "uv_features": {"shape": [10], "quantity": "author_published_UV_peak_features",
                    "columns": [f"peak{i}" for i in range(1, 6)] + [f"Inten{i}" for i in range(1, 6)],
                    "normalization": "stored_raw; shared_collator_divides_first_5_columns_by_15_once",
                    "peak_unit": "eV", "padding": "author_zero_padding_preserved"},
    "ir_features": {"shape": [82], "quantity": "author_published_IR_peak_features",
                    "columns": [f"peak{i}" for i in range(1, 42)] + [f"Inten{i}" for i in range(1, 42)],
                    "normalization": "stored_raw; shared_collator_divides_first_41_columns_by_4000_once",
                    "peak_unit": "cm^-1", "padding": "author_zero_padding_preserved"},
}
ARRAY_SPECS = {**LABEL_SPECS, **FEATURE_SPECS}
for _name, _spec in LABEL_SPECS.items():
    _spec["source_formula_sha256"] = AUTHOR_SOURCE_SHA256
    _spec["source_formula"] = "detanet_model/spectra_simulator.py@" + AUTHOR_COMMIT
for _name, _spec in FEATURE_SPECS.items():
    _spec["source_csv"] = "uv.csv" if _name == "uv_features" else "ir_82.csv"
ROUTE_ARRAYS = {"forward_raman": ["raman_forward"], "forward_uv": ["uv_forward"],
                "reverse_raman": ["raman_reverse"], "reverse_uv": ["uv_features"],
                "reverse_ir_uv": ["ir_features", "uv_features"]}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(_json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def author_lorentz_broadening(frequencies, strengths, axis, sigma=10.0):
    """NumPy transcription of upstream spectra_simulator.py L208--221."""
    difference = frequencies[:, None] - axis[None, :]
    kernel = (sigma / (2 * 3.1415926)) / (difference ** 2 + 0.25 * sigma ** 2)
    return np.sum(strengths[:, None] * kernel, axis=0)


def author_gaussian_broadening(energies, strengths, axis, sigma=0.5):
    """Retain the author's width AND amplitude convention, not a standard FWHM."""
    difference = energies[:, None] - axis[None, :]
    standard_deviation = sigma / 2 * ((2 * 0.69314718056) ** 0.5)
    kernel = np.exp(-0.5 * difference ** 2 / standard_deviation ** 2)
    kernel /= standard_deviation * 2 * 3.1415926
    return np.sum(strengths[:, None] * kernel, axis=0)


def check_author_formula_parity():
    """CPU parity against selected functions from the authenticated source AST.

    No upstream import, model construction or checkpoint loading occurs. Run
    this with the preparation command on the runtime-verification server.
    """
    import ast
    import torch
    source_path = SOURCE_DIRECTORY / "spectra_simulator.py"
    if sha256(source_path) != AUTHOR_SOURCE_SHA256:
        raise ValueError("Cannot check formula parity against an unauthenticated source")
    tree = ast.parse(source_path.read_text())
    names = {"Gaussian_broadening", "Lorenz_broadening", "chain_rule_raman", "get_raman_act", "hessfreq"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError("Pinned source formula definitions differ")
    namespace = {"torch": torch, "raman_coff": RAMAN_COEFFICIENT,
                 "hess_t": HESSIAN_TO_SI, "cm_hz": LIGHT_CM_HZ}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), "exec"), namespace)
    tensor = lambda values: torch.as_tensor(values, dtype=torch.float64)
    differences = {}

    def compare(name, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, err_msg=name)
        differences[name] = float(np.max(np.abs(actual - expected)))

    energies, strengths = np.asarray([2.3, 4.7, 9.2]), np.asarray([0.12, 0.6, 0.04])
    uv_axis = np.linspace(1.5, 13.5, 240)
    original = namespace["Gaussian_broadening"](tensor(energies[None]), tensor(strengths[None]),
                                                c=tensor(uv_axis), sigma=0.5).numpy()
    compare("Gaussian_broadening", author_gaussian_broadening(energies, strengths, uv_axis), original)
    frequencies, activities = np.asarray([700.0, 1400.0, 3000.0]), np.asarray([1.2, 0.3, 2.1])
    axis = np.linspace(500, 4000, 3501)
    original = namespace["Lorenz_broadening"](tensor(frequencies), tensor(activities),
                                               c=tensor(axis), sigma=10).numpy()
    compare("Lorenz_broadening", author_lorentz_broadening(frequencies, activities, axis), original)
    modes = np.arange(12, dtype=np.float64).reshape(2, 2, 3) / 12
    derivative = np.arange(36, dtype=np.float64).reshape(2, 3, 6) / 10
    rows = [[] for _ in range(16)]
    rows[14:16] = derivative.reshape(2, 18).tolist()
    original = namespace["get_raman_act"](namespace["chain_rule_raman"](
        tensor(derivative), tensor(modes))).numpy()
    compare("raman_chain_activity", _raman_activities(rows, np.asarray([6, 1]), modes), original)
    z, xyz = np.asarray([1, 8, 6]), np.asarray([[0., 0., 0.], [0., 1., 0.], [1., 0., 0.]])
    hessian = np.diag([0., 0., 0., 0., 0., 0., 1., 2., 3.])
    rows = [[] for _ in range(28)]
    rows[19:28] = hessian.tolist()
    atomic_hessian = np.stack([hessian[i:i + 3, i:i + 3] for i in (0, 3, 6)])
    original_frequency, _ = namespace["hessfreq"](
        torch.as_tensor(atomic_hessian, dtype=torch.float32), torch.empty((0, 3, 3), dtype=torch.float32),
        torch.empty((2, 0), dtype=torch.int64), tensor([ATOM_MASSES[int(v)] for v in z]),
        normal=False, linear=False, scale=0.965)
    actual_frequency, _, _ = author_vibrational_modes(rows, z, xyz)
    compare("mass_weighted_hessian_frequency", actual_frequency, original_frequency.numpy())
    return {"passed": True, "source_sha256": AUTHOR_SOURCE_SHA256,
            "maximum_absolute_differences": differences, "device": "cpu", "dtype": "float64",
            "scope": "selected_source_AST_numeric_functions; no upstream package/model/weights imported"}


def parse_source_csv(text):
    rows = list(csv.reader(io.StringIO(text)))[1:]
    rows = [[value for value in row[1:] if value != ""] for row in rows]
    atom_count = int(float(rows[0][3]))
    if atom_count < 1 or len(rows) != 10 + 6 * atom_count:
        raise ValueError("source_csv_layout_mismatch")
    numeric = lambda index: np.asarray(rows[index], dtype=np.float64)
    geometry = np.stack([numeric(i) for i in range(10, 10 + atom_count)])
    z = geometry[:, 0].astype(np.int64)
    xyz = geometry[:, 1:4]
    if geometry.shape != (atom_count, 4) or not np.isfinite(geometry).all():
        raise ValueError("nonfinite_or_invalid_source_geometry")
    if not np.array_equal(z.astype(np.float64), geometry[:, 0]) or not set(z).issubset(ATOM_MASSES):
        raise ValueError("unsupported_or_noninteger_source_atomic_number")
    return rows, z, xyz


def author_vibrational_modes(rows, z, xyz):
    """Author mass-weighted Hessian eigensystem, with explicit quality auditing.

    Float64 eigensolution is a declared numerical adaptation. The source's
    square-root-of-negative policy is never silently applied: physical unstable
    modes are audited before its 5/6 lowest-eigenvalue rigid-mode removal.
    """
    atom_count = len(z)
    hessian = np.stack([np.asarray(rows[i], dtype=np.float64)
                        for i in range(10 + 3 * atom_count, 10 + 6 * atom_count)])
    if hessian.shape != (3 * atom_count, 3 * atom_count) or not np.isfinite(hessian).all():
        raise ValueError("nonfinite_or_invalid_hessian")
    masses = np.asarray([ATOM_MASSES[int(atomic_number)] for atomic_number in z])
    weights = np.repeat(masses ** -0.5, 3)
    weighted = 0.5 * (hessian + hessian.T) * weights[:, None] * weights[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(weighted)
    centered = xyz - np.average(xyz, axis=0, weights=masses)
    linear = bool(np.linalg.matrix_rank(centered, tol=1e-4) <= 1)
    rigid_count = 5 if linear else 6
    if len(eigenvalues) <= rigid_count:
        raise ValueError("no_vibrational_modes")
    signed_frequencies = (np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues) * HESSIAN_TO_SI)
                          / (2 * np.pi * LIGHT_CM_HZ))
    physical = np.argsort(np.abs(eigenvalues))[rigid_count:]
    minimum = float(signed_frequencies[physical].min())
    if minimum < -20.0:
        raise ValueError("unstable_vibrational_mode_below_minus20_cm-1")
    # Match the upstream hessfreq frequency/mode ordering after the audit above.
    remaining = eigenvalues[rigid_count:]
    if (remaining <= 0).any():
        raise ValueError("author_hessfreq_nonpositive_vibrational_eigenvalue")
    frequencies = np.sqrt(remaining * HESSIAN_TO_SI) / (2 * np.pi * LIGHT_CM_HZ) * 0.965
    modes = (-eigenvectors[:, rigid_count:].T * weights).reshape(-1, atom_count, 3)
    return frequencies, modes, {"linear": linear, "minimum_physical_frequency_cm-1": minimum}


def _raman_activities(rows, z, modes):
    atom_count = len(z)
    derivative = np.stack([np.asarray(rows[i], dtype=np.float64)
                           for i in range(10 + 2 * atom_count, 10 + 3 * atom_count)])
    if derivative.shape != (atom_count, 18) or not np.isfinite(derivative).all():
        raise ValueError("nonfinite_or_invalid_polarizability_derivative")
    tensor = np.einsum("mnc,ncd->md", modes, derivative.reshape(atom_count, 3, 6))
    xx, xy, yy, xz, zy, zz = tensor.T
    alpha = (xx + yy + zz) / 3
    gamma_squared = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
    gamma_squared += 3 * (xy ** 2 + xz ** 2 + zy ** 2)
    return (45 * alpha ** 2 + 7 * gamma_squared) * RAMAN_COEFFICIENT


def _normalized(values, maximum):
    if not np.isfinite(values).all() or (values < 0).any() or float(values.max()) <= 0:
        raise ValueError("nonfinite_or_nonpositive_raman_activity_spectrum")
    return (values / values.max() * maximum).astype(np.float32)


def labels_from_source(text):
    """Return independent route availability; a rejected Raman never drops UV."""
    rows, z, xyz = parse_source_csv(text)
    spectra = {name: np.zeros(spec["shape"], dtype=np.float32) for name, spec in LABEL_SPECS.items()}
    reasons = {name: "" for name in LABEL_SPECS}
    diagnostics = {}
    try:
        frequencies, modes, diagnostics = author_vibrational_modes(rows, z, xyz)
        activity = _raman_activities(rows, z, modes)
        for route, maximum in (("raman_forward", 1.0), ("raman_reverse", 100.0)):
            spec = LABEL_SPECS[route]
            axis = np.linspace(*spec["axis"], spec["shape"][0])
            spectra[route] = _normalized(author_lorentz_broadening(
                frequencies, activity, axis, spec["sigma_parameter"]), maximum)
    except (ValueError, np.linalg.LinAlgError) as error:
        reasons["raman_forward"] = reasons["raman_reverse"] = str(error)
        spectra["raman_forward"].fill(0)
        spectra["raman_reverse"].fill(0)
    try:
        energies = np.asarray(rows[8], dtype=np.float64)
        dipoles = np.asarray(rows[9], dtype=np.float64).reshape(-1, 3)
        if energies.shape != (10,) or dipoles.shape != (10, 3):
            raise ValueError("uv_requires_exactly_10_excited_states")
        if not np.isfinite(energies).all() or not np.isfinite(dipoles).all() or (energies <= 0).any():
            raise ValueError("nonfinite_or_nonpositive_uv_excitation")
        strengths = (2 / 3) * (energies / 27.21138) * ((dipoles / 2.541746) ** 2).sum(axis=1)
        spec = LABEL_SPECS["uv_forward"]
        axis = np.linspace(*spec["axis"], spec["shape"][0])
        uv = author_gaussian_broadening(energies, strengths, axis, spec["sigma_parameter"])
        if not np.isfinite(uv).all() or (uv < 0).any():
            raise ValueError("nonfinite_or_negative_broadened_uv")
        spectra["uv_forward"] = uv.astype(np.float32)
        if not np.isfinite(spectra["uv_forward"]).all():
            raise ValueError("broadened_uv_overflows_float32_storage")
    except (ValueError, FloatingPointError) as error:
        reasons["uv_forward"] = str(error)
        spectra["uv_forward"].fill(0)
    metadata = {"source_qm9s_id": int(float(rows[0][0])), "source_qm9_id": int(float(rows[0][1])),
                "source_smiles": rows[0][2], "source_n_atoms": len(z),
                **{"source_" + name: value for name, value in diagnostics.items()}}
    return z, xyz.astype(np.float32), spectra, reasons, metadata


_WORKER_ARCHIVE = None
_WORKER_THREAD_LIMIT = None


def _worker_init(source_zip, threads):
    global _WORKER_ARCHIVE, _WORKER_THREAD_LIMIT
    _WORKER_ARCHIVE = zipfile.ZipFile(source_zip)
    # Limit native BLAS pools after numpy import as well as through launch env.
    from threadpoolctl import threadpool_limits
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=threads)


def _source_identity_diagnostics(row, z, xyz, source):
    """Quarantine parseable identity conflicts without changing locked metadata.

    This handles semantic pairing failures only. Malformed CSVs, unsupported
    atomic numbers, nonfinite geometry and archive integrity failures still
    fail closed through their existing checks.
    """
    from rdkit import Chem, rdBase
    rejected = []
    if source["source_qm9_id"] != int(row["qm9_id"]):
        rejected.append("source_registry_qm9_id_mismatch")
    if source["source_qm9s_id"] != int(row["qm9s_id"]):
        rejected.append("source_registry_qm9s_id_mismatch")
    if source["source_smiles"] != row["smiles"]:
        rejected.append("source_registry_smiles_mismatch")
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(source["source_smiles"])
        molecule = Chem.AddHs(molecule) if molecule is not None else None
    geometry_elements = Counter(z.tolist())
    smiles_elements = Counter(atom.GetAtomicNum() for atom in molecule.GetAtoms()) if molecule is not None else Counter()
    if molecule is None:
        rejected.append("source_smiles_not_parseable")
    else:
        if molecule.GetNumAtoms() != len(z) or xyz.shape != (len(z), 3):
            rejected.append("source_smiles_geometry_atom_count_or_coordinate_shape_mismatch")
        if smiles_elements != geometry_elements:
            rejected.append("source_smiles_geometry_elemental_composition_mismatch")
    return {
        "source_identity_available": not bool(rejected),
        "source_identity_reason": ";".join(rejected),
        "source_identity_reasons": rejected,
        "source_smiles_element_counts": json.dumps(dict(sorted(smiles_elements.items())), sort_keys=True),
        "source_geometry_element_counts": json.dumps(dict(sorted(geometry_elements.items())), sort_keys=True),
        "source_smiles_n_atoms_with_hydrogens": molecule.GetNumAtoms() if molecule is not None else -1,
    }


def _convert_record(row):
    member = _WORKER_ARCHIVE.getinfo(row["source_zip_member"])
    if member.CRC != int(row["source_crc32"]):
        raise ValueError(f"QM9S member CRC mismatch: {member.filename}")
    z, xyz, labels, reasons, source = labels_from_source(_WORKER_ARCHIVE.read(member).decode())
    source.update(_source_identity_diagnostics(row, z, xyz, source))
    if not source["source_identity_available"]:
        for route, values in labels.items():
            values.fill(0)
            reasons[route] = ";".join(filter(None, (source["source_identity_reason"], reasons[route])))
    return z, xyz, labels, reasons, source


def _bounded_results(rows, source_zip, workers, threads):
    if workers == 1:
        _worker_init(source_zip, threads)
        try:
            yield from map(_convert_record, rows)
        finally:
            _WORKER_ARCHIVE.close()
            _WORKER_THREAD_LIMIT.restore_original_limits()
        return
    import multiprocessing
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(source_zip, threads)) as pool:
        iterator = iter(rows)
        pending = deque()
        for _ in range(2 * workers):
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(_convert_record, row))
        while pending:
            yield pending.popleft().result()
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(_convert_record, row))


def source_rows(index, registry, limit_per_split=0):
    """Read only legacy assignment metadata, never its stored 1024-point labels."""
    index = Path(index).expanduser().resolve()
    root = index if index.is_dir() else index.parent
    database = root / "index.sqlite" if index.is_dir() else index
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if provenance.get("format") != "raw_records_v1" or provenance.get("family") != "qm9s":
        raise ValueError("Expected the full legacy QM9S raw_records_v1 index")
    index_hash = sha256(database)
    if index_hash != provenance.get("index_sha256"):
        raise ValueError("Legacy raw-record index SHA256 mismatch")
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        rows = pd.read_sql_query("SELECT id,smiles,group_key,split FROM records ORDER BY id", connection)
    counts = rows["split"].value_counts().to_dict()
    if counts != FULL_SPLIT_COUNTS:
        raise ValueError(f"Full source split counts differ: {counts}; expected {FULL_SPLIT_COUNTS}")
    if rows["id"].duplicated().any() or rows.groupby("group_key")["split"].nunique().max() != 1:
        raise ValueError("Duplicate records or molecular identity crossing legacy splits")
    rows["qm9_id"] = rows["id"].str.removeprefix("qm9s:").astype("int64")
    registered = pd.read_parquet(registry)
    registry_hash = sha256(registry)
    if registry_hash != provenance.get("sources", {}).get(str(Path(registry).resolve())):
        raise ValueError("Registry is not authenticated by the legacy raw-record provenance")
    required = {"qm9_id", "qm9s_id", "inchikey14", "split", "source_zip_member", "source_crc32"}
    if not required.issubset(registered.columns):
        raise ValueError(f"Registry lacks fields: {sorted(required - set(registered.columns))}")
    registered = registered[sorted(required)].rename(columns={"split": "registry_split"})
    rows = rows.merge(registered, on="qm9_id", how="left", validate="one_to_one", indicator=True)
    if (rows["_merge"] != "both").any() or not rows["inchikey14"].equals(rows["group_key"]):
        raise ValueError("Legacy record identities do not match source registry")
    if not rows["registry_split"].equals(rows["split"]):
        raise ValueError("Use qm9s_locked registry; its assignments must equal the legacy index")
    rows = rows.drop(columns="_merge").sort_values("id").reset_index(drop=True)
    if limit_per_split:
        rows = rows.groupby("split", sort=False).head(limit_per_split).reset_index(drop=True)
    return rows, provenance, {str(database): index_hash, str(provenance_path): sha256(provenance_path),
                              str(Path(registry).resolve()): registry_hash}


def _full_inchikey(smiles):
    from rdkit import Chem, rdBase
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return Chem.MolToInchiKey(molecule) or None


def pretraining_overlap(rows, pretraining_index):
    """Fail closed on protected identity exposure in train OR internal monitor."""
    root = Path(pretraining_index).expanduser().resolve()
    database = root / "index.sqlite" if root.is_dir() else root
    provenance_file = database.parent / "provenance.json"
    provenance = json.loads(provenance_file.read_text())
    digest = sha256(database)
    if provenance.get("index_sha256") != digest:
        raise ValueError("Pretraining paired-index SHA256 does not match its provenance")
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        columns = {item[1] for item in connection.execute("PRAGMA table_info(molecules)")}
        if not {"group_key", "split"}.issubset(columns):
            raise ValueError("Pretraining molecules table lacks identity/split fields")
        pairs = connection.execute("SELECT DISTINCT group_key,split FROM molecules").fetchall()
    if not pairs or any(not isinstance(key, str) or len(key) != 14 for key, _ in pairs):
        raise ValueError("Pretraining group keys must be nonempty InChIKey14 identities")
    keys = {key for key, _ in pairs}
    overlaps = {split: sorted(set(part["group_key"]) & keys) for split, part in rows.groupby("split")}
    if overlaps.get("val") or overlaps.get("test"):
        raise ValueError("QM9S protected val/test identities occur in the selected pretraining index: "
                         + json.dumps({key: len(value) for key, value in overlaps.items()}))
    return {"index": str(database), "index_sha256": digest,
            "source_pretraining_index": str(database), "source_pretraining_index_sha256": digest,
            "provenance_sha256": sha256(provenance_file), "unique_pretraining_keys": len(keys),
            "pretraining_partitions": dict(Counter(split for _, split in pairs)),
            "overlap_identity_counts": {key: len(value) for key, value in overlaps.items()},
            "protected_val_test_overlap_is_zero": True,
            "eval_overlap_count": 0,
            "scope": "selected paired-index pool including train and internal monitor; not external official pretraining"}


def load_spectromol_features(directory):
    """Use released feature rows; never invent peak sorting or feature selection."""
    if directory is None:
        return {}, {"available": False, "reason": "author_feature_directory_not_provided"}
    root = Path(directory).expanduser().resolve()
    manifest = json.loads((root / "sources.json").read_text())
    if not manifest.get("revision") or not isinstance(manifest.get("files"), dict):
        raise ValueError("SpectroMol sources.json requires a pinned revision and files mapping")
    sources = {str(root / "sources.json"): sha256(root / "sources.json")}
    filenames = {"uv_features": "uv.csv", "ir_features": "ir_82.csv"}
    frames = {}
    for filename in ("smiles.csv", "uv.csv", "ir_82.csv"):
        digest = sha256(root / filename)
        if digest != manifest["files"].get(filename, {}).get("sha256"):
            raise ValueError(f"SpectroMol feature CSV SHA256 mismatch: {filename}")
        sources[str(root / filename)] = digest
        frames[filename] = pd.read_csv(root / filename)
    smiles = frames["smiles.csv"]
    if list(smiles.columns) != ["smiles"] or smiles["smiles"].isna().any():
        raise ValueError("Expected author smiles.csv with exactly one nonmissing smiles column")
    keys = [_full_inchikey(value) for value in smiles["smiles"]]
    mappings, conflicts = {}, {}
    for route, filename in filenames.items():
        frame = frames[filename]
        if list(frame.columns) != FEATURE_SPECS[route]["columns"] or len(frame) != len(smiles):
            raise ValueError(f"Author feature column/row alignment mismatch: {filename}")
        # Detect conflicts before float32 rounding, then store the selected
        # vectors in the benchmark's declared float32 representation.
        values = frame.to_numpy(dtype=np.float64)
        route_map, conflict_keys = {}, {}
        peak_count = values.shape[1] // 2
        upper_bound = 15.0 if route == "uv_features" else 4000.0
        for key, vector in zip(keys, values, strict=True):
            if key is None:
                continue
            if not np.isfinite(vector).all() or (vector < 0).any():
                conflict_keys[key] = "nonfinite_or_negative_author_peak_features"
            elif not (vector[peak_count:] > 0).any():
                conflict_keys[key] = "no_positive_intensity_in_author_peak_features"
            elif (vector[:peak_count][vector[peak_count:] > 0] > upper_bound).any():
                conflict_keys[key] = "observed_author_peak_outside_declared_axis"
            elif key in route_map and not np.array_equal(route_map[key], vector):
                conflict_keys[key] = "conflicting_author_features_for_full_inchikey"
            else:
                route_map[key] = vector
        for key in conflict_keys:
            route_map.pop(key, None)
        route_map = {key: vector.astype(np.float32) for key, vector in route_map.items()}
        mappings[route] = (route_map, conflict_keys)
        conflicts[route] = len(conflict_keys)
    return mappings, {"available": True, "manifest": manifest, "source_hashes": sources,
                      "rows": len(smiles), "invalid_smiles_rows": sum(key is None for key in keys),
                      "unique_full_inchikeys": len({key for key in keys if key}),
                      "conflicting_or_invalid_feature_identity_counts": conflicts,
                      "identity": "full_standard_InChIKey_from_released_SMILES",
                      "duplicate_policy": "identical_vectors_allowed; any conflicting_or_invalid_vector_rejects_entire_identity_route",
                      "peak_generation": "not_reconstructed; published_columns_and_padding_preserved"}


def _binary_to_npy(raw_path, final_path, dtype, shape):
    result = np.lib.format.open_memmap(final_path, mode="w+", dtype=dtype, shape=shape)
    flat = result.reshape(-1)
    with Path(raw_path).open("rb") as source:
        for start in range(0, flat.size, 1 << 20):
            chunk = np.fromfile(source, dtype=dtype, count=min(1 << 20, flat.size - start))
            if not len(chunk):
                raise ValueError("Truncated temporary geometry array")
            flat[start:start + len(chunk)] = chunk
        if source.read(1):
            raise ValueError("Extra temporary geometry data")
    result.flush()
    del result
    Path(raw_path).unlink()


def prepare_optical_benchmark(index, registry, source_zip, output, *, limit_per_split=0,
                              workers=1, threads=1, progress_every=1000,
                              pretraining_index=None, spectromol_features=None):
    """Build a fresh completed dataset, retaining rejected routes as metadata rows."""
    if min(workers, threads, progress_every) < 1 or limit_per_split < 0:
        raise ValueError("workers/threads/progress_every must be positive; limit cannot be negative")
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"A new output directory is required: {output}")
    source_zip, registry = Path(source_zip).expanduser().resolve(), Path(registry).expanduser().resolve()
    source_file, license_file = SOURCE_DIRECTORY / "spectra_simulator.py", SOURCE_DIRECTORY / "LICENSE"
    if sha256(source_file) != AUTHOR_SOURCE_SHA256 or sha256(license_file) != AUTHOR_LICENSE_SHA256:
        raise ValueError("Pinned author formula/license SHA256 mismatch")
    formula_parity = check_author_formula_parity()
    rows, legacy_provenance, sources = source_rows(index, registry, 0)
    if pretraining_index is None:
        raise ValueError("--pretraining-index is required to certify protected QM9S assignments")
    overlap_audit = pretraining_overlap(rows, pretraining_index)
    if limit_per_split:
        rows = rows.groupby("split", sort=False).head(limit_per_split).reset_index(drop=True)
    rows["inchikey"] = [_full_inchikey(value) for value in rows["smiles"]]
    if rows["inchikey"].isna().any() or not rows["inchikey"].str[:14].equals(rows["inchikey14"]):
        raise ValueError("Legacy source SMILES do not reproduce locked InChIKey14 identities")
    features, features_provenance = load_spectromol_features(spectromol_features)
    source_hash = sha256(source_zip)
    source_expected = legacy_provenance.get("sources", {}).get(str(source_zip))
    if source_hash != source_expected:
        raise ValueError("QM9S ZIP is not the source authenticated by the legacy raw-record index")
    sources[str(source_zip)] = source_hash
    sources[str(source_file)] = AUTHOR_SOURCE_SHA256
    sources[str(license_file)] = AUTHOR_LICENSE_SHA256
    output.mkdir(parents=True, exist_ok=False)
    arrays = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=np.float32,
                                             shape=(len(rows), *spec["shape"]))
              for name, spec in ARRAY_SPECS.items()}
    geometry_files = {name: (output / f".{name}.bin").open("xb")
                      for name in ("atomic_numbers", "positions", "heavy_atomic_numbers", "heavy_positions")}
    metadata, quality, atom_offset, heavy_offset = [], [], 0, 0
    row_records = rows.to_dict("records")
    try:
        converted = _bounded_results(row_records, str(source_zip), workers, threads)
        for position, (row, result) in enumerate(zip(row_records, converted, strict=True)):
            z, xyz, labels, reasons, diagnostics = result
            heavy = z != 1
            z.tofile(geometry_files["atomic_numbers"])
            xyz.tofile(geometry_files["positions"])
            z[heavy].tofile(geometry_files["heavy_atomic_numbers"])
            xyz[heavy].tofile(geometry_files["heavy_positions"])
            record = {**row, **diagnostics, "row_index": position,
                      "atom_start": atom_offset, "atom_stop": atom_offset + len(z), "n_atoms": len(z),
                      "heavy_atom_start": heavy_offset, "heavy_atom_stop": heavy_offset + int(heavy.sum()),
                      "n_heavy_atoms": int(heavy.sum()),
                      "geometry_available": diagnostics["source_identity_available"],
                      "geometry_reason": diagnostics["source_identity_reason"],
                      "heavy_geometry_available": diagnostics["source_identity_available"] and bool(heavy.any()),
                      "heavy_geometry_reason": diagnostics["source_identity_reason"]}
            if not diagnostics["source_identity_available"]:
                quality.append({"id": row["id"], "split": row["split"], "route": "source_identity",
                    "reason": diagnostics["source_identity_reason"],
                    "reasons": diagnostics["source_identity_reasons"],
                    "source_zip_member": row["source_zip_member"],
                    "registry_qm9_id": int(row["qm9_id"]), "registry_qm9s_id": int(row["qm9s_id"]),
                    "registry_smiles": row["smiles"], "inchikey14": row["inchikey14"],
                    "source_details": {name: value for name, value in diagnostics.items()
                                       if name.startswith("source_")}})
            for route, spec in FEATURE_SPECS.items():
                reason = "author_feature_directory_not_provided"
                values = np.zeros(spec["shape"], dtype=np.float32)
                if not diagnostics["source_identity_available"]:
                    reason = diagnostics["source_identity_reason"]
                elif route in features:
                    mapping, conflicts = features[route]
                    if row["inchikey"] in conflicts:
                        reason = conflicts[row["inchikey"]]
                    elif row["inchikey"] not in mapping:
                        reason = "full_inchikey_missing_from_author_features"
                    else:
                        values, reason = mapping[row["inchikey"]], ""
                labels[route], reasons[route] = values, reason
            for route, values in labels.items():
                arrays[route][position] = values
                record[route + "_available"] = not bool(reasons[route])
                record[route + "_reason"] = reasons[route]
                if reasons[route]:
                    quality.append({"id": row["id"], "split": row["split"], "route": route,
                                    "reason": reasons[route], "source_zip_member": row["source_zip_member"]})
            for route, required_arrays in ROUTE_ARRAYS.items():
                record[route + "_available"] = all(record[name + "_available"] for name in required_arrays)
                record[route + "_reason"] = ";".join(dict.fromkeys(
                    record[name + "_reason"] for name in required_arrays if record[name + "_reason"]))
            metadata.append(record)
            atom_offset += len(z)
            heavy_offset += int(heavy.sum())
            if (position + 1) % progress_every == 0:
                print(json.dumps({"processed": position + 1, "total": len(rows),
                                  "route_rejections": dict(Counter(x["route"] for x in quality))}), flush=True)
    finally:
        for array in arrays.values():
            array.flush()
        for handle in geometry_files.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
    del arrays
    for name, count, width, dtype in (("atomic_numbers", atom_offset, None, np.int64),
                                      ("positions", atom_offset, 3, np.float32),
                                      ("heavy_atomic_numbers", heavy_offset, None, np.int64),
                                      ("heavy_positions", heavy_offset, 3, np.float32)):
        shape = (count,) if width is None else (count, width)
        _binary_to_npy(output / f".{name}.bin", output / f"{name}.npy", dtype, shape)
    table = pd.DataFrame(metadata)
    table.to_parquet(output / "meta.parquet", index=False)
    _atomic_json(output / "quality.json", quality)
    _atomic_json(output / "pretraining_overlap.json", overlap_audit)
    artifacts = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                 for path in sorted(output.iterdir()) if path.is_file()}
    availability = {route: {split: int(part[route + "_available"].sum())
                            for split, part in table.groupby("split")} for route in ARRAY_SPECS}
    route_counts = {route: {split: int(part[route + "_available"].sum())
                           for split, part in table.groupby("split")} for route in ROUTE_ARRAYS}
    identity_rejections = [item for item in quality if item["route"] == "source_identity"]
    identity_summary = {
        "quarantined_rows": len(identity_rejections),
        "by_split": {split: sum(item["split"] == split for item in identity_rejections)
                     for split in ("train", "val", "test")},
        "by_reason": dict(Counter(reason for item in identity_rejections for reason in item["reasons"])),
        "all_record_rows_retained": len(table), "primary_identities_and_splits_unchanged": True,
        "policy": "original_geometry_saved_for_audit; geometry_and_all_five_routes_unavailable; all_label_arrays_zero",
        "malformed_source_policy": "fail_closed; only_parseable_semantic_identity_conflicts_quarantined",
    }
    stored_specs = json.loads(json.dumps(ARRAY_SPECS))
    for name, spec in FEATURE_SPECS.items():
        if features_provenance["available"]:
            stored_specs[name]["source_sha256"] = features_provenance["manifest"]["files"][spec["source_csv"]]["sha256"]
            stored_specs[name]["source_revision"] = features_provenance["manifest"]["revision"]
    provenance = {
        "format": FORMAT, "paper_original_split": False, "bounded": bool(limit_per_split),
        "counts": table["split"].value_counts().to_dict(), "full_source_counts": FULL_SPLIT_COUNTS,
        "assignment_origin": "unchanged_legacy_qm9s_raw_records_v1_and_locked_registry",
        "no_legacy_spectral_values_read": True, "source_hashes": sources,
        "label_specs": stored_specs, "availability": availability, "route_counts": route_counts,
        "route_arrays": ROUTE_ARRAYS, "artifacts": artifacts,
        "pretraining_overlap_audit": overlap_audit, "spectromol_features": features_provenance,
        "source_identity_quarantine": identity_summary,
        "author_formula_parity": formula_parity,
        "author": {"repository": "https://github.com/WeiHuQLU/DetaNet", "commit": AUTHOR_COMMIT,
                   "source_sha256": AUTHOR_SOURCE_SHA256, "license_sha256": AUTHOR_LICENSE_SHA256},
        "formula_implementation_sha256": sha256(Path(__file__)),
        "config": {"limit_per_split": limit_per_split, "workers": workers, "threads_per_worker": threads,
                   "pretraining_index": str(pretraining_index), "spectromol_features": str(spectromol_features)},
        "numerical_adaptations": ["float64_numpy_eigh_and_source_derivative_algebra_then_float32_storage",
            "linear_molecules_detected_by_mass_centered_geometry_rank_tolerance_1e-4",
            "physical_instability_audited_before_author_lowest_eigenvalue_rigid_mode_removal",
            "unavailable_routes_retain_record_and_zero_storage_with_explicit_availability"],
        "geometry": {"units": "Angstrom", "source": "observed_QM9S_with_explicit_hydrogens",
                     "heavy_geometry": "source_order_after_atomic_number_1_removal; no new conformer",
                     "identity_conflicts": "saved_for_audit_only; geometry_available_and_all_route_flags_false"},
        "protocol_limitations": ["not_original_DetaNet_test_or_training_budget",
            "Raman_is_activity_not_temperature_or_laser_dependent_intensity",
            "reverse_Raman_is_common_protocol_not_certified_original_SpectroMol_input",
            "SpectroMol_published_features_joined_by_full_identity_not_unpublished_peak_generation_or_original_split"],
    }
    _atomic_json(output / "provenance.json", provenance)
    _atomic_json(output / "COMPLETE.json", {"format": FORMAT, "complete": True, "rows": len(table),
                 "provenance_sha256": sha256(output / "provenance.json"),
                 "metadata_sha256": artifacts["meta.parquet"]["sha256"]})
    print(json.dumps({"output": str(output), "counts": provenance["counts"], "availability": availability,
                      "route_counts": route_counts, "source_identity_quarantine": identity_summary,
                      "complete": True}), flush=True)
    return provenance


class OpticalBenchmarkDataset:
    """Read completed benchmark arrays via read-only mmap, with optional filtering."""
    def __init__(self, root, split=None, route=None, available_only=False, verify=False):
        self.root = Path(root).expanduser().resolve()
        marker = json.loads((self.root / "COMPLETE.json").read_text())
        if not marker.get("complete") or marker.get("format") != FORMAT:
            raise ValueError("Optical dataset preparation did not complete")
        if sha256(self.root / "provenance.json") != marker["provenance_sha256"]:
            raise ValueError("Optical provenance SHA256 mismatch")
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if sha256(self.root / "meta.parquet") != marker["metadata_sha256"]:
            raise ValueError("Optical metadata SHA256 mismatch")
        if verify:
            for filename, info in self.provenance["artifacts"].items():
                if sha256(self.root / filename) != info["sha256"]:
                    raise ValueError(f"Optical artifact SHA256 mismatch: {filename}")
        self.specs = self.provenance["label_specs"]
        self.metadata = pd.read_parquet(self.root / "meta.parquet")
        if self.metadata.groupby("inchikey14")["split"].nunique().max() != 1:
            raise ValueError("Optical molecular identities cross splits")
        if self.metadata["id"].duplicated().any():
            raise ValueError("Duplicate optical record IDs")
        if split is not None:
            if split not in ("train", "val", "test"):
                raise ValueError("Unknown optical split")
            self.metadata = self.metadata[self.metadata["split"] == split]
        routes = {**{name: [name] for name in self.specs}, **ROUTE_ARRAYS}
        if route is not None and route not in routes:
            raise ValueError(f"Unknown optical route: {route}")
        if available_only:
            if route is None:
                raise ValueError("available_only requires a route")
            self.metadata = self.metadata[self.metadata[route + "_available"]]
        self.metadata = self.metadata.reset_index(drop=True)
        self.frame = self.metadata
        self.arrays = {}

    def __len__(self):
        return len(self.metadata)

    def _array(self, name):
        if name not in self.arrays:
            self.arrays[name] = np.load(self.root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        return self.arrays[name]

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        result = {name: row[name] for name in ("id", "smiles", "inchikey14", "split", "qm9_id")}
        result["availability"] = {route: bool(row[route + "_available"])
                                  for route in (*self.specs, *ROUTE_ARRAYS)}
        for name in ("geometry", "heavy_geometry", "source_identity"):
            result["availability"][name] = bool(row[name + "_available"])
        for route in self.specs:
            result[route] = self._array(route)[int(row["row_index"])]
        for name, prefix, atomic_numbers, positions in (
                ("geometry", "atom", "atomic_numbers", "positions"),
                ("heavy_geometry", "heavy_atom", "heavy_atomic_numbers", "heavy_positions")):
            start, stop = int(row[prefix + "_start"]), int(row[prefix + "_stop"])
            result[name] = {"atomic_numbers": self._array(atomic_numbers)[start:stop],
                            "positions": self._array(positions)[start:stop]}
        return result

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = {}
        return state
