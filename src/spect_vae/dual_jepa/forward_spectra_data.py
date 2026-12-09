"""Immutable paired structure-to-spectrum inputs for the four forward tasks.

The source partitions, raw molecular geometries and spectra are never modified.
SECS values are read through their certified binary-C revision, while a fresh
QM9S IR array uses the pinned DetaNet normal-mode/dipole formula on the existing
optical benchmark rows.  No encoder, embedding cache or model is constructed.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import ast
import json
import os
from pathlib import Path
import sqlite3
import zipfile

import numpy as np
import pandas as pd

from .data import sha256

FORMAT = "forward_spectra_common_v1"
TASKS = ("ir", "c_nmr", "h_nmr", "hsqc")
SPLITS = ("train", "val", "test")
TASK_SPECS = {
    "ir": {"target_shape": [1, 3501], "axis": [500., 4000.], "unit": "cm^-1",
           "quantity": "IR_absorption", "line_shape": "author_Lorenz_broadening",
           "sigma": 15., "frequency_scale": .965, "normalization": "per_spectrum_max_to_1",
           "source": "QM9S_Hessian_and_dipole_derivatives", "geometry": "observed_all_H; UniMol_heavy_only",
           "comparison": "common_spectral_regression; not_original_DetaNet_derivative_chain"},
    "c_nmr": {"target_shape": [1, 512], "axis": [0., 300.], "unit": "ppm",
              "quantity": "binary_peak_presence", "representation": "secs_shift_binary512_v1",
              "normalization": "none_binary_0_1", "negative_index_policy": "author_Python_wrap_preserved",
              "source": "SECS_published_shift_list", "geometry": "existing_structure_only_heavy_atom_conformer",
              "comparison": "binned_whole_spectrum; not_atomwise_shift_MAE"},
    "h_nmr": {"target_shape": [1, 10000], "axis": [10., -2.], "unit": "ppm",
              "quantity": "continuous_intensity", "normalization": "per_spectrum_max_to_1_once",
              "source": "SECS_published_continuous_spectrum", "geometry": "existing_structure_only_heavy_atom_conformer",
              "comparison": "whole_spectrum; not_atomwise_shift_MAE"},
    "hsqc": {"target_shape": [1, 512, 512], "h_axis": [10., -2.], "c_axis": [300., 0.],
             "unit": "ppm", "quantity": "rasterized_cross_peak_intensity",
             "normalization": "per_image_max_to_1_once", "augmentation": False,
             "source": "SECS_published_seven_field_sparse_peaks",
             "rasterizer": "existing_rasterize_hsqc_peaks_resolution512_augmentFalse",
             "geometry": "existing_structure_only_heavy_atom_conformer",
             "comparison": "whole_2D_spectrum; not_SECS_reverse_retrieval_or_atomwise_shifts"},
}


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _file(path, expected=None):
    path = Path(path).resolve()
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError("Source artifact SHA mismatch: " + str(path))
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def _check_array(path, expected_shape=None, binary=False):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if expected_shape and list(array.shape) != list(expected_shape):
        raise ValueError("Unexpected source array shape: " + str(path))
    minimum, maximum, zeros = np.inf, -np.inf, 0
    for start in range(0, len(array), 512):
        block = np.asarray(array[start:start+512])
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite source array: " + str(path))
        if block.size:
            minimum, maximum = min(minimum, float(block.min())), max(maximum, float(block.max()))
            zeros += int((~np.any(block.reshape(len(block), -1), axis=1)).sum())
        if binary and not np.logical_or(block == 0, block == 1).all():
            raise ValueError("Nonbinary carbon target")
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "minimum": float(minimum) if array.size else None,
            "maximum": float(maximum) if array.size else None, "all_zero_rows": zeros,
            "full_finite_check": True}


def author_ir_label(text):
    """Pinned DetaNet mode/dipole chain, with constant scale canceled by max."""
    from .optical_data import parse_source_csv, author_vibrational_modes, author_lorentz_broadening
    rows, numbers, positions = parse_source_csv(text)
    frequencies, modes, _ = author_vibrational_modes(rows, numbers, positions)
    n = len(numbers)
    derivative = np.asarray([np.asarray(row, dtype=np.float64)
                             for row in rows[10+n:10+2*n]], dtype=np.float64)
    if derivative.shape != (n, 9) or not np.isfinite(derivative).all():
        raise ValueError("Malformed/nonfinite QM9S dipole derivatives")
    dipole = np.einsum("mnc,ncd->md", modes, derivative.reshape(n, 3, 3))
    intensities = np.square(dipole).sum(axis=1)
    values = author_lorentz_broadening(frequencies, intensities, np.linspace(500., 4000., 3501), sigma=15.)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() <= 0:
        raise ValueError("Nonpositive/nonfinite QM9S IR spectrum")
    return (values / values.max()).astype(np.float32)


def check_ir_formula_parity():
    """Numerically check both IR algebra and sigma=15 kernel against source AST."""
    import torch
    from .optical_data import SOURCE_DIRECTORY, AUTHOR_SOURCE_SHA256, author_lorentz_broadening
    source = SOURCE_DIRECTORY / "spectra_simulator.py"
    if sha256(source) != AUTHOR_SOURCE_SHA256:
        raise ValueError("Unauthenticated DetaNet formula source")
    definitions = [node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name in {"chain_rule_ir", "Lorenz_broadening"}]
    if len(definitions) != 2:
        raise ValueError("Pinned DetaNet formula definitions differ")
    namespace = {"torch": torch, "ir_coff": 1.}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    derivative = np.arange(18, dtype=np.float64).reshape(2, 3, 3) / 13
    modes = np.arange(24, dtype=np.float64).reshape(4, 2, 3) / 17
    actual = np.square(np.einsum("mnc,ncd->md", modes, derivative)).sum(axis=1)
    expected = namespace["chain_rule_ir"](torch.tensor(derivative), torch.tensor(modes)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    frequencies = np.asarray([700., 1400., 2100., 3100.])
    axis = np.linspace(500., 4000., 3501)
    observed = author_lorentz_broadening(frequencies, actual, axis, sigma=15.)
    original = namespace["Lorenz_broadening"](torch.tensor(frequencies), torch.tensor(expected),
                                             c=torch.tensor(axis), sigma=15.).numpy()
    np.testing.assert_allclose(observed, original, rtol=1e-12, atol=1e-12)
    return {"passed": True, "source_sha256": AUTHOR_SOURCE_SHA256,
            "chain_max_abs_error": float(np.max(np.abs(actual-expected))),
            "kernel_max_abs_error": float(np.max(np.abs(observed-original))),
            "constant_scale": "ir_coff_is_positive_global_scalar_canceled_by_per_spectrum_max",
            "sigma": 15., "device": "cpu", "model_forward_or_updates": 0}


_ZIP = None
_THREAD_LIMIT = None


def _init_ir_worker(archive):
    global _ZIP, _THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=1)
    _ZIP = zipfile.ZipFile(archive)


def _ir_worker(row):
    if not bool(row["source_identity_available"]):
        return np.zeros(3501, np.float32), "source_identity_quarantine"
    item = _ZIP.getinfo(row["source_zip_member"])
    if item.CRC != int(row["source_crc32"]):
        raise ValueError("QM9S ZIP member CRC changed")
    try:
        return author_ir_label(_ZIP.read(item).decode()), ""
    except ValueError as error:
        # The parent already quarantined physical mode failures for Raman.
        # Record exactly that rejection; malformed new derivatives fail closed.
        if str(error) in {"unstable_vibrational_mode_below_minus20_cm-1",
                          "author_hessfreq_nonpositive_vibrational_eigenvalue", "no_vibrational_modes"}:
            return np.zeros(3501, np.float32), str(error)
        raise


def _ir_results(records, archive, workers):
    import multiprocessing
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_ir_worker, initargs=(archive,)) as pool:
        iterator, pending = iter(records), deque()
        for _ in range(2*workers):
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(_ir_worker, row))
        while pending:
            yield pending.popleft().result()
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(_ir_worker, row))


def prepare_forward_spectra(output, optical_index, secs_index, pretraining_index,
                            *, workers=4, limit_per_split=0):
    """Create only new IR targets and immutable references to certified parents."""
    from tqdm import tqdm
    from .optical_data import OpticalBenchmarkDataset, pretraining_overlap
    from .secs_spectra_data import BINARY_FORMAT, BINARY_REPRESENTATION, MODALITIES
    if workers < 1 or limit_per_split < 0:
        raise ValueError("Invalid preparation bounds")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    optical_root, secs_root = Path(optical_index).resolve(), Path(secs_index).resolve()
    optical = OpticalBenchmarkDataset(optical_root)
    if optical.provenance.get("bounded"):
        raise ValueError("Parent optical index is bounded")
    secs_provenance = json.loads((secs_root/"provenance.json").read_text())
    if (secs_provenance.get("format") != BINARY_FORMAT or secs_provenance.get("status") != "certified"
            or secs_provenance.get("c_nmr_representation") != BINARY_REPRESENTATION):
        raise ValueError("Expected certified binary512 SECS revision")
    ir_root = Path(secs_provenance["ir_index"]).resolve()
    if sha256(ir_root/"provenance.json") != secs_provenance["ir_provenance_sha256"]:
        raise ValueError("SECS parent IR manifest changed")
    references, array_audits, rows, counts, overlap = {}, {}, {}, {}, {}

    def add(name, path, expected=None):
        references[name] = _file(path, expected)
        return references[name]["path"]

    add("optical_provenance", optical_root/"provenance.json")
    add("optical_complete", optical_root/"COMPLETE.json")
    for name in ("meta.parquet", "atomic_numbers.npy", "positions.npy", "heavy_atomic_numbers.npy", "heavy_positions.npy"):
        add("optical/"+name, optical_root/name, optical.provenance["artifacts"][name]["sha256"])
    add("secs_provenance", secs_root/"provenance.json")
    add("secs_ir_provenance", ir_root/"provenance.json", secs_provenance["ir_provenance_sha256"])
    add("conformers", ir_root/"conformers.sqlite", secs_provenance["ir_artifacts"]["conformers.sqlite"])
    all_rows = optical.metadata
    overlap["qm9s"] = pretraining_overlap(all_rows, pretraining_index)
    for split in SPLITS:
        name = f"{split}.parquet"
        add("secs/"+name, ir_root/name, secs_provenance["ir_artifacts"][name])
        frame = pd.read_parquet(ir_root/name)
        if not frame.smiles.is_unique or len(frame) != secs_provenance["counts"][split]["rows"]:
            raise ValueError("SECS source split identities/counts differ")
        availability = f"{split}_availability_common.npy"
        add("secs/"+availability, secs_root/availability, secs_provenance["artifacts"][availability])
        valid = np.load(secs_root/availability, mmap_mode="r", allow_pickle=False)
        if valid.shape != (len(frame), 4) or valid.dtype != np.bool_:
            raise ValueError("SECS availability shape/dtype changed")
        for suffix, shape, binary in (("h_nmr", (len(frame),10000), False),
                                       ("c_nmr_binary", (len(frame),512), True),
                                       ("hsqc_offsets", (len(frame)+1,), False),
                                       ("hsqc_peaks", None, False)):
            name = f"{split}_{suffix}.npy"
            add("secs/"+name, secs_root/name, secs_provenance["artifacts"][name])
            array_audits[name] = _check_array(secs_root/name, shape, binary)
        offsets = np.load(secs_root/f"{split}_hsqc_offsets.npy", mmap_mode="r")
        peaks = np.load(secs_root/f"{split}_hsqc_peaks.npy", mmap_mode="r")
        if offsets[0] != 0 or offsets[-1] != len(peaks) or (np.diff(offsets) < 0).any() or peaks.shape[1:] != (7,):
            raise ValueError("Sparse HSQC offsets/fields differ")
        rows[split] = frame
        counts[split] = {task: int(valid[:,MODALITIES.index(task)].sum())
                         for task in TASKS if task != "ir"}
        if split != "train" and any(counts[split][task] != len(frame) for task in TASKS if task != "ir"):
            raise ValueError("Held-out NMR availability is incomplete")
        if limit_per_split:
            counts[split] = {task: min(value, limit_per_split) for task, value in counts[split].items()}
    secs_rows = pd.concat([part[["inchikey14", "split"]].rename(columns={"inchikey14": "group_key"})
                           for part in rows.values()], ignore_index=True)
    if secs_rows.groupby("group_key")["split"].nunique().max() != 1:
        raise ValueError("SECS molecular identities cross protected splits")
    overlap["secs"] = pretraining_overlap(secs_rows, pretraining_index)
    if overlap["qm9s"]["index_sha256"] != secs_provenance["pretraining_index_sha256"]:
        raise ValueError("Selected pretraining pool differs from certified SECS source")
    symbols, statuses, conformers = Counter(), Counter(), 0
    from rdkit import Chem
    periodic = Chem.GetPeriodicTable()
    with sqlite3.connect((ir_root/"conformers.sqlite").as_uri()+"?mode=ro", uri=True) as db:
        for smiles, payload in tqdm(db.execute("SELECT smiles,payload FROM conformers"), desc="Audit structure-only geometries"):
            record = json.loads(payload)
            z = [periodic.GetAtomicNumber(symbol) for symbol in record["symbols"]]
            xyz = np.asarray(record["positions"], np.float32)
            if not 0 < len(z) <= 256 or 1 in z or xyz.shape != (len(z),3) or not np.isfinite(xyz).all():
                raise ValueError("Invalid/unsupported source conformer")
            symbols.update(z); statuses[record.get("status", "unspecified")] += 1; conformers += 1
        db_keys = {item[0] for item in db.execute("SELECT smiles FROM conformers")}
    if set().union(*(set(frame.smiles) for frame in rows.values())) != db_keys:
        raise ValueError("SECS conformer identity coverage changed")
    geometry_audit = {"conformers": conformers, "atomic_number_counts": dict(sorted(symbols.items())),
                      "maximum_atomic_number": max(symbols),
                      "atoms_above_36": sum(count for z,count in symbols.items() if z > 36),
                      "statuses": dict(statuses), "no_new_conformers": True,
                      "all_methods_use_same_SECS_heavy_coordinates": True}
    _write(root/"source_checks.json", {"references": references, "arrays": array_audits,
                                       "geometry": geometry_audit, "pretraining_overlap": overlap})
    print(json.dumps({"stage": "parents_certified", "geometry": geometry_audit}), flush=True)
    archive_paths = [path for path in optical.provenance["source_hashes"] if path.endswith("qm9s_csv.zip")]
    if len(archive_paths) != 1:
        raise ValueError("Exactly one authenticated QM9S ZIP source is required")
    archive = archive_paths[0]
    add("qm9s_zip", archive, optical.provenance["source_hashes"][archive])
    selected = optical.metadata.copy()
    if limit_per_split:
        selected = selected.groupby("split", sort=False).head(limit_per_split)
    selected = selected.reset_index(drop=True)
    selected.to_parquet(root/"ir_metadata.parquet", index=False)
    targets = np.lib.format.open_memmap(root/"ir_targets.npy", mode="w+", dtype=np.float32,
                                        shape=(len(selected),3501))
    availability = np.zeros(len(selected), dtype=np.bool_)
    rejections = []
    for i,(values, reason) in enumerate(tqdm(_ir_results(selected.to_dict("records"), archive, workers),
                                             total=len(selected), desc="QM9S IR labels")):
        targets[i] = values
        availability[i] = not bool(reason)
        if reason:
            rejections.append({"id": selected.iloc[i]["id"], "split": selected.iloc[i]["split"], "reason": reason})
        if (i+1) % 2000 == 0:
            targets.flush()
            _write(root/"progress.json", {"stage": "ir_labels", "processed": i+1, "total": len(selected)})
    targets.flush(); del targets
    np.save(root/"ir_availability.npy", availability, allow_pickle=False)
    for split in SPLITS:
        counts[split]["ir"] = int(availability[np.asarray(selected.split == split)].sum())
    _write(root/"ir_quality.json", rejections)
    parity = check_ir_formula_parity()
    _write(root/"ir_formula_parity.json", parity)
    _write(root/"pretraining_overlap.json", overlap)
    artifacts = {path.name: _file(path) for path in sorted(root.iterdir()) if path.is_file()}
    provenance = {"format": FORMAT, "status": "certified", "bounded": bool(limit_per_split),
                  "preparation_limit_per_split": limit_per_split, "task_specs": TASK_SPECS,
                  "counts": counts, "references": references, "artifacts": artifacts,
                  "source_checks": "source_checks.json", "pretraining_overlap": overlap,
                  "optical_index": str(optical_root), "secs_index": str(secs_root),
                  "secs_ir_index": str(ir_root), "geometry_audit": geometry_audit,
                  "ir_formula_parity": parity, "source_partitions_unchanged": True,
                  "source_identity_policy": "QM9S_parent_quarantine_kept_unavailable_for_all_methods",
                  "zero_target_policy": "real_zero_observation_retained_distinct_from_unavailable",
                  "identity": "locked_source_ids_SMILES_and_InChIKey14; no_new_random_split",
                  "code_sha256": sha256(__file__), "model_forward_or_optimizer_updates": 0,
                  "limitations": ["NMR_targets_are_SECS_simulated_spectra_not_atomwise_shifts",
                    "DetaNet_common_is_direct_spectrum_head_adaptation_not_paper_derivative_chain",
                    "NMR_DetaNet_uses_heavy_atom_coordinates_only_like_UniMol",
                    "external_official_pretraining_overlap_not_certified"]}
    _write(root/"provenance.json", provenance)
    _write(root/"COMPLETE.json", {"format": FORMAT, "complete": True,
                                "provenance_sha256": sha256(root/"provenance.json")})
    return provenance


class ForwardSpectraDataset:
    """Read-only structure/actual-spectrum pairs; targets never enter inputs."""
    def __init__(self, root, task, split, limit=0):
        if task not in TASKS or split not in SPLITS or limit < 0:
            raise ValueError("Unknown forward task/split or invalid limit")
        self.root, self.task, self.split = Path(root).resolve(), task, split
        marker = json.loads((self.root/"COMPLETE.json").read_text())
        if marker.get("format") != FORMAT or not marker.get("complete"):
            raise ValueError("Forward spectrum preparation is incomplete")
        if sha256(self.root/"provenance.json") != marker["provenance_sha256"]:
            raise ValueError("Forward spectrum provenance changed")
        self.provenance = json.loads((self.root/"provenance.json").read_text())
        self.task_specs = self.provenance["task_specs"]
        self.target_shape = tuple(self.task_specs[task]["target_shape"])
        self.arrays, self.connection, self.pid = {}, None, None
        if task == "ir":
            metadata = self.root/"ir_metadata.parquet"
            if sha256(metadata) != self.provenance["artifacts"][metadata.name]["sha256"]:
                raise ValueError("IR metadata changed")
            self.frame = pd.read_parquet(metadata)
            valid = self._array("ir_availability", self.root/"ir_availability.npy")
            positions = np.flatnonzero(valid & np.asarray(self.frame.split == split))
        else:
            ref = self.provenance["references"]["secs/"+split+".parquet"]
            if sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("SECS split metadata changed")
            self.frame = pd.read_parquet(ref["path"])
            from .secs_spectra_data import MODALITIES
            valid = self._array("availability", self._reference(split+"_availability_common.npy"))
            positions = np.flatnonzero(valid[:,MODALITIES.index(task)])
            prepared_limit = int(self.provenance["preparation_limit_per_split"])
            if prepared_limit:
                positions = positions[:prepared_limit]
        if len(positions) != self.provenance["counts"][split][task]:
            raise ValueError("Forward task count differs from prepared provenance")
        self.positions = positions[:limit] if limit else positions
        self.frame = self.frame.iloc[self.positions].reset_index(drop=True)
        self.metadata = self.frame

    def _reference(self, filename):
        return self.provenance["references"]["secs/"+filename]["path"]

    def _array(self, key, path):
        if key not in self.arrays:
            self.arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        return self.arrays[key]

    def __len__(self):
        return len(self.frame)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(arrays={}, connection=None, pid=None)
        return state

    def __getitem__(self, index):
        row, position = self.frame.iloc[index], int(self.positions[index])
        if self.task == "ir":
            optical_root = Path(self.provenance["optical_index"])
            geometries = {}
            for name,prefix,z_name,xyz_name in (("geometry","atom","atomic_numbers","positions"),
                                               ("heavy_geometry","heavy_atom","heavy_atomic_numbers","heavy_positions")):
                start,stop = int(row[prefix+"_start"]),int(row[prefix+"_stop"])
                geometries[name] = {"atomic_numbers": self._array(z_name,optical_root/(z_name+".npy"))[start:stop].copy(),
                                    "positions": self._array(xyz_name,optical_root/(xyz_name+".npy"))[start:stop].copy()}
            target = self._array("ir_targets",self.root/"ir_targets.npy")[position].copy()
            record_id = str(row.id)
        else:
            if self.pid != os.getpid():
                if self.connection is not None:
                    self.connection.close()
                path = Path(self.provenance["references"]["conformers"]["path"])
                self.connection = sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)
                self.pid = os.getpid()
            found = self.connection.execute("SELECT payload FROM conformers WHERE smiles=?",(row.smiles,)).fetchone()
            if found is None:
                raise ValueError("Missing certified structure-only conformer")
            raw = json.loads(found[0])
            from rdkit import Chem
            z = np.asarray([Chem.GetPeriodicTable().GetAtomicNumber(symbol) for symbol in raw["symbols"]],np.int64)
            geometry = {"atomic_numbers": z, "positions": np.asarray(raw["positions"],np.float32)}
            geometries = {name: {key:value.copy() for key,value in geometry.items()}
                          for name in ("geometry","heavy_geometry")}
            if self.task == "hsqc":
                from .secs_spectra_data import HSQC_FIELDS
                from .preprocessing import rasterize_hsqc_peaks
                offsets = self._array("hsqc_offsets",self._reference(self.split+"_hsqc_offsets.npy"))
                peaks = self._array("hsqc_peaks",self._reference(self.split+"_hsqc_peaks.npy"))
                start,stop = offsets[position:position+2]
                observation = [dict(zip(HSQC_FIELDS,peak)) for peak in peaks[start:stop]]
                target = rasterize_hsqc_peaks(observation,resolution=512,augment=False)
            else:
                suffix = "c_nmr_binary" if self.task == "c_nmr" else "h_nmr"
                target = np.asarray(self._array(suffix,self._reference(self.split+"_"+suffix+".npy"))[position],np.float32).copy()
            if self.task in {"h_nmr","hsqc"}:
                maximum = float(np.max(np.abs(target)))
                if maximum > 0:
                    target /= maximum
            record_id = str(row.record_id)
        target = target.reshape(self.target_shape).astype(np.float32,copy=False)
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite prepared target")
        return {"id": record_id, "molecule_id": str(row.inchikey14), "smiles": str(row.smiles),
                "inchikey14": str(row.inchikey14), "target": target, **geometries}


class ForwardSpectrumDataset(ForwardSpectraDataset):
    """Compatibility spelling and argument order used by the forward trainer."""
    def __init__(self, root, split, modality, group="jepa", limit=0):
        if group not in {"jepa"}:
            raise ValueError("Unknown forward method")
        self.group = group
        super().__init__(root,modality,split,limit)


class ForwardSpectrumCollator:
    def __init__(self, group):
        if group not in {"jepa"}:
            raise ValueError("Unknown forward method")
        self.group = group

    def __call__(self, rows):
        import torch
        from .optical_training import _geometry_batch
        return {"inputs": _geometry_batch(rows, heavy=True),
                "targets": torch.from_numpy(np.stack([row["target"] for row in rows])),
                "ids": [row["id"] for row in rows], "smiles": [row["smiles"] for row in rows],
                "molecule_ids": [row["molecule_id"] for row in rows]}
