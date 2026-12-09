"""Opt-in, exact C-NMR raw-input cache and fork-shared parent RAM loader.

This contains raw observed geometries and binary target bins, never molecular
representations. Existing datasets and their scientific provenance stay intact.
Only preparation reads SQLite/JSON/RDKit; a training item is entirely in RAM.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd

from .data import sha256
from .forward_spectra_data import FORMAT as SOURCE_FORMAT, SPLITS, ForwardSpectrumDataset, _write

FORMAT = "forward_spectra_cnmr_raw_memory_v1"
MODE = "parent_eager_numpy_readonly_fork_copy_on_write"
_LOADED = {}


def _authenticate_source(root):
    root = Path(root).resolve()
    marker = json.loads((root / "COMPLETE.json").read_text())
    digest = sha256(root / "provenance.json")
    provenance = json.loads((root / "provenance.json").read_text())
    if (marker.get("format") != SOURCE_FORMAT or marker.get("complete") is not True
            or marker.get("provenance_sha256") != digest
            or provenance.get("format") != SOURCE_FORMAT or provenance.get("status") != "certified"):
        raise ValueError("Source forward index is incomplete or changed")
    references = {"source_provenance": {"path": str(root / "provenance.json"), "sha256": digest},
                  "source_complete": {"path": str(root / "COMPLETE.json"), "sha256": sha256(root / "COMPLETE.json")}}
    names = ["conformers"]
    for split in SPLITS:
        names.extend("secs/" + split + suffix for suffix in
                     (".parquet", "_availability_common.npy", "_c_nmr_binary.npy"))
    for name in names:
        ref = dict(provenance["references"][name])
        if sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Selected C-NMR source SHA mismatch: " + name)
        references[name] = {"path": str(Path(ref["path"]).resolve()), "sha256": ref["sha256"]}
    return provenance, references


def _verify_references(references):
    for name, ref in references.items():
        if sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("C-NMR source changed: " + name)


def _raw_to_npy(raw_path, output, dtype, shape):
    """Write a .npy in bounded sequential blocks, then remove our own scratch."""
    target = np.lib.format.open_memmap(output, mode="w+", dtype=dtype, shape=shape)
    flat = target.reshape(-1)
    with Path(raw_path).open("rb") as handle:
        for start in range(0, len(flat), 1_048_576):
            count = min(1_048_576, len(flat) - start)
            values = np.fromfile(handle, dtype=dtype, count=count)
            if len(values) != count:
                raise ValueError("Incomplete temporary geometry stream")
            flat[start:start + count] = values
        if handle.read(1):
            raise ValueError("Unexpected trailing geometry bytes")
    target.flush()
    del flat, target
    Path(raw_path).unlink()


def prepare_forward_spectra_memory(source_root, output):
    """New immutable, source-bound C-only compact raw cache; no model is built."""
    from rdkit import Chem
    from tqdm import tqdm

    source_root, root = Path(source_root).resolve(), Path(output).resolve()
    provenance, references = _authenticate_source(source_root)
    root.mkdir(parents=True, exist_ok=False)
    datasets = {split: ForwardSpectrumDataset(source_root, split, "c_nmr") for split in SPLITS}
    locations, bounds, counts = {}, {}, {}
    for split, dataset in datasets.items():
        frame = dataset.frame
        counts[split] = len(dataset)
        frame.to_parquet(root / (split + "_metadata.parquet"), index=False)
        np.save(root / (split + "_source_positions.npy"), dataset.positions.astype(np.int64))
        bounds[split] = np.full((len(dataset), 2), -1, np.int64)
        for index, smiles in enumerate(frame.smiles):
            locations.setdefault(str(smiles), []).append((split, index))
        source = np.load(references["secs/" + split + "_c_nmr_binary.npy"]["path"],
                         mmap_mode="r", allow_pickle=False)
        target = np.lib.format.open_memmap(root / (split + "_targets.npy"), mode="w+",
                                          dtype=np.uint8, shape=(len(dataset), 512))
        for start in tqdm(range(0, len(dataset), 4096), desc="Pack " + split + " C-NMR targets"):
            values = np.asarray(source[dataset.positions[start:start + 4096]])
            if values.shape[1:] != (512,) or not np.logical_or(values == 0, values == 1).all():
                raise ValueError("C target changed from certified binary512")
            target[start:start + len(values)] = values.astype(np.uint8)
        target.flush()
        del target, source
    z_raw, xyz_raw = root / "atomic_numbers.bin.partial", root / "positions.bin.partial"
    periodic, atoms, matched, maximum = Chem.GetPeriodicTable(), 0, 0, 0
    with z_raw.open("xb", buffering=1024 * 1024) as z_handle, xyz_raw.open("xb", buffering=1024 * 1024) as xyz_handle:
        with sqlite3.connect(Path(references["conformers"]["path"]).as_uri() + "?mode=ro", uri=True) as db:
            total = db.execute("SELECT COUNT(*) FROM conformers").fetchone()[0]
            for smiles, payload in tqdm(db.execute("SELECT smiles,payload FROM conformers"),
                                       total=total, desc="Pack existing raw geometries"):
                rows = locations.pop(str(smiles), None)
                if rows is None:
                    continue
                raw = json.loads(payload)
                z = np.asarray([periodic.GetAtomicNumber(symbol) for symbol in raw["symbols"]], np.int64)
                xyz = np.asarray(raw["positions"], np.float32)
                if (not 0 < len(z) <= 256 or xyz.shape != (len(z), 3)
                        or (z <= 1).any() or not np.isfinite(xyz).all()):
                    raise ValueError("Invalid certified source heavy geometry")
                z_handle.write(z.tobytes(order="C")); xyz_handle.write(xyz.tobytes(order="C"))
                for split, index in rows:
                    bounds[split][index] = (atoms, atoms + len(z))
                atoms += len(z); matched += len(rows); maximum = max(maximum, len(z))
        for handle in (z_handle, xyz_handle):
            handle.flush(); os.fsync(handle.fileno())
    if locations or matched != sum(counts.values()) or any((array < 0).any() for array in bounds.values()):
        raise ValueError("Selected C-NMR identities lack exact source geometry coverage")
    _raw_to_npy(z_raw, root / "atomic_numbers.npy", np.int64, (atoms,))
    _raw_to_npy(xyz_raw, root / "positions.npy", np.float32, (atoms, 3))
    for split, array in bounds.items():
        np.save(root / (split + "_geometry_bounds.npy"), array)
    _verify_references(references)
    artifacts = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                 for path in sorted(root.iterdir()) if path.is_file()}
    cache = {"format": FORMAT, "status": "certified", "source_root": str(source_root),
             "source_provenance_sha256": references["source_provenance"]["sha256"],
             "source_references": references, "bounded": bool(provenance.get("bounded")),
             "counts": counts, "target_dtype": "uint8", "returned_target_dtype": "float32",
             "atomic_numbers_dtype": "int64", "positions_dtype": "float32", "atoms": atoms,
             "maximum_atoms": maximum, "matched_records": matched, "artifacts": artifacts,
             "geometry_conversion": "original_json_symbols_RDKit_atomic_number_and_np_float32_positions_exact",
             "sample_order": "original_forward_positions_and_filtered_metadata_order",
             "no_model_or_representation_cache": True, "sources_modified": False}
    _write(root / "provenance.json", cache)
    _write(root / "COMPLETE.json", {"format": FORMAT, "complete": True,
                                    "provenance_sha256": sha256(root / "provenance.json")})
    return cache


def _load_all(source_root, cache_root):
    source_root, root = Path(source_root).resolve(), Path(cache_root).resolve()
    key = (str(source_root), str(root))
    if key in _LOADED:
        return _LOADED[key]
    if mp.current_process().name != "MainProcess":
        raise RuntimeError("Full memory cache must be loaded once in the parent before workers start")
    mode = mp.get_start_method(allow_none=True)
    if mode not in (None, "fork"):
        raise RuntimeError("C-NMR shared readonly memory requires fork, not " + str(mode))
    started = time.monotonic()
    marker = json.loads((root / "COMPLETE.json").read_text())
    digest = sha256(root / "provenance.json")
    cache = json.loads((root / "provenance.json").read_text())
    if (marker.get("format") != FORMAT or marker.get("complete") is not True
            or marker.get("provenance_sha256") != digest or cache.get("status") != "certified"
            or cache.get("format") != FORMAT or Path(cache["source_root"]) != source_root):
        raise ValueError("C memory cache is incomplete or has a different source index")
    _verify_references(cache["source_references"])
    if sha256(source_root / "provenance.json") != cache["source_provenance_sha256"]:
        raise ValueError("Original forward scientific provenance changed")
    arrays, frames = {}, {}
    for name, artifact in cache["artifacts"].items():
        path = root / name
        if path.parent != root or sha256(path) != artifact["sha256"] or path.stat().st_size != artifact["bytes"]:
            raise ValueError("C memory artifact SHA mismatch: " + name)
        if name.endswith(".npy"):
            array = np.load(path, allow_pickle=False)  # Deliberately NOT memory mapped.
            if isinstance(array, np.memmap) or not array.flags.owndata:
                raise ValueError("Expected parent-owned eager arrays")
            array.setflags(write=False)
            arrays[name] = array
        elif name.endswith("_metadata.parquet"):
            frames[name.split("_", 1)[0]] = pd.read_parquet(path)
    if arrays["atomic_numbers.npy"].dtype != np.int64 or arrays["positions.npy"].dtype != np.float32:
        raise ValueError("Packed source geometry dtype differs")
    if arrays["positions.npy"].shape != (cache["atoms"], 3) or arrays["atomic_numbers.npy"].shape != (cache["atoms"],):
        raise ValueError("Packed geometry shape differs")
    identities = {}
    for split in SPLITS:
        n = cache["counts"][split]
        targets = arrays[split + "_targets.npy"]
        bounds = arrays[split + "_geometry_bounds.npy"]
        original = arrays[split + "_source_positions.npy"]
        frame = frames[split]
        if (len(frame) != n or targets.shape != (n, 512) or targets.dtype != np.uint8
                or bounds.shape != (n, 2) or bounds.dtype != np.int64
                or original.shape != (n,) or original.dtype != np.int64
                or (bounds[:, 0] < 0).any() or (bounds[:, 1] > cache["atoms"]).any()
                or (bounds[:, 1] <= bounds[:, 0]).any()):
            raise ValueError("C cache row identities/array shapes differ")
        identities[split] = {name: tuple(frame[name].astype(str))
                             for name in ("record_id", "smiles", "inchikey14")}
    stable = {"format": FORMAT, "cache_root": str(root), "cache_provenance_sha256": digest,
              "source_provenance_sha256": cache["source_provenance_sha256"], "mode": MODE,
              "cache_artifact_sha256": {name: value["sha256"] for name, value in cache["artifacts"].items()}}
    loaded = {"arrays": arrays, "frames": frames, "identities": identities, "cache": cache,
              "memory_provenance": stable, "runtime": {"owner_pid": os.getpid(), "mode": MODE,
                  "loaded_all_splits_once": True, "numpy_bytes": sum(a.nbytes for a in arrays.values()),
                  "load_and_authentication_seconds": time.monotonic() - started,
                  "getitem_sql_json_rdkit_file_reads": 0, "workers_share_parent_fork_readonly_arrays": True},
              "source_provenance": json.loads((source_root / "provenance.json").read_text())}
    _LOADED[key] = loaded
    return loaded


class MemoryForwardSpectrumDataset:
    """C-only drop-in dataset with parent-loaded read-only, fork-shared arrays."""
    def __init__(self, root, split, modality, group="jepa", limit=0, *, cache_root):
        if (modality != "c_nmr" or split not in SPLITS or limit < 0
                or group not in {"jepa"}):
            raise ValueError("Memory loader supports certified C-NMR only")
        loaded = _load_all(root, cache_root)
        self.root, self.task, self.split, self.group = Path(root).resolve(), modality, split, group
        self.provenance = loaded["source_provenance"]
        self.task_specs = self.provenance["task_specs"]
        self.target_shape = tuple(self.task_specs[modality]["target_shape"])
        self.memory_provenance, self.memory_runtime_report = loaded["memory_provenance"], loaded["runtime"]
        self.arrays, self._identities = loaded["arrays"], loaded["identities"][split]
        self._length = min(limit, loaded["cache"]["counts"][split]) if limit else loaded["cache"]["counts"][split]
        self.frame = loaded["frames"][split].iloc[:self._length]
        self.metadata = self.frame
        self.positions = self.arrays[split + "_source_positions.npy"][:self._length]

    def __len__(self):
        return self._length

    def __getstate__(self):
        raise RuntimeError("C-NMR RAM dataset cannot be pickled; workers must use fork-COW sharing")

    def __getitem__(self, index):
        if not 0 <= index < self._length:
            raise IndexError(index)
        if mp.current_process().name != "MainProcess" and mp.get_start_method() != "fork":
            raise RuntimeError("C-NMR RAM workers must use fork")
        start, stop = self.arrays[self.split + "_geometry_bounds.npy"][index]
        z = self.arrays["atomic_numbers.npy"][start:stop]
        xyz = self.arrays["positions.npy"][start:stop]
        geometries = {name: {"atomic_numbers": z.copy(), "positions": xyz.copy()}
                      for name in ("geometry", "heavy_geometry")}
        identities = self._identities
        target = self.arrays[self.split + "_targets.npy"][index].astype(np.float32).reshape(self.target_shape)
        return {"id": identities["record_id"][index], "molecule_id": identities["inchikey14"][index],
                "smiles": identities["smiles"][index], "inchikey14": identities["inchikey14"][index],
                "target": target, **geometries}


def make_memory_dataset_class(cache_root, report_path=None):
    """Bind an opt-in cache while preserving the original trainer constructor."""
    def dataset(root, split, modality, group="jepa", limit=0):
        result = MemoryForwardSpectrumDataset(root, split, modality, group, limit, cache_root=cache_root)
        if report_path is not None:
            path = Path(report_path)
            if not path.exists():
                _write(path, {"memory_provenance": result.memory_provenance,
                              "runtime": result.memory_runtime_report})
        return result
    return dataset
