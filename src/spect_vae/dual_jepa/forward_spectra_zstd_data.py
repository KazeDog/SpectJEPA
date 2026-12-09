"""Opt-in lossless H-NMR frames resident in parent RAM, fork-shared read-only.

No quantization, target normalization, molecule generation or latent cache is
performed during packing. Each row preserves the original float32 byte string.
Training applies the original maximum normalization exactly once after decoding.
"""
from __future__ import annotations

import hashlib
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
from .zstd_codec import ZstdCodec

FORMAT = "forward_spectra_hnmr_raw_zstd_v1"
MODE = "parent_eager_zstd_frames_readonly_fork_copy_on_write"
_LOADED = {}
_WORKER_CODECS = {}
_GIB = 1024 ** 3


def _authenticate_source(root, progress=None):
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
                     (".parquet", "_availability_common.npy", "_h_nmr.npy"))
    for name in names:
        if progress is not None:
            progress("authenticate_source_before", reference=name)
        reference = dict(provenance["references"][name])
        if sha256(reference["path"]) != reference["sha256"]:
            raise ValueError("Selected H-NMR source SHA mismatch: " + name)
        references[name] = {"path": str(Path(reference["path"]).resolve()), "sha256": reference["sha256"]}
    return provenance, references


def _verify_references(references, progress=None):
    for name, reference in references.items():
        if progress is not None:
            progress("authenticate_source_after", reference=name)
        if sha256(reference["path"]) != reference["sha256"]:
            raise ValueError("H-NMR source changed: " + name)


def _raw_to_npy(raw_path, output, dtype, shape):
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


def prepare_forward_hnmr_zstd(source_root, output, *, level=3, progress_seconds=5.,
                             yield_every=10000, yield_seconds=.02):
    """Prepare a new certified cache, checking every decoded row before marking COMPLETE.

    Output must not exist. A failed/interrupted directory remains incomplete and
    must not be reused as training input. Existing source files are never written.
    """
    from rdkit import Chem
    from tqdm import tqdm

    if progress_seconds <= 0 or yield_every < 1 or yield_seconds < 0:
        raise ValueError("Invalid progress/yield parameters")
    source_root, root = Path(source_root).resolve(), Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started, last_progress = time.monotonic(), [0.]
    def progress(stage, force=True, **values):
        now = time.monotonic()
        if force or now - last_progress[0] >= progress_seconds:
            _write(root / "progress.json", {"format": FORMAT, "status": "preparing", "stage": stage,
                                            "pid": os.getpid(), "elapsed_seconds": now - started, **values})
            last_progress[0] = now
    progress("authenticate_source_before")
    provenance, references = _authenticate_source(source_root, progress)
    codec = ZstdCodec(level)
    codec_info = codec.provenance
    datasets = {split: ForwardSpectrumDataset(source_root, split, "h_nmr") for split in SPLITS}
    locations, bounds, counts = {}, {}, {}
    raw_digests, compressed_bytes, raw_bytes, row_counts = {}, {}, {}, {}
    for split, dataset in datasets.items():
        frame = dataset.frame
        counts[split] = len(dataset)
        if not len(dataset):
            raise ValueError("H-NMR partition must contain selected rows")
        frame.to_parquet(root / (split + "_metadata.parquet"), index=False)
        np.save(root / (split + "_source_positions.npy"), dataset.positions.astype(np.int64))
        bounds[split] = np.full((len(dataset), 2), -1, np.int64)
        for index, smiles in enumerate(frame.smiles):
            locations.setdefault(str(smiles), []).append((split, index))
        source = np.load(references["secs/" + split + "_h_nmr.npy"]["path"],
                         mmap_mode="r", allow_pickle=False)
        if source.dtype != np.dtype(np.float32) or source.ndim != 2 or source.shape[1] != 10000:
            raise ValueError("Certified H target is no longer a float32[rows,10000] array")
        offsets = np.empty(len(dataset) + 1, np.uint64)
        offsets[0], digest, count, written = 0, hashlib.sha256(), 0, 0
        progress("compress_and_roundtrip", split=split, rows=0, total_rows=len(dataset))
        with (root / (split + "_frames.zst")).open("xb", buffering=4 * 1024 * 1024) as handle:
            for index, position in enumerate(tqdm(dataset.positions, desc="Lossless H " + split)):
                values = np.asarray(source[int(position)])
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite original raw H row")
                raw = values.tobytes(order="C")
                encoded = codec.compress(raw)
                if codec.decompress(encoded, len(raw)) != raw:
                    raise ValueError("Zstandard raw byte roundtrip failed")
                handle.write(encoded)
                digest.update(raw)
                written += len(encoded)
                offsets[index + 1] = written
                count += 1
                progress("compress_and_roundtrip", force=False, split=split, rows=count,
                         total_rows=len(dataset), compressed_bytes=written,
                         raw_selected_bytes=count * 40000, all_processed_rows_byte_identical=True)
                if count % yield_every == 0 and yield_seconds:
                    time.sleep(yield_seconds)
            handle.flush(); os.fsync(handle.fileno())
        np.save(root / (split + "_frame_offsets.npy"), offsets)
        raw_digests[split], compressed_bytes[split] = digest.hexdigest(), written
        raw_bytes[split], row_counts[split] = count * 40000, count
        del source, offsets
    progress("pack_existing_geometry")
    z_raw, xyz_raw = root / "atomic_numbers.bin.partial", root / "positions.bin.partial"
    periodic, atoms, matched, maximum = Chem.GetPeriodicTable(), 0, 0, 0
    with z_raw.open("xb", buffering=1024 * 1024) as z_handle, xyz_raw.open("xb", buffering=1024 * 1024) as xyz_handle:
        with sqlite3.connect(Path(references["conformers"]["path"]).as_uri() + "?mode=ro", uri=True) as db:
            total = db.execute("SELECT COUNT(*) FROM conformers").fetchone()[0]
            for seen, (smiles, payload) in enumerate(tqdm(db.execute("SELECT smiles,payload FROM conformers"),
                                                        total=total, desc="Pack original H geometries")):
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
                progress("pack_existing_geometry", force=False, scanned=seen + 1, total=total,
                         matched_records=matched, atoms=atoms)
        for handle in (z_handle, xyz_handle):
            handle.flush(); os.fsync(handle.fileno())
    if locations or matched != sum(counts.values()) or any((array < 0).any() for array in bounds.values()):
        raise ValueError("Selected H-NMR rows lack exact source geometry coverage")
    _raw_to_npy(z_raw, root / "atomic_numbers.npy", np.int64, (atoms,))
    _raw_to_npy(xyz_raw, root / "positions.npy", np.float32, (atoms, 3))
    for split, array in bounds.items():
        np.save(root / (split + "_geometry_bounds.npy"), array)
    _verify_references(references, progress)
    if codec.provenance != codec_info:
        raise ValueError("Compression library changed during preparation")
    progress("authenticate_compressed_artifacts")
    artifacts = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                 for path in sorted(root.iterdir()) if path.is_file() and path.name != "progress.json"}
    cache = {"format": FORMAT, "status": "certified", "source_root": str(source_root),
             "source_provenance_sha256": references["source_provenance"]["sha256"],
             "source_references": references, "bounded": bool(provenance.get("bounded")),
             "counts": counts, "target_dtype": np.dtype(np.float32).str, "target_shape": [10000],
             "target_order": "C", "frame_layout": "one_independent_zstandard_frame_per_selected_raw_row",
             "normalization_during_compression": "none", "normalization_on_getitem": "original_max_abs_once",
             "codec": codec_info, "compression_level": level, "compressed_bytes": compressed_bytes,
             "raw_selected_bytes": raw_bytes, "raw_selected_sha256": raw_digests,
             "rows_roundtrip_verified": row_counts, "every_row_raw_bytes_equal": True,
             "source_sha_before_after_equal": True, "atoms": atoms, "maximum_atoms": maximum,
             "matched_records": matched, "atomic_numbers_dtype": "int64", "positions_dtype": "float32",
             "geometry_conversion": "original_json_symbols_RDKit_atomic_number_and_np_float32_positions_exact",
             "sample_order": "original_forward_positions_and_filtered_metadata_order",
             "no_model_or_representation_cache": True, "sources_modified": False, "artifacts": artifacts,
             "preparation_seconds": time.monotonic() - started}
    _write(root / "provenance.json", cache)
    _write(root / "COMPLETE.json", {"format": FORMAT, "complete": True,
                                    "provenance_sha256": sha256(root / "provenance.json")})
    progress("complete", complete=True, compressed_bytes=compressed_bytes, rows_roundtrip_verified=row_counts)
    return cache


def _memory_available():
    with Path("/proc/meminfo").open() as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable cannot be checked")


def _load_all(source_root, cache_root):
    source_root, root = Path(source_root).resolve(), Path(cache_root).resolve()
    key = (str(source_root), str(root))
    if key in _LOADED:
        return _LOADED[key]
    if mp.current_process().name != "MainProcess":
        raise RuntimeError("H compressed cache must be preloaded once in the parent")
    mode = mp.get_start_method(allow_none=True)
    if mode not in (None, "fork"):
        raise RuntimeError("H compressed RAM sharing requires fork, not " + str(mode))
    started = time.monotonic()
    marker = json.loads((root / "COMPLETE.json").read_text())
    digest = sha256(root / "provenance.json")
    cache = json.loads((root / "provenance.json").read_text())
    if (marker.get("format") != FORMAT or marker.get("complete") is not True
            or marker.get("provenance_sha256") != digest or cache.get("status") != "certified"
            or cache.get("format") != FORMAT or Path(cache["source_root"]) != source_root
            or cache.get("every_row_raw_bytes_equal") is not True
            or cache.get("source_sha_before_after_equal") is not True):
        raise ValueError("H compressed cache is incomplete or bound to a different source")
    codec = ZstdCodec(cache["compression_level"])
    if codec.provenance != cache["codec"]:
        raise ValueError("Authenticated system libzstd differs from cache preparation")
    source = json.loads((source_root / "provenance.json").read_text())
    if sha256(source_root / "provenance.json") != cache["source_provenance_sha256"]:
        raise ValueError("Original forward scientific provenance changed")
    # Upper-bound persistent frames/arrays plus pandas/identity allocator overhead.
    artifact_bytes = sum(int(value["bytes"]) for value in cache["artifacts"].values())
    estimated = int(artifact_bytes * 1.25) + 512 * 1024 ** 2
    available = _memory_available()
    budget = min(40 * _GIB, max(0, available - 16 * _GIB))
    if estimated > budget:
        raise MemoryError(f"H resident cache estimate {estimated} exceeds safe budget {budget}")
    _verify_references(cache["source_references"])
    arrays, frames, blobs = {}, {}, {}
    for name, artifact in cache["artifacts"].items():
        path = root / name
        if (Path(name).name != name or path.parent != root or sha256(path) != artifact["sha256"]
                or path.stat().st_size != artifact["bytes"]):
            raise ValueError("H compressed artifact SHA mismatch: " + name)
        if name.endswith(".npy"):
            array = np.load(path, allow_pickle=False)
            if isinstance(array, np.memmap) or not array.flags.owndata:
                raise ValueError("Expected eagerly owned raw geometry/index arrays")
            array.setflags(write=False)
            arrays[name] = array
        elif name.endswith("_metadata.parquet"):
            frames[name.split("_", 1)[0]] = pd.read_parquet(path)
        elif name.endswith("_frames.zst"):
            blobs[name.split("_", 1)[0]] = path.read_bytes()
    if (arrays["atomic_numbers.npy"].dtype != np.int64 or arrays["positions.npy"].dtype != np.float32
            or arrays["positions.npy"].shape != (cache["atoms"], 3)
            or arrays["atomic_numbers.npy"].shape != (cache["atoms"],)):
        raise ValueError("Packed H geometry dtype/shape differs")
    identities = {}
    for split in SPLITS:
        n, frame = cache["counts"][split], frames[split]
        offsets, bounds = arrays[split + "_frame_offsets.npy"], arrays[split + "_geometry_bounds.npy"]
        original = arrays[split + "_source_positions.npy"]
        if (len(frame) != n or offsets.shape != (n + 1,) or offsets.dtype != np.uint64
                or offsets[0] != 0 or offsets[-1] != len(blobs[split])
                or (offsets[1:] <= offsets[:-1]).any()
                or bounds.shape != (n, 2) or bounds.dtype != np.int64
                or original.shape != (n,) or original.dtype != np.int64
                or (bounds[:, 0] < 0).any() or (bounds[:, 1] > cache["atoms"]).any()
                or (bounds[:, 1] <= bounds[:, 0]).any()
                or cache["rows_roundtrip_verified"][split] != n):
            raise ValueError("H compressed rows/identity/geometry offsets differ")
        identities[split] = {name: tuple(frame[name].astype(str))
                             for name in ("record_id", "smiles", "inchikey14")}
    if (cache["target_dtype"] != np.dtype(np.float32).str or cache["target_shape"] != [10000]
            or cache["target_order"] != "C" or cache["normalization_during_compression"] != "none"):
        raise ValueError("H target raw dtype/shape/order/normalization differs")
    stable = {"format": FORMAT, "cache_root": str(root), "cache_provenance_sha256": digest,
              "source_provenance_sha256": cache["source_provenance_sha256"], "mode": MODE,
              "codec": cache["codec"],
              "cache_artifact_sha256": {name: value["sha256"] for name, value in cache["artifacts"].items()}}
    loaded = {"arrays": arrays, "frames": frames, "blobs": blobs, "identities": identities, "cache": cache,
              "memory_provenance": stable, "source_provenance": source,
              "runtime": {"format": FORMAT, "owner_pid": os.getpid(), "mode": MODE, "loaded_all_splits_once": True,
                          "compressed_bytes": sum(len(blob) for blob in blobs.values()),
                          "numpy_bytes": sum(a.nbytes for a in arrays.values()),
                          "load_and_authentication_seconds": time.monotonic() - started,
                          "estimated_resident_bytes": estimated, "memory_budget_bytes": budget,
                          "mem_available_before_bytes": available,
                          "getitem_sql_json_rdkit_file_reads": 0,
                          "workers_share_parent_fork_readonly_arrays": True}}
    _LOADED[key] = loaded
    return loaded


class ZstdForwardSpectrumDataset:
    """H-only drop-in dataset: parent-resident compressed frames plus raw geometries."""
    def __init__(self, root, split, modality, group="jepa", limit=0, *, cache_root):
        if (modality != "h_nmr" or split not in SPLITS or limit < 0
                or group not in {"jepa"}):
            raise ValueError("Zstandard loader supports certified H-NMR only")
        loaded = _load_all(root, cache_root)
        self.root, self.task, self.split, self.group = Path(root).resolve(), modality, split, group
        self.provenance, self.task_specs = loaded["source_provenance"], loaded["source_provenance"]["task_specs"]
        self.target_shape = tuple(self.task_specs[modality]["target_shape"])
        self.memory_provenance = self.zstd_provenance = loaded["memory_provenance"]
        self.memory_runtime_report = self.zstd_runtime_report = loaded["runtime"]
        self.arrays, self.blobs, self._identities = loaded["arrays"], loaded["blobs"], loaded["identities"][split]
        self.level = loaded["cache"]["compression_level"]
        self._length = min(limit, loaded["cache"]["counts"][split]) if limit else loaded["cache"]["counts"][split]
        self.frame = loaded["frames"][split].iloc[:self._length]
        self.metadata = self.frame
        self.positions = self.arrays[split + "_source_positions.npy"][:self._length]

    def __len__(self):
        return self._length

    def __getstate__(self):
        raise RuntimeError("H compressed RAM dataset cannot be pickled; use fork-COW workers")

    def __getitem__(self, index):
        if not 0 <= index < self._length:
            raise IndexError(index)
        if mp.current_process().name != "MainProcess" and mp.get_start_method() != "fork":
            raise RuntimeError("H compressed RAM workers must use fork")
        pid = os.getpid()
        key = (pid, self.level)
        if key not in _WORKER_CODECS:
            _WORKER_CODECS[key] = ZstdCodec(self.level)
        start, stop = self.arrays[self.split + "_frame_offsets.npy"][index:index + 2]
        raw = _WORKER_CODECS[key].decompress(self.blobs[self.split][int(start):int(stop)], 40000)
        target = np.frombuffer(raw, dtype=np.float32).copy()
        maximum = float(np.max(np.abs(target)))
        if maximum > 0:
            target /= maximum
        target = target.reshape(self.target_shape).astype(np.float32, copy=False)
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite decoded original H target")
        start, stop = self.arrays[self.split + "_geometry_bounds.npy"][index]
        z, xyz = self.arrays["atomic_numbers.npy"][start:stop], self.arrays["positions.npy"][start:stop]
        geometries = {name: {"atomic_numbers": z.copy(), "positions": xyz.copy()}
                      for name in ("geometry", "heavy_geometry")}
        identities = self._identities
        return {"id": identities["record_id"][index], "molecule_id": identities["inchikey14"][index],
                "smiles": identities["smiles"][index], "inchikey14": identities["inchikey14"][index],
                "target": target, **geometries}


def make_zstd_dataset_class(cache_root, report_path=None):
    """Bind an explicit compressed input revision to the unchanged trainer API."""
    def dataset(root, split, modality, group="jepa", limit=0):
        result = ZstdForwardSpectrumDataset(root, split, modality, group, limit, cache_root=cache_root)
        if report_path is not None:
            path = Path(report_path)
            if not path.exists():
                _write(path, {"memory_provenance": result.memory_provenance,
                              "runtime": result.memory_runtime_report})
        return result
    return dataset
