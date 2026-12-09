"""Original DetaNet QM9S physical labels on the existing protected IR split.

Only original PyG data and the existing benchmark identities are joined. No
model, new geometry, neighbor order, derivative transformation or split is made.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

from .data import sha256
from .forward_spectra_data import _write

FORMAT = "detanet_paper_ir_inputs_v1"
OFFICIAL_MD5 = "4713e5300aa4af17d147b5c5e4671048"
OFFICIAL_SHA256 = "af3af09411ff91131cc2ccd39b50ccf3b964d784b960c0ff445bbce7b5ccfe08"
SPLITS = ("train", "val", "test")
FULL_COUNTS = {"train": 115477, "val": 6336, "test": 6502}
_OFFICIAL, _PREPARED = {}, {}


def load_official_qm9s(path, expected_sha256=OFFICIAL_SHA256):
    """CPU data-only restricted deserialization; never load an author model.

    Only the two actual non-tensor globals in the official dataset are allowed.
    Tensor storages are read-only-file-mapped until selected items are cloned.
    """
    import torch
    from torch_geometric.data import Data
    from torch_geometric.data.storage import GlobalStorage
    path = Path(path).resolve()
    key = (str(path), expected_sha256)
    if key in _OFFICIAL:
        return _OFFICIAL[key]
    if mp.current_process().name != "MainProcess":
        raise RuntimeError("Load original QM9S once before forking data workers")
    if sha256(path) != expected_sha256 or expected_sha256 != OFFICIAL_SHA256:
        raise ValueError("Original official QM9S dataset SHA differs")
    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    allowed = {"torch_geometric.data.data.Data", "torch_geometric.data.storage.GlobalStorage"}
    # Recent PyG imports may already allowlist its own data containers. The
    # inspector reports only globals that are not yet trusted, so an empty or
    # partial set is expected after that import; any other global is rejected.
    if not unsafe.issubset(allowed):
        raise ValueError("Official dataset pickle globals differ from the pinned two data types")
    started = time.monotonic()
    with torch.serialization.safe_globals([Data, GlobalStorage]):
        records = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(records, list) or len(records) != 129817 or any(not isinstance(row, Data) for row in records):
        raise ValueError("Official QM9S list/count/type differs")
    loaded = {"records": records, "path": str(path), "sha256": expected_sha256,
              "load_seconds": time.monotonic() - started, "owner_pid": os.getpid(),
              "safe_globals": sorted(allowed), "unsafe_globals_before_explicit_context": sorted(unsafe),
              "weights_only": True, "map_location": "cpu", "mmap": True}
    _OFFICIAL[key] = loaded
    return loaded


def _add_reference(refs, name, path, expected=None):
    path = Path(path).resolve()
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError("Source SHA mismatch: " + name)
    refs[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def _validate_row(row):
    import torch
    n = len(row.z)
    e = row.edge_index.shape[1]
    if (row.z.dtype != torch.int64 or row.pos.dtype != torch.float32
            or row.z.shape != (n,) or row.pos.shape != (n, 3)
            or row.edge_index.dtype != torch.int64 or row.edge_index.shape != (2, e)
            or row.Hi.dtype != torch.float32 or row.Hi.shape != (n, 3, 3)
            or row.Hij.dtype != torch.float32 or row.Hij.shape != (e, 3, 3)
            or row.dedipole.dtype != torch.float32 or row.dedipole.shape != (n, 3, 3)
            or row.edge_index.device.type != "cpu" or row.pos.device.type != "cpu"
            or (row.edge_index < 0).any() or (row.edge_index >= n).any()
            or not all(torch.isfinite(value).all() for value in (row.pos, row.Hi, row.Hij, row.dedipole))):
        raise ValueError("Original physical target/edge/geometry schema is invalid")
    return n, e


def prepare_detanet_paper_data(source_root, forward_root, output, *, sample_csv_records=8):
    """New metadata-only index; original fields and prior protected splits stay intact."""
    from tqdm import tqdm
    from .optical_data import parse_source_csv
    source_root, forward_root, root = Path(source_root).resolve(), Path(forward_root).resolve(), Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started, refs = time.monotonic(), {}
    _write(root / "progress.json", {"stage": "authenticate_sources", "complete": False})
    acquisition = json.loads((source_root / "download_manifest.json").read_text())
    if (acquisition.get("status") != "verified" or acquisition.get("md5") != OFFICIAL_MD5
            or acquisition.get("sha256") != OFFICIAL_SHA256):
        raise ValueError("Official dataset acquisition is not authenticated")
    _add_reference(refs, "official_acquisition", source_root / "download_manifest.json")
    official_path = source_root / "qm9s.pt"
    _add_reference(refs, "official_qm9s", official_path, OFFICIAL_SHA256)
    marker = json.loads((forward_root / "COMPLETE.json").read_text())
    forward = json.loads((forward_root / "provenance.json").read_text())
    if (marker.get("complete") is not True or marker.get("format") != "forward_spectra_common_v1"
            or marker.get("provenance_sha256") != sha256(forward_root / "provenance.json")
            or forward.get("status") != "certified" or forward.get("bounded")
            or forward.get("pretraining_overlap", {}).get("qm9s", {}).get("eval_overlap_count") != 0):
        raise ValueError("Original protected full IR split is incomplete or changed")
    _add_reference(refs, "forward_provenance", forward_root / "provenance.json")
    _add_reference(refs, "forward_complete", forward_root / "COMPLETE.json")
    for name in ("ir_metadata.parquet", "ir_availability.npy", "ir_targets.npy"):
        _add_reference(refs, name, forward_root / name, forward["artifacts"][name]["sha256"])
    optical = Path(forward["optical_index"])
    optical_meta = json.loads((optical / "provenance.json").read_text())
    _add_reference(refs, "optical_provenance", optical / "provenance.json")
    for name in ("atomic_numbers.npy", "positions.npy"):
        _add_reference(refs, "optical/" + name, optical / name, optical_meta["artifacts"][name]["sha256"])
    frame = pd.read_parquet(forward_root / "ir_metadata.parquet")
    valid = np.load(forward_root / "ir_availability.npy", allow_pickle=False)
    if valid.dtype != np.bool_ or valid.shape != (len(frame),):
        raise ValueError("Existing IR availability changed")
    frame["original_forward_position"] = np.arange(len(frame), dtype=np.int64)
    selected = frame.loc[valid].copy().reset_index(drop=True)
    counts = {split: int((selected.split == split).sum()) for split in SPLITS}
    if counts != FULL_COUNTS or counts != {split: forward["counts"][split]["ir"] for split in SPLITS}:
        raise ValueError("Existing IR task denominators changed")
    _write(root / "progress.json", {"stage": "load_restricted_original_dataset", "complete": False})
    loaded = load_official_qm9s(official_path)
    records = loaded["records"]
    by_number = {}
    for index, row in enumerate(records):
        number = int(row.number)
        if number in by_number:
            raise ValueError("Official number field is not unique")
        by_number[number] = index
    z_array = np.load(optical / "atomic_numbers.npy", mmap_mode="r", allow_pickle=False)
    xyz_array = np.load(optical / "positions.npy", mmap_mode="r", allow_pickle=False)
    def geometry_equal(item, record):
        a, b = int(item.atom_start), int(item.atom_stop)
        return (np.array_equal(record.z.numpy(), z_array[a:b])
                and record.pos.numpy().astype(np.float32, copy=False).tobytes() == np.asarray(xyz_array[a:b], np.float32).tobytes())
    anchors = selected.loc[selected.qm9_id != selected.qm9s_id].iloc[:16]
    if anchors.empty:
        raise ValueError("No source IDs distinguish QM9 ID from QM9S ID")
    schemes = {
        "number_is_qm9_id": lambda r: by_number.get(int(r.qm9_id)),
        "number_is_qm9s_id": lambda r: by_number.get(int(r.qm9s_id)),
        "dataset_index_is_qm9s_id_minus_1": lambda r: int(r.qm9s_id) - 1}
    matching = [name for name, resolve in schemes.items()
                if all(resolve(r) is not None and 0 <= resolve(r) < len(records)
                       and geometry_equal(r, records[resolve(r)]) for r in anchors.itertuples(index=False))]
    if not matching:
        raise ValueError("Original dataset IDs cannot be joined to existing geometries")
    indices = {name: np.asarray([schemes[name](r) for r in selected.itertuples(index=False)], np.int64)
               for name in matching}
    if any(not np.array_equal(value, next(iter(indices.values()))) for value in indices.values()):
        raise ValueError("Multiple source ID interpretations give different record assignments")
    chosen = next(iter(indices.values()))
    if len(np.unique(chosen)) != len(selected):
        raise ValueError("Multiple original IR records map to one author record")
    selected["official_dataset_index"] = chosen
    atoms, edges, self_edges, max_distance, distance_over5, first_schema = 0, 0, 0, 0., 0, None
    complete_pair_rows, maximum_atomic_number = 0, 0
    for count, item in enumerate(tqdm(selected.itertuples(index=False), total=len(selected), desc="Certify original all-H IR identities")):
        row = records[int(item.official_dataset_index)]
        n, e = _validate_row(row)
        if not geometry_equal(item, row):
            raise ValueError("Original atom identity/order/float32 coordinates differ from protected IR record")
        if str(row.smile) != str(item.source_smiles):
            raise ValueError("Official raw SMILES differs from original CSV source metadata")
        index = row.edge_index.numpy()
        distances = np.linalg.norm(row.pos.numpy()[index[0]] - row.pos.numpy()[index[1]], axis=1)
        atoms += n; edges += e; self_edges += int((index[0] == index[1]).sum())
        if e == n * (n - 1) and not (index[0] == index[1]).any() and len(np.unique(index[0] * n + index[1])) == e:
            complete_pair_rows += 1
        maximum_atomic_number = max(maximum_atomic_number, int(row.z.max()))
        distance_over5 += int((distances >= 5.).sum())
        max_distance = max(max_distance, float(distances.max(initial=0.)))
        if first_schema is None:
            first_schema = {name: {"shape": list(getattr(row, name).shape), "dtype": str(getattr(row, name).dtype)}
                            for name in ("z", "pos", "edge_index", "Hi", "Hij", "dedipole")}
        if count % 10000 == 0:
            _write(root / "progress.json", {"stage": "full_geometry_and_physical_schema", "records": count + 1,
                                             "total": len(selected), "complete": False})
    archive_paths = [p for p in optical_meta["source_hashes"] if p.endswith("qm9s_csv.zip")]
    if len(archive_paths) != 1:
        raise ValueError("Exactly one source CSV archive is required for original-label parity")
    archive_path = Path(archive_paths[0])
    _add_reference(refs, "source_csv_archive", archive_path, optical_meta["source_hashes"][str(archive_path)])
    samples = selected.iloc[np.unique(np.linspace(0, len(selected) - 1, min(sample_csv_records, len(selected)), dtype=int))]
    sample_report = []
    with zipfile.ZipFile(archive_path) as archive:
        for item in samples.itertuples(index=False):
            raw_rows, numbers, coordinates = parse_source_csv(archive.read(item.source_zip_member).decode())
            n = len(numbers)
            hessian = np.asarray(raw_rows[10 + 3*n:10 + 6*n], np.float32).reshape(n, 3, n, 3)
            derivative = np.asarray(raw_rows[10 + n:10 + 2*n], np.float32).reshape(n, 3, 3)
            row = records[int(item.official_dataset_index)]
            ii, jj = row.edge_index.numpy()
            expected_hi = hessian[np.arange(n), :, np.arange(n), :]
            expected_hij = hessian[jj, :, ii, :]
            parity = {name: np.array_equal(observed, expected) for name, observed, expected in
                      (("z", row.z.numpy(), numbers), ("pos", row.pos.numpy(), coordinates.astype(np.float32)),
                       ("Hi", row.Hi.numpy(), expected_hi), ("Hij_given_original_edge_index", row.Hij.numpy(), expected_hij),
                       ("dedipole_raw_no_sign_or_axis_changes", row.dedipole.numpy(), derivative))}
            if not all(parity.values()):
                raise ValueError("Original PT vs CSV physical label parity differs: " + json.dumps(parity))
            sample_report.append({"record_id": str(item.id), "qm9_id": int(item.qm9_id), "qm9s_id": int(item.qm9s_id),
                                  "official_dataset_index": int(item.official_dataset_index), "official_number": int(row.number),
                                  "csv_member": str(item.source_zip_member), "all_fields_exact": True, "checks": parity})
    for split in SPLITS:
        selected.loc[selected.split == split].reset_index(drop=True).to_parquet(root / (split + ".parquet"), index=False)
    # Re-authenticate the immutable source headers and geometry/index artifacts.
    # The original 2.88 GB source was authenticated before loading; records are
    # CPU data objects and no write handle to its mmap is exposed by this code.
    for name, ref in refs.items():
        if sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Source changed during input certification: " + name)
    artifacts = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                 for p in root.glob("*.parquet")}
    provenance = {"format": FORMAT, "status": "certified", "bounded": False, "counts": counts,
        "source_root": str(source_root), "official_dataset": refs["official_qm9s"], "source_references": refs,
        "forward_root": str(forward_root), "forward_provenance_sha256": refs["forward_provenance"]["sha256"],
        "pretraining_overlap": forward["pretraining_overlap"]["qm9s"],
        "split_policy": "original_forward_IR_availability_and_existing_train_val_test_order_unchanged",
        "paper_original_split": False, "comparison_protocol": "official_physical_pipeline_on_shared_protected_IR_split",
        "number_mapping_verified_schemes": matching, "official_record_count": len(records),
        "geometry_parity": {"records": len(selected), "all_H_atom_order_and_float32_coordinates_exact": True,
                            "total_atoms": atoms, "maximum_atomic_number": maximum_atomic_number},
        "original_edges": {"all_preserved_in_original_order": True, "total_edges": edges, "self_edges": self_edges,
                           "edges_at_least_5_angstrom": distance_over5, "maximum_distance_angstrom": max_distance,
                           "complete_directed_offdiagonal_pair_rows": complete_pair_rows,
                           "all_rows_contain_every_ordered_offdiagonal_pair": complete_pair_rows == len(selected),
                           "no_neighbor_rebuild_or_truncation": True},
        "original_labels": {"Hi": "eV/Angstrom^2, float32[N,3,3]", "Hij": "eV/Angstrom^2, float32[E,3,3], original edge order",
                            "dedipole": "Debye/Angstrom, float32[N,3,3], original signs/axes", "pos": "Angstrom, all H included"},
        "csv_physical_label_parity_scope": "bounded samples only; complete original PT integrity certified by official MD5/SHA",
        "csv_physical_label_parity": sample_report, "first_record_schema": first_schema,
        "target_ir": {"source": refs["ir_targets.npy"], "spec": forward["task_specs"]["ir"],
                      "availability": refs["ir_availability.npy"], "normalization": "already prepared once; do not normalize again"},
        "data_loading": {k: loaded[k] for k in ("safe_globals", "weights_only", "map_location", "mmap")},
        "artifacts": artifacts, "source_modified": False, "model_or_training_execution": False,
        "prepare_seconds": time.monotonic() - started}
    _write(root / "provenance.json", provenance)
    _write(root / "COMPLETE.json", {"format": FORMAT, "complete": True, "provenance_sha256": sha256(root / "provenance.json")})
    _write(root / "progress.json", {"stage": "complete", "complete": True, "counts": counts})
    return provenance


class DetaNetPaperDataset:
    """Original physical-label PyG samples selected by the locked common IR index."""
    def __init__(self, root, split, limit=0):
        if split not in SPLITS or limit < 0:
            raise ValueError("Unknown original IR partition or invalid limit")
        root = Path(root).resolve()
        marker = json.loads((root / "COMPLETE.json").read_text())
        provenance = json.loads((root / "provenance.json").read_text())
        if (marker.get("format") != FORMAT or marker.get("complete") is not True
                or marker.get("provenance_sha256") != sha256(root / "provenance.json")
                or provenance.get("format") != FORMAT or provenance.get("status") != "certified"
                or provenance.get("counts") != FULL_COUNTS):
            raise ValueError("Original physical-label input index is incomplete or changed")
        artifact = root / (split + ".parquet")
        if sha256(artifact) != provenance["artifacts"][artifact.name]["sha256"]:
            raise ValueError("Protected IR source assignments changed")
        self.root, self.split, self.provenance = root, split, provenance
        if sha256(Path(provenance["forward_root"]) / "provenance.json") != provenance["forward_provenance_sha256"]:
            raise ValueError("Original protected forward provenance changed")
        frame = pd.read_parquet(artifact)
        self.frame = frame.iloc[:limit].reset_index(drop=True) if limit else frame
        self.metadata = self.frame
        self.records = load_official_qm9s(provenance["official_dataset"]["path"])["records"]
        self._metadata = self.frame.to_dict("records")
        self.target_shape = (1, 3501)
        key = str(root)
        if key not in _PREPARED:
            path = Path(provenance["target_ir"]["source"]["path"])
            if sha256(path) != provenance["target_ir"]["source"]["sha256"]:
                raise ValueError("Original common IR target source changed")
            _PREPARED[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        self.targets = _PREPARED[key]

    def __len__(self):
        return len(self.frame)

    def __getstate__(self):
        raise RuntimeError("Original PyG dataset must be loaded once then shared by fork; spawn copies are disabled")

    def __getitem__(self, index):
        import torch
        from torch_geometric.data import Data
        if not 0 <= index < len(self):
            raise IndexError(index)
        item = self._metadata[index]
        original = self.records[int(item["official_dataset_index"])]
        fields = {name: getattr(original, name).clone() for name in ("pos", "z", "edge_index", "Hi", "Hij", "dedipole")}
        spectrum = torch.from_numpy(np.asarray(self.targets[int(item["original_forward_position"])], np.float32).copy()).reshape(1, 3501)
        return Data(**fields, record_id=str(item["id"]), number=int(original.number),
                    qm9_id=int(item["qm9_id"]), qm9s_id=int(item["qm9s_id"]), smiles=str(item["smiles"]),
                    inchikey14=str(item["inchikey14"]), linear=bool(item["source_linear"]),
                    target_ir=spectrum, y_ir=spectrum)
