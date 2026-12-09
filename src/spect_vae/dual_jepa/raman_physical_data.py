"""Raman derivative labels added to the immutable, all-H DetaNet input index.

The parent supplies its original atoms, coordinates, 5 Angstrom directed edges,
Hi and Hij without rebuilding them. Only missing polarizability derivatives
are read from authenticated QM9S CSV members. Preparation is data-only and must
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd

from .data import sha256
from .detanet_paper_data import DetaNetPaperDataset, FULL_COUNTS, SPLITS
from .forward_spectra_data import _write
from .optical_data import parse_source_csv


FORMAT = "raman_physical_common_inputs_v1"
DEPOLAR_COMPONENTS = ("xx", "yx", "yy", "zx", "zy", "zz")
DEPOLAR_FLAT_INDICES = (0, 3, 4, 6, 7, 8)
AUTHOR_MODEL_SHA256 = "293b89a7c8f21255b0246754c36768575c870967b1febecbcc381c402b4fc82e"


def check_author_depolar_contract():
    """Check the actual pinned author derivative method's order AND minus sign.

    Extract one method AST rather than importing author model code or weights.
    A nonsymmetric analytic polynomial distinguishes all nine matrix positions.
    Symmetric physical tensors identify yx=xy and zx=xz in the source simulator.
    """
    import torch
    from .detanet_raman_protocol import SOURCE_ROOT, verify_author_source
    source = verify_author_source()
    path = SOURCE_ROOT / "author/detanet_model/detanet.py"
    if sha256(path) != AUTHOR_MODEL_SHA256:
        raise ValueError("Unauthenticated author depolar method")
    tree = ast.parse(path.read_text())
    methods = [node for parent in tree.body if isinstance(parent, ast.ClassDef)
               for node in parent.body if isinstance(node, ast.FunctionDef)
               and node.name == "grad_polarzability"]
    if len(methods) != 1:
        raise ValueError("Expected one author polarizability derivative method")
    namespace = {"torch": torch, "grad": torch.autograd.grad}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    pos = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_()
    coefficients = torch.arange(1, 55, dtype=torch.float64).reshape(2, 3, 9)
    polar = (pos[..., None] * coefficients).sum((0, 1)).reshape(1, 3, 3)
    mask = torch.tril(torch.ones((3, 3))).flatten()
    observed = namespace["grad_polarzability"](SimpleNamespace(mask=mask), polar, pos)
    expected = -coefficients[..., list(DEPOLAR_FLAT_INDICES)]
    # The author allocates depolar in the current default float32 dtype.
    if not torch.equal(observed, expected.to(observed.dtype)):
        raise ValueError("Author depolar sign or six-component order differs")
    return {"passed": True, "author_source": source, "model_sha256": AUTHOR_MODEL_SHA256,
            "method": "grad_polarzability", "flat_matrix_indices": list(DEPOLAR_FLAT_INDICES),
            "components": list(DEPOLAR_COMPONENTS), "negative_coordinate_derivative": True,
            "raw_CSV_labels": "as_stored; no sign flip, transpose or component permutation",
            "component_symmetry_aliases": {"yx": "xy", "zx": "xz"},
            "numeric_polynomial_maximum_absolute_difference": 0.0}


def parse_raman_physical_csv(text, original=None):
    """Return raw float32[N,3,6], optionally certify every parent physical field."""
    rows, z, xyz = parse_source_csv(text)
    n = len(z)
    raw = np.asarray(rows[10 + 2 * n:10 + 3 * n], dtype=np.float64)
    if raw.shape != (n, 18) or not np.isfinite(raw).all():
        raise ValueError("Invalid raw polarizability derivative block")
    depolar = raw.astype(np.float32).reshape(n, 3, 6)
    if not np.isfinite(depolar).all():
        raise ValueError("Polarizability derivative exceeds float32 storage")
    if original is not None:
        hessian = np.asarray(rows[10 + 3 * n:10 + 6 * n], np.float32).reshape(n, 3, n, 3)
        ii, jj = original.edge_index.numpy()
        checks = {"z": np.array_equal(original.z.numpy(), z),
                  "pos": np.array_equal(original.pos.numpy(), xyz.astype(np.float32)),
                  "Hi": np.array_equal(original.Hi.numpy(), hessian[np.arange(n), :, np.arange(n), :]),
                  "Hij_original_edge_order": np.array_equal(original.Hij.numpy(), hessian[jj, :, ii, :])}
        if not all(checks.values()):
            raise ValueError("Raman CSV/parent physical parity differs: " + json.dumps(checks))
    return depolar


def _reference(path, expected=None):
    path = Path(path).resolve()
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError("Raman physical source SHA differs: " + str(path))
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def prepare_raman_physical_data(physical_root, output, *, splits=("train", "val"),
                                limit_per_split=None, limit_train=None, limit_val=None,
                                resume=False, flush_every=128):
    """Prepare only new derivative arrays; never modify parent datasets.

    ZIP members are visited in archive byte-offset order. A completion mask and
    per-record digest allow explicit continuation of this preparation directory
    after interruption. Resume rechecks every completed slice before skipping
    its source member. No archive extraction or random tar-member scans occur.
    """
    from tqdm import tqdm
    splits = tuple(splits)
    if (not splits or len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits)
            or any(value is not None and value < 1 for value in (limit_per_split, limit_train, limit_val))
            or flush_every < 1):
        raise ValueError("Invalid Raman input splits, limit or flush interval")
    limits = {split: limit_per_split for split in splits}
    for split, value in (("train", limit_train), ("val", limit_val)):
        if value is not None:
            if split not in splits:
                raise ValueError("Explicit Raman split limit has no selected split")
            limits[split] = value
    root, parent_root = Path(output).resolve(), Path(physical_root).resolve()
    if root == parent_root or parent_root in root.parents and root.name in ("train", "val", "test"):
        raise ValueError("Raman preparation requires an independent output directory")
    started = time.monotonic()
    if resume:
        if not root.is_dir() or (root / "COMPLETE.json").exists():
            raise ValueError("Resume requires an incomplete preparation directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
    parents = {split: DetaNetPaperDataset(parent_root, split, limit=limits[split] or 0) for split in splits}
    parent_provenance = next(iter(parents.values())).provenance
    refs = {"parent_provenance": _reference(parent_root / "provenance.json"),
            "parent_complete": _reference(parent_root / "COMPLETE.json")}
    archive_ref = parent_provenance["source_references"]["source_csv_archive"]
    refs["source_csv_archive"] = _reference(archive_ref["path"], archive_ref["sha256"])
    refs["preparation_code"] = _reference(__file__)
    author_contract = check_author_depolar_contract()
    frames = []
    counts = {}
    for split, parent in parents.items():
        frame = parent.frame.copy()
        frame["parent_split_position"] = np.arange(len(frame), dtype=np.int64)
        frame["n_atoms"] = [len(parent.records[int(i)].z) for i in frame.official_dataset_index]
        counts[split] = len(frame)
        frames.append(frame)
        refs["parent/" + split + ".parquet"] = _reference(parent_root / (split + ".parquet"),
                    parent_provenance["artifacts"][split + ".parquet"]["sha256"])
    frame = pd.concat(frames, ignore_index=True)
    offsets = np.concatenate(([0], np.cumsum(frame.n_atoms.to_numpy(np.int64))))
    frame["depolar_start"], frame["depolar_stop"] = offsets[:-1], offsets[1:]
    plan = {"format": FORMAT, "physical_root": str(parent_root), "splits": list(splits),
            "selection_limits": limits, "counts": counts, "references": refs,
            "total_atoms": int(offsets[-1]), "author_depolar_contract": author_contract}
    if resume:
        if json.loads((root / "preparation_plan.json").read_text()) != plan:
            raise ValueError("Raman preparation resume source, selection or code changed")
        saved = pd.read_parquet(root / "metadata.parquet")
        if not saved.equals(frame):
            raise ValueError("Raman preparation resume molecule/atom assignments changed")
        values = np.load(root / "depolar.npy", mmap_mode="r+", allow_pickle=False)
        complete = np.load(root / "prepared_rows.npy", mmap_mode="r+", allow_pickle=False)
        digests = np.load(root / "row_sha256.npy", mmap_mode="r+", allow_pickle=False)
    else:
        _write(root / "preparation_plan.json", plan)
        frame.to_parquet(root / "metadata.parquet", index=False)
        values = np.lib.format.open_memmap(root / "depolar.npy", mode="w+", dtype=np.float32,
                                           shape=(int(offsets[-1]), 3, 6))
        complete = np.lib.format.open_memmap(root / "prepared_rows.npy", mode="w+", dtype=np.bool_, shape=(len(frame),))
        digests = np.lib.format.open_memmap(root / "row_sha256.npy", mode="w+", dtype="S64", shape=(len(frame),))
        complete[:] = False
        digests[:] = b""
        values.flush(); digests.flush(); complete.flush()
    if (values.dtype != np.float32 or values.shape != (int(offsets[-1]), 3, 6)
            or complete.dtype != np.bool_ or complete.shape != (len(frame),)
            or digests.dtype != np.dtype("S64") or digests.shape != (len(frame),)):
        raise ValueError("Raman resume arrays have invalid dtype or shape")
    for index in np.flatnonzero(complete):
        segment = values[offsets[index]:offsets[index + 1]]
        if hashlib.sha256(segment.tobytes()).hexdigest().encode() != digests[index]:
            raise ValueError("Completed Raman preparation slice changed")
    def flush(stage):
        values.flush(); digests.flush(); complete.flush()
        _write(root / "progress.json", {"format": FORMAT, "stage": stage, "complete": False,
               "prepared_records": int(complete.sum()), "records": len(frame), "counts": counts,
               "elapsed_seconds": time.monotonic() - started})
    flush("read_source_members")
    metadata = frame.to_dict("records")
    try:
        with zipfile.ZipFile(refs["source_csv_archive"]["path"]) as archive:
            pending = sorted(np.flatnonzero(~complete), key=lambda i: archive.getinfo(metadata[i]["source_zip_member"]).header_offset)
            for count, index in enumerate(tqdm(pending, desc="Certify raw Raman derivative labels")):
                item = metadata[index]
                info = archive.getinfo(item["source_zip_member"])
                if info.CRC != int(item["source_crc32"]):
                    raise ValueError("Raman source ZIP member CRC differs")
                text = archive.read(info).decode()
                original = parents[item["split"]].records[int(item["official_dataset_index"])]
                depolar = parse_raman_physical_csv(text, original)
                if depolar.shape[0] != item["n_atoms"]:
                    raise ValueError("Raman source atom count changed")
                values[offsets[index]:offsets[index + 1]] = depolar
                digests[index] = hashlib.sha256(depolar.tobytes()).hexdigest().encode()
                complete[index] = True
                if (count + 1) % flush_every == 0:
                    flush("read_source_members")
        flush("authenticate_finished_arrays")
        if not complete.all() or not np.isfinite(values).all():
            raise ValueError("Incomplete or nonfinite Raman derivative preparation")
        for name, ref in refs.items():
            if sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("Raman preparation source changed: " + name)
        artifacts = {name: _reference(root / name) for name in
                     ("metadata.parquet", "depolar.npy", "prepared_rows.npy", "row_sha256.npy", "preparation_plan.json")}
        bounded = any(value is not None for value in limits.values())
        provenance = {"format": FORMAT, "status": "bounded_execution_fixture" if bounded else "certified",
            "bounded": bounded, "counts": counts, "parent_full_counts": FULL_COUNTS,
            "selection_limits": limits,
            "physical_root": str(parent_root), "references": refs, "artifacts": artifacts,
            "parent_provenance_sha256": refs["parent_provenance"]["sha256"],
            "parent_provenance": copy.deepcopy(parent_provenance),
            "author_depolar_contract": author_contract,
            "pretraining_overlap": copy.deepcopy(parent_provenance["pretraining_overlap"]),
            "selection": "unchanged_parent_IR_available_identities_and_per_split_order",
            "scope": "parent_has_115477_train_records; four_non_IR_optical_train_records_not_added",
            "split_policy": "no_new_molecule_or_split_assignments", "paper_original_split": False,
            "all_selected_rows_raw_CSV_z_pos_Hi_Hij_exact": True,
            "original_edges": copy.deepcopy(parent_provenance["original_edges"]),
            "depolar": {"shape": ["N", 3, 6], "dtype": "float32", "unit": "a0^3/Angstrom",
                "components": list(DEPOLAR_COMPONENTS), "source_rows": "10+2*N:10+3*N, reshape(N,3,6)",
                "transforms": "float64_parse_to_float32_only; original signs/axes/components retained"},
            "model_forward_or_optimizer_updates": 0, "source_modified": False,
            "test_records_read": int(counts.get("test", 0)), "prepare_seconds_this_invocation": time.monotonic() - started}
        _write(root / "provenance.json", provenance)
        _write(root / "COMPLETE.json", {"format": FORMAT, "complete": True,
                                         "provenance_sha256": sha256(root / "provenance.json")})
        _write(root / "progress.json", {"stage": "complete", "complete": True, "counts": counts, "bounded": bounded})
        return provenance
    except BaseException as error:
        flush("interrupted_or_failed_preserved_for_explicit_resume")
        _write(root / "last_error.json", {"type": type(error).__name__, "message": str(error),
                                          "source_modified": False, "complete": False})
        raise


class RamanPhysicalDataset:
    """Read-only physical-label samples; fork workers share authenticated parents."""
    def __init__(self, root, split, limit=None):
        if split not in SPLITS or (limit is not None and limit < 1):
            raise ValueError("Invalid Raman physical split or limit")
        root = Path(root).resolve()
        marker = json.loads((root / "COMPLETE.json").read_text())
        provenance = json.loads((root / "provenance.json").read_text())
        if (marker.get("format") != FORMAT or marker.get("complete") is not True
                or marker.get("provenance_sha256") != sha256(root / "provenance.json")
                or provenance.get("format") != FORMAT
                or provenance.get("status") not in ("certified", "bounded_execution_fixture")
                or split not in provenance["counts"]):
            raise ValueError("Raman physical inputs incomplete, changed or split unavailable")
        for name, ref in provenance["artifacts"].items():
            if sha256(root / name) != ref["sha256"]:
                raise ValueError("Raman derivative artifact changed: " + name)
        parent_root = Path(provenance["physical_root"])
        if sha256(parent_root / "provenance.json") != provenance["parent_provenance_sha256"]:
            raise ValueError("Raman physical parent provenance changed")
        self.parent = DetaNetPaperDataset(parent_root, split)
        frame = pd.read_parquet(root / "metadata.parquet")
        frame = frame.loc[frame.split == split].reset_index(drop=True)
        if len(frame) != provenance["counts"][split]:
            raise ValueError("Raman physical split count changed")
        for item in frame.itertuples(index=False):
            original = self.parent.frame.iloc[int(item.parent_split_position)]
            if (str(item.id) != str(original.id)
                    or int(item.official_dataset_index) != int(original.official_dataset_index)):
                raise ValueError("Raman physical parent split or identity changed")
        self.frame = frame.iloc[:limit].copy().reset_index(drop=True) if limit else frame
        self.root, self.split, self.provenance = root, split, copy.deepcopy(provenance)
        self.full_records = int(provenance["parent_full_counts"][split])
        self.bounded = bool(provenance["bounded"] or len(self.frame) < self.full_records)
        self.provenance["original_Hessian_edge_truncation"] = {
            "original_method_radius_angstrom": 5.0,
            "original_directed_edge_list_retained": True,
            "every_offdiagonal_pair_present": False,
            "synthesis": "unrepresented_Hessian_blocks_remain_zero_per_original_method",
            "full_CSV_Hessian_spectrum_equality": "not_claimed; original_5A_truncation_unchanged",
        }
        self.metadata, self.records = self.frame, self.parent.records
        self._metadata = self.frame.to_dict("records")
        self.depolar = np.load(root / "depolar.npy", mmap_mode="r", allow_pickle=False)
        if self.depolar.dtype != np.float32 or self.depolar.ndim != 3 or self.depolar.shape[1:] != (3, 6):
            raise ValueError("Raman derivative storage dtype or shape changed")

    def __len__(self):
        return len(self.frame)

    def __getstate__(self):
        raise RuntimeError("Load Raman parents once before forking; spawn copies are disabled")

    def __getitem__(self, index):
        import torch
        if not 0 <= index < len(self):
            raise IndexError(index)
        item = self._metadata[index]
        sample = self.parent[int(item["parent_split_position"])]
        value = np.asarray(self.depolar[int(item["depolar_start"]):int(item["depolar_stop"])])
        if value.shape != (len(sample.z), 3, 6) or not np.isfinite(value).all():
            raise ValueError("Raman derivative sample shape or values changed")
        sample.depolar = torch.from_numpy(value.copy())
        return sample
