"""Locked experimental NMR protocols and physical-axis input adapters.

The 34-row in-house ``val`` file is a protected test, never training validation.
All indices contain raw numerical inputs, not cached model representations.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import inchi

from .data import expanded, sha256


def _identity(smiles):
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(str(smiles))
        key = inchi.MolToInchiKey(molecule) if molecule is not None else ""
    if not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
        raise ValueError("Unresolved experimental molecule identity")
    return key[:14]


def _checked(path, expected, sources):
    path = expanded(path)
    actual = sha256(path)
    if not expected or actual != expected:
        raise ValueError(f"Experimental source hash mismatch: {path}")
    sources[str(path)] = actual
    return path


def prepare_nmr_protocol(clean_root, output, seed=42, validation_fraction=.02):
    """Carve validation identities from allowed H training rows, without spectra.

    Does not alter the original files/splits. The newly held-out keys must be
    excluded by the SECS-only pretraining index before that index is built.
    """
    if type(seed) is not int or not 0 < validation_fraction < 1:
        raise ValueError("Invalid fixed experimental validation policy")
    root, output = expanded(clean_root), expanded(output)
    current = json.loads((root / "CURRENT.json").read_text())
    revision = root / current["active_data_revision"]
    protocol_root = revision / "protocol_views"
    protocols = json.loads((protocol_root / "protocols.json").read_text())
    sources = {}
    _checked(revision / "provenance/verification.json", current["verification_sha256"], sources)
    for overlay in current.get("required_safety_overlays", []):
        _checked(root / overlay["audit_report"], overlay["audit_report_sha256"], sources)
    task = protocols["finetuning"]["inhouse_train"]
    selector = _checked(protocol_root / task["selector"], protocols["selector_sha256"][task["selector"]], sources)
    # Hashing bytes verifies provenance; only identity columns of selectors are read.
    source = _checked(task["original_source"], task["source_sha256"], sources)
    frame = pq.read_table(selector).to_pandas()
    if frame.audit_key.isna().any() or frame.source_row.duplicated().any():
        raise ValueError("Invalid in-house allowed-row selector")
    computed = [_identity(smiles) for smiles in frame.smiles]
    if computed != frame.audit_key.tolist():
        raise ValueError("In-house identity no longer agrees with the locked audit")
    keys = sorted(set(computed))
    if len(keys) < 2:
        raise ValueError("Too few training identities for independent validation")
    ranked = sorted(keys, key=lambda key: hashlib.sha256(
        f"strategy4_inhouse_validation_v1:{seed}:{key}".encode()).digest())
    count = min(len(keys) - 1, max(1, math.ceil(len(keys) * validation_fraction)))
    held_out = set(ranked[:count])
    frame["split"] = ["val" if key in held_out else "train" for key in frame.audit_key]
    frame["original_split"] = "train"
    frame["inchikey14"] = frame.audit_key
    output.mkdir(parents=True, exist_ok=False)
    split_path = output / "inhouse_split.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), split_path)
    protected_path = output / "additional_protected_keys.parquet"
    protected = pa.Table.from_pylist([dict(inchikey14=key, audit_key=key,
        reason="strategy4_inhouse_training_pool_validation") for key in sorted(held_out)])
    pq.write_table(protected, protected_path)
    metadata = dict(format="strategy4_real_nmr_protocol_v1", seed=seed,
        requested_validation_fraction=validation_fraction,
        policy="Lowest seeded SHA256 ranks of unique allowed training InChIKey14; ceil fraction; all same-identity observations stay together",
        identity="RDKit standard InChIKey14; no additional salt/tautomer equivalence asserted",
        h_source=str(source), h_source_sha256=task["source_sha256"],
        source_selector=str(selector), source_selector_sha256=sha256(selector),
        original_allowed_train_rows=len(frame), unique_identities=len(keys),
        counts=frame.split.value_counts().to_dict(), validation_identities=len(held_out),
        original_training_split_preserved=True,
        original_inhouse_34_role="test; not used for early stopping",
        chemotion_role="external test; not used for training or early stopping",
        spectra_read_for_split=False, current_sha256=sha256(root / "CURRENT.json"),
        protocols_sha256=sha256(protocol_root / "protocols.json"), sources=sources,
        artifacts={split_path.name: sha256(split_path), protected_path.name: sha256(protected_path)},
        pretraining_requirement="Exclude all additional_protected_keys from SECS paired train and internal monitor; bind this protocol hash in provenance")
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def carbon_vector(shifts, points=2048, ppm_range=(-5., 230.)):
    """Binary C peaks on a fixed physical grid; no per-record max-shift scaling."""
    values = np.asarray(shifts, np.float64)
    low, high = map(float, ppm_range)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Empty/nonfinite C-NMR peak list")
    if type(points) is not int or points < 2 or not low < high:
        raise ValueError("Invalid C-NMR physical axis")
    if (values < low).any() or (values > high).any():
        raise ValueError("C-NMR shift outside declared physical axis")
    # Nearest coordinate on the backbone's inclusive linspace; exact endpoints safe.
    indices = np.floor((values - low) / (high - low) * (points - 1) + .5).astype(np.int64)
    output = np.zeros(points, np.float32)
    output[indices] = 1.
    return output[None, :]


def hydrogen_vector(values, points=10000):
    values = np.asarray(values, np.float32)
    if values.ndim != 1 or values.shape != (points,) or not np.isfinite(values).all():
        raise ValueError("Experimental H-NMR must be a finite vector on the declared fixed grid")
    if not np.any(values != 0):
        raise ValueError("Empty experimental H-NMR signal")
    return values[None, :]


def chemotion_vector(record, points=10000, ppm_range=(10., -2.)):
    """Interpolate physical ppm coordinates; never normalize each record's axis."""
    x, y = np.asarray(record["x"], np.float64), np.asarray(record["y"], np.float64)
    if x.ndim != 1 or len(x) < 2 or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid Chemotion physical-axis spectrum")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError("Chemotion ppm coordinates must be distinct")
    first, last = map(float, ppm_range)
    low, high = sorted((first, last))
    if points < 2 or not low < high or x[0] > low + 1e-6 or x[-1] < high - 1e-6:
        raise ValueError("Chemotion spectrum does not cover the declared physical grid")
    values = np.interp(np.linspace(first, last, points), x, y).astype(np.float32)
    return hydrogen_vector(values, points)


def build_real_nmr(config, output, *, include_test=False, external_chemotion=False, limit_per_split=0):
    """Build independent raw-record NMR indices without changing source splits.

    Default builds train/validation only. Protected tests require an explicit
    flag, and Chemotion is always a separate test-only index.
    """
    cfg, model = config["data"], config["model"]
    family = cfg.get("family")
    if cfg.get("purpose") != "finetune" or family not in {"inhouse_h", "nmrshiftdb_c"}:
        raise ValueError("Unsupported independent experimental NMR task")
    if type(limit_per_split) is not int or limit_per_split < 0:
        raise ValueError("Invalid bounded-index limit")
    if external_chemotion and (family != "inhouse_h" or not include_test):
        raise ValueError("Chemotion requires H-NMR config and explicit --include-test")
    if family == "nmrshiftdb_c" and include_test:
        raise ValueError("No paired in-house C-NMR test source is available; cannot invent test labels")
    name = "h_nmr" if family == "inhouse_h" else "c_nmr"
    spec = model["modalities"][name]
    axis = spec.get("axis", {})
    expected_axis = [10., -2.] if name == "h_nmr" else [-5., 230.]
    points = 10000 if name == "h_nmr" else 2048
    grid = "descending_inclusive_linear" if name == "h_nmr" else "inclusive_linear"
    if (axis.get("range") != expected_axis or axis.get("points") != points
            or axis.get("unit") != "ppm" or axis.get("grid") != grid
            or spec.get("input", {}).get("input_length") != points):
        raise ValueError("Experimental NMR must retain the declared pretrained physical grid")
    root, output = expanded(cfg["clean_root"]), expanded(output)
    if output.exists():
        raise FileExistsError(output)
    current = json.loads((root / "CURRENT.json").read_text())
    revision = root / current["active_data_revision"]
    protocol_root = revision / "protocol_views"
    protocols = json.loads((protocol_root / "protocols.json").read_text())
    sources = {}
    _checked(revision / "provenance/verification.json", current["verification_sha256"], sources)
    for overlay in current.get("required_safety_overlays", []):
        _checked(root / overlay["audit_report"], overlay["audit_report_sha256"], sources)
    audit = revision / "provenance/exclusion_v4"
    materialization = json.loads((revision / "provenance/materialization.json").read_text())
    report = json.loads(_checked(audit / "report.json", materialization["audit_report_sha256"], sources).read_text())
    audit_config = json.loads((audit / "config.json").read_text())
    source_specs = {item["name"]: item for item in audit_config["sources"]}
    pieces, original_roles = [], {}

    def audited_source(source_name, column):
        path = _checked(source_specs[source_name]["path"], report["sources"][source_name]["sha256"], sources)
        return path, pq.read_table(path, columns=["smiles", column])

    def selected_rows(table, selector, split, original_split):
        selected = table.take(selector.source_row.to_numpy()).to_pylist()
        for record, identity in zip(selected, selector.audit_key):
            if _identity(record["smiles"]) != identity:
                raise ValueError("Experimental selector identity does not match original rows")
        for record, row, identity in zip(selected, selector.source_row, selector.audit_key):
            pieces.append(dict(record=record, source_row=int(row), key=identity,
                               split=split, original_split=original_split))

    protocol_hash = None
    if external_chemotion:
        path, table = audited_source("chemotion_external", "h_nmr")
        for row, record in enumerate(table.to_pylist()):
            pieces.append(dict(record=record, source_row=row, key=_identity(record["smiles"]),
                               split="test", original_split="external_author_train_file"))
        original_roles[str(path)] = "external test; author package filename train is not a training authorization"
    elif family == "inhouse_h":
        protocol_dir = expanded(cfg["downstream_protocol"])
        metadata = json.loads((protocol_dir / "protocol.json").read_text())
        protocol_hash = sha256(protocol_dir / "protocol.json")
        if (metadata.get("format") != "strategy4_real_nmr_protocol_v1"
                or metadata["current_sha256"] != sha256(root / "CURRENT.json")
                or metadata["protocols_sha256"] != sha256(protocol_root / "protocols.json")):
            raise ValueError("Experimental H split protocol differs from current audited data")
        split_file = _checked(protocol_dir / "inhouse_split.parquet", metadata["artifacts"]["inhouse_split.parquet"], sources)
        protected_file = _checked(protocol_dir / "additional_protected_keys.parquet", metadata["artifacts"]["additional_protected_keys.parquet"], sources)
        selector = pq.read_table(split_file).to_pandas()
        val_keys = set(selector.loc[selector.split.eq("val"), "audit_key"])
        protected_keys = set(pq.read_table(protected_file)["inchikey14"].to_pylist())
        if val_keys != protected_keys or set(selector.split) != {"train", "val"}:
            raise ValueError("H validation identity protection is incomplete")
        if (selector.groupby("audit_key").split.nunique() > 1).any():
            raise ValueError("Experimental H identities cross train/validation")
        path = _checked(metadata["h_source"], metadata["h_source_sha256"], sources)
        table = pq.read_table(path, columns=["smiles", "h_nmr"])
        for split in ["train", "val"]:
            selected_rows(table, selector.loc[selector.split.eq(split)], split, "author_train")
        original_roles[str(path)] = "author train; fixed validation carved only from allowed training identities"
        if include_test:
            path, table = audited_source("inhouse_34", "h_nmr")
            for row, record in enumerate(table.to_pylist()):
                pieces.append(dict(record=record, source_row=row, key=_identity(record["smiles"]),
                                   split="test", original_split="author_val_file_paper_test"))
            original_roles[str(path)] = "paper's protected 34-molecule test"
    else:
        task = protocols["finetuning"]["nmrshiftdb_train"]
        selector_path = _checked(protocol_root / task["selector"], protocols["selector_sha256"][task["selector"]], sources)
        train_selector = pq.read_table(selector_path).to_pandas()
        path = _checked(task["original_source"], task["source_sha256"], sources)
        selected_rows(pq.read_table(path, columns=["smiles", "c_nmr"]), train_selector, "train", "author_train")
        original_roles[str(path)] = "author train selected by existing independent fine-tuning protocol"
        filename = "nmrshiftdb_val_finetuning_validation_rows.parquet"
        val_selector = pq.read_table(_checked(protocol_root / filename, protocols["selector_sha256"][filename], sources)).to_pandas()
        protected = set(pq.read_table(audit / "excluded_keys.parquet")["inchikey14"].to_pylist())
        if set(val_selector.audit_key) - protected:
            raise ValueError("C validation is not fully protected from pretraining")
        path, table = audited_source("nmrshiftdb_val", "c_nmr")
        selected_rows(table, val_selector, "val", "author_val")
        original_roles[str(path)] = "author validation with existing task-test exclusions; never substitutes for in-house C test"

    identity_splits = {}
    for item in pieces:
        if item["key"] in identity_splits and identity_splits[item["key"]] != item["split"]:
            raise ValueError("Experimental molecule identity crosses task splits")
        identity_splits[item["key"]] = item["split"]
    if limit_per_split:
        selected, counts = [], {}
        for item in pieces:
            split = item["split"]
            if counts.get(split, 0) < limit_per_split:
                selected.append(item)
                counts[split] = counts.get(split, 0) + 1
        pieces = selected
    output.mkdir(parents=True, exist_ok=False)
    connection = sqlite3.connect(output / "index.sqlite")
    connection.execute("CREATE TABLE records (id TEXT PRIMARY KEY, smiles TEXT, group_key TEXT, split TEXT, payload TEXT)")
    counts, quality = {}, []
    try:
        for item in pieces:
            record, split = item["record"], item["split"]
            try:
                if external_chemotion:
                    values = chemotion_vector(record["h_nmr"], points, expected_axis)
                elif name == "h_nmr":
                    values = hydrogen_vector(record[name], points)
                else:
                    values = carbon_vector(record[name], points, expected_axis)
            except ValueError as error:
                allowed = (split == "train" and name == "c_nmr"
                           and cfg.get("invalid_train_policy") == "quarantine_outside_axis"
                           and str(error) == "C-NMR shift outside declared physical axis")
                if not allowed:
                    raise
                quality.append(dict(source_row=item["source_row"], inchikey14=item["key"],
                                    original_split=item["original_split"], split=split, reason=str(error)))
                continue
            identifier = f"{'chemotion_h' if external_chemotion else family}:{split}:{item['source_row']}"
            payload = dict(inputs={name: {"values": values.tolist()}}, conditions={},
                           source_row=item["source_row"], original_split=item["original_split"])
            connection.execute("INSERT INTO records VALUES (?,?,?,?,?)", (
                identifier, record["smiles"], item["key"], split, json.dumps(payload, allow_nan=False)))
            counts[split] = counts.get(split, 0) + 1
        connection.execute("CREATE INDEX records_split ON records(split)")
        connection.commit()
    finally:
        connection.close()
    provenance = dict(format="raw_records_v1", purpose="finetune", family=family,
        counts=counts, config=cfg,
        modalities={key: model["modalities"][key] for key in ["molecule", name]},
        backbone_modalities=model["modalities"], generation=model.get("generation", {}),
        index_sha256=sha256(output / "index.sqlite"), sources=sources,
        current_sha256=sha256(root / "CURRENT.json"), protocols_sha256=sha256(protocol_root / "protocols.json"),
        downstream_protocol_sha256=protocol_hash, original_source_roles=original_roles,
        identity="InChIKey14", include_test=include_test, external_test_only=external_chemotion,
        limit_per_split=limit_per_split, physical_axis=axis,
        nmr_conversion="H original 10000 vector descending 10→-2ppm / C binary nearest inclusive -5→230ppm 2048 grid; max_shift never rescales axis",
        c_nmr_representation_difference="Real C records provide chemical shifts only, converted to binary peaks; simulated C inputs contain continuous intensity. No invented linewidth/intensity.",
        independent_initialization_requirement="Same SECS paired pretraining checkpoint; never a different downstream checkpoint",
        original_splits_changed=False, test_used_for_training_or_selection=False,
        quarantined_train_rows=len(quality))
    if quality:
        (output / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
        provenance["quality_sha256"] = sha256(output / "quality.json")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance
