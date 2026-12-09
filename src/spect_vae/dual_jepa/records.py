"""Audited NIST/CANOPUS/QM9 adapters; immutable raw-record SQLite shards.

Stores numeric raw inputs, never model latents. No speculative cross-source joins.
"""
import hashlib
import io
import json
import math
import re
import sqlite3
import zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from torch.utils.data import Dataset
from .data import expanded, sha256
from .graph_inputs import molecule_graph_tensors
from .extensions import CONDITION_DIM
from .quantum_spectra import parse_qm9s


def condition_vector(row):
    x = np.zeros(CONDITION_DIM, np.float32)
    for index, key, scale in [(0, "precursor_mz", 1000.), (2, "nce", 100.)]:
        try:
            value = float(row.get(key))
            if math.isfinite(value):
                x[index:index+2] = value / scale, 1
        except (ValueError, TypeError):
            pass
    energy = str(row.get("collision_energy", ""))
    match = re.search(r'([0-9.]+)\s*eV', energy, re.I)
    if match:
        x[4:6] = float(match[1]) / 100., 1
    adduct = str(row.get("adduct", row.get("ionization", ""))).replace(" ", "")
    for j, name in enumerate(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"]):
        x[6+j] = adduct == name
    x[10] = not x[6:10].any()
    family = str(row.get("instrument_family", "")).lower()
    x[11], x[12] = "orbitrap" in family, "tof" in family
    frag = str(row.get("frag_mode", "")).upper()
    x[13], x[14] = frag == "HCD", frag == "CID"
    x[15] = str(row.get("ion_mode", "")).lower() == "negative" or adduct.endswith("-")
    return x


def canopus_peaks(path):
    mz, intensity, active = [], [], False
    precursor = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith(">parentmass"):
            precursor = float(line.split()[1])
        if line.startswith(">"):
            active = line.lower().startswith((">ms2", ">collision", ">merged"))
        elif active and line and not line.startswith("#"):
            fields = line.split()
            if len(fields) >= 2:
                mz.append(float(fields[0])); intensity.append(float(fields[1]))
    if not mz:
        raise ValueError(f"No MS2 peaks in {path}")
    return mz, intensity, precursor


def checked(path, expected, provenance):
    path = expanded(path)
    digest = sha256(path)
    if not expected or digest != expected:
        raise ValueError(f"Audited source hash mismatch: {path}")
    provenance[str(path)] = digest
    return path


_QUANTUM_ARCHIVES = {}


def quantum_record(task):
    path, row, specs, unstable_policy = task
    if path not in _QUANTUM_ARCHIVES:
        _QUANTUM_ARCHIVES[path] = zipfile.ZipFile(path)
    archive = _QUANTUM_ARCHIVES[path]
    member = archive.getinfo(row["source_zip_member"])
    if member.CRC != int(row["source_crc32"]):
        raise ValueError("QM9S member CRC mismatch")
    text = archive.read(member).decode()
    reason = None
    try:
        z, xyz, spectra = parse_qm9s(text, specs)
    except ValueError as error:
        if unstable_policy != "unavailable_vibrational_spectra" or str(error) != "QM9S unstable vibrational mode below -20 cm^-1":
            raise
        # Preserve molecule, coordinates and UV. Do not invent stable IR/Raman labels.
        reason = str(error)
        z, xyz, spectra = parse_qm9s(text, {n: v for n, v in specs.items() if n not in {"ir", "raman"}})
    inputs = {"geometry": {"atomic_numbers": z.tolist(), "positions": xyz.tolist()}}
    inputs.update({name: {"values": [values.tolist()]} for name, values in spectra.items()})
    return inputs, reason


def build_records(config, output, limit_per_split=0, *, include_test=None):
    cfg, model = config["data"], config["model"]
    purpose, family = cfg["purpose"], cfg["family"]
    include_test = cfg.get("include_test", True) if include_test is None else include_test
    if not isinstance(include_test, bool):
        raise ValueError("include_test must be a boolean")
    if purpose not in {"pretrain", "finetune"} or family not in {"nist", "canopus", "qm9s", "qm9nmr"}:
        raise ValueError("Unsupported raw-record protocol")
    root = expanded(cfg["clean_root"])
    current = json.loads((root / "CURRENT.json").read_text())
    revision = root / current["active_data_revision"]
    protocol_root = revision / "protocol_views"
    protocols = json.loads((protocol_root / "protocols.json").read_text())
    materialization = json.loads((revision / "provenance/materialization.json").read_text())
    sources = {}
    checked(revision / "provenance/verification.json", current["verification_sha256"], sources)
    for overlay in current.get("required_safety_overlays", []):
        checked(root / overlay["audit_report"], overlay["audit_report_sha256"], sources)
        if family != "canopus" and overlay.get("other_v4_pretraining_sources_affected") is not False:
            raise ValueError("Unresolved pretraining safety overlay")
    key = family + "_train"
    protocol = protocols["shared_pretraining" if purpose == "pretrain" else "finetuning"][key]
    selector_path = protocol_root / protocol["selector"]
    selector_hash = protocols["selector_sha256"][protocol["selector"]]
    override = current.get("canopus_pretraining_override") if family == "canopus" and purpose == "pretrain" else None
    if override:
        selector_path, selector_hash = root / override["selector"], override["selector_sha256"]
        source = checked(root / override["train"], override["train_sha256"], sources)
        source_offset = "clean_row"
    else:
        source = checked(protocol["original_source"], protocol["source_sha256"], sources)
        source_offset = "source_row"
    checked(selector_path, selector_hash, sources)
    selectors = pq.read_table(selector_path).to_pandas()
    # Exclude unused fingerprint/property columns; preserve every spectral observation.
    columns = None
    if family == "nist":
        columns = ["smiles", "inchikey14", "spec_id", "peak_mz", "peak_intensity", "precursor_mz", "nce", "collision_energy", "adduct", "instrument_family", "frag_mode", "ion_mode"]
    source_table = pq.read_table(source, columns=columns)
    selected = source_table.take(selectors[source_offset].to_numpy()).to_pandas()
    if selected.inchikey14.tolist() != selectors.inchikey14.tolist():
        raise ValueError("Selector identity does not match source rows")
    selected["_split"] = selectors.pretrain_split.replace({"monitor": "val"}).to_numpy() if purpose == "pretrain" else "train"
    frames = [selected]
    if purpose == "finetune":
        for split in (["val", "test"] if include_test else ["val"]):
            path = revision / family / (split + ".parquet")
            expected = materialization["artifacts"][str(path.relative_to(revision))]["sha256"]
            frame = pq.read_table(checked(path, expected, sources), columns=columns).to_pandas()
            if split == "val":
                filename = family + "_val_finetuning_validation_rows.parquet"
                rows = pq.read_table(checked(protocol_root / filename, protocols["selector_sha256"][filename], sources)).to_pandas()
                id_column = "spec_id" if family == "nist" else "spec" if family == "canopus" else "qm9_id"
                allowed = set(zip(rows[id_column], rows.inchikey14))
                frame = frame[[pair in allowed for pair in zip(frame[id_column], frame.inchikey14)]].copy()
            frame["_split"] = split
            frames.append(frame)
    import pandas as pd
    all_rows = pd.concat(frames, ignore_index=True)
    if (all_rows.groupby("inchikey14")._split.nunique() > 1).any():
        raise ValueError("Molecular connectivity crosses splits")
    if purpose == "pretrain" and set(all_rows._split) - {"train", "val"}:
        raise ValueError("Downstream evaluation entered pretraining")
    if limit_per_split:
        all_rows = all_rows.groupby("_split", sort=True).head(limit_per_split)
    archive = None
    if family == "qm9s":
        metadata = json.loads((root / "sources/registries/qm9s.json").read_text())
        archive = zipfile.ZipFile(checked(cfg["qm9s_zip"], metadata["source_sha256"], sources))
    ms_paths = {p.stem: p for p in (root / "sources/canopus_raw").rglob("*.ms")} if family == "canopus" else {}
    output = expanded(output)
    output.mkdir(parents=True, exist_ok=False)
    conn = sqlite3.connect(output / "index.sqlite")
    conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY, smiles TEXT, group_key TEXT, split TEXT, payload TEXT)")
    counts, quality = {}, []
    pool = None
    quantum = None
    if family == "qm9s":
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        specs = {**model.get("generation", {}), **cfg.get("quantum_spectra", {})}
        tasks = ((str(expanded(cfg["qm9s_zip"])), row, specs, cfg.get("unstable_policy", "error"))
                 for row in all_rows.to_dict("records"))
        workers = cfg.get("preprocess_workers", 1)
        if workers > 1:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
            quantum = pool.map(quantum_record, tasks, chunksize=64)
        else:
            quantum = map(quantum_record, tasks)
    try:
        for number, row in enumerate(all_rows.to_dict("records")):
            inputs, conditions = {}, {}
            if family in {"nist", "canopus"}:
                if family == "nist":
                    mz, intensity = row["peak_mz"], row["peak_intensity"]
                else:
                    path = ms_paths[str(row["spec"])]
                    sources[str(path)] = sha256(path)
                    mz, intensity, row["precursor_mz"] = canopus_peaks(path)
                mz, intensity = np.asarray(mz), np.asarray(intensity)
                valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
                mz, intensity = mz[valid], intensity[valid]
                if not len(mz):
                    raise ValueError("Empty positive MS spectrum")
                # Preserve every valid peak, including duplicate m/z observations.
                c = condition_vector(row)
                inputs["ms"] = {"mz": mz.tolist(), "intensity": intensity.tolist(), "conditions": c.tolist()}
                conditions["ms"] = c.tolist()
            elif family == "qm9nmr":
                z = [Chem.GetPeriodicTable().GetAtomicNumber(s) for s in row["atom_symbols"]]
                inputs["geometry"] = {"atomic_numbers": z, "positions": np.stack(row["positions_angstrom"]).astype(np.float32).tolist()}
            else:
                inputs, reason = next(quantum)
                if reason:
                    quality.append({"qm9_id": int(row["qm9_id"]), "split": row["_split"], "reason": reason,
                                    "unavailable": ["ir", "raman"], "preserved": list(inputs)})
            record_id = f"{family}:{row.get('spec_id', row.get('spec', row.get('qm9_id', number)))}"
            payload = json.dumps({"inputs": inputs, "conditions": conditions}, allow_nan=False)
            conn.execute("INSERT INTO records VALUES (?,?,?,?,?)", (record_id, row["smiles"], row["inchikey14"], row["_split"], payload))
            counts[row["_split"]] = counts.get(row["_split"], 0) + 1
            if (number + 1) % 1000 == 0:
                conn.commit()
                print(json.dumps({"processed": number + 1, "total": len(all_rows), "counts": counts}), flush=True)
        conn.execute("CREATE INDEX records_split ON records(split)")
        conn.commit()
    finally:
        conn.close()
        if archive:
            archive.close()
        if pool:
            pool.shutdown(cancel_futures=True)
    provenance = {"format": "raw_records_v1", "purpose": purpose, "family": family, "counts": counts,
                  "config": cfg, "modalities": model["modalities"], "generation": model.get("generation", {}),
                  "sources": sources, "current_sha256": sha256(root / "CURRENT.json"),
                  "protocols_sha256": sha256(protocol_root / "protocols.json"), "limit_per_split": limit_per_split,
                  "included_test": bool(purpose == "finetune" and include_test),
                  "index_sha256": sha256(output / "index.sqlite"), "coordinates": "observed source geometry, includes hydrogens; no conformer synthesis",
                  "conditions": "precursor/1000,observed,nce/100,observed,eV/100,observed,4 adduct indicators,unknown adduct,orbitrap,tof,HCD,CID,negative"}
    if quality:
        (output / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
        provenance["quality_sha256"] = sha256(output / "quality.json")
    provenance["unavailable_vibrational_records"] = len(quality)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(counts))
    return provenance


class RecordDataset(Dataset):
    def __init__(self, index, split, modalities):
        self.root, self.modalities = expanded(index), modalities
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if "allowed_splits" in self.provenance and split not in self.provenance["allowed_splits"]:
            raise ValueError(f"Split not allowed by raw-record provenance: {split}")
        if sha256(self.root / "index.sqlite") != self.provenance["index_sha256"]:
            raise ValueError("Raw-record index hash mismatch")
        for name, spec in modalities.items():
            stored = self.provenance["modalities"].get(name)
            if stored is not None and stored != spec:
                raise ValueError(f"Indexed modality specification differs: {name}")
        conn = sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True)
        self.rows = conn.execute("SELECT id,smiles,group_key FROM records WHERE split=? ORDER BY id", (split,)).fetchall()
        conn.close()
        self.connection = None
        self.graph_connection = None
        self.graph_cache = self.provenance.get("graph_tensor_cache")
        if self.graph_cache is not None:
            if self.graph_cache.get("format") != "binary_graph_tensors_v1":
                raise ValueError("Unsupported graph tensor cache format")
            cache_path = Path(self.graph_cache["path"])
            self.graph_path = cache_path if cache_path.is_absolute() else self.root / cache_path
            if sha256(self.graph_path) != self.graph_cache["sha256"]:
                raise ValueError("Graph tensor cache hash mismatch")
            if "molecule" in modalities and self.graph_cache["max_atoms"] != modalities["molecule"].get("max_atoms", 256):
                raise ValueError("Graph tensor cache max_atoms differs from configured molecule")
        if not self.rows:
            raise ValueError(f"No records for split {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True)
        identifier, smiles, group = self.rows[index]
        payload = json.loads(self.connection.execute("SELECT payload FROM records WHERE id=?", (identifier,)).fetchone()[0])
        inputs = {}
        for name, raw in payload["inputs"].items():
            if name not in self.modalities:
                continue
            inputs[name] = {key: np.asarray(value, dtype=np.int64 if key == "atomic_numbers" else np.float32) for key, value in raw.items()}
            if name in {"geometry", "ms"}:
                n = len(raw["atomic_numbers" if name == "geometry" else "mz"])
                if name == "geometry" and n > self.modalities[name].get("max_atoms", 256):
                    raise ValueError("Geometry exceeds configured max_atoms; no silent truncation")
                if n == 0 or any(not np.isfinite(a).all() for a in inputs[name].values()):
                    raise ValueError("Empty/nonfinite modality input")
                if name == "geometry":
                    z = inputs[name]["atomic_numbers"]
                    if inputs[name]["positions"].shape != (n, 3) or (z < 1).any() or (z > 118).any():
                        raise ValueError("Invalid geometry elements or coordinate shape")
                inputs[name]["valid"] = np.ones(n, dtype=bool)
        if "molecule" in self.modalities:
            if self.graph_cache is not None:
                if self.graph_connection is None:
                    self.graph_connection = sqlite3.connect(f"file:{self.graph_path}?mode=ro", uri=True)
                graph = self.graph_connection.execute(
                    "SELECT inchikey14,num_atoms,tensors FROM graphs WHERE smiles=?", (smiles,)).fetchone()
                if graph is None or graph[0] != group:
                    raise ValueError("Missing/ambiguous authoritative graph identity")
                n = graph[1]
                if not 0 < n <= self.modalities["molecule"].get("max_atoms", 256):
                    raise ValueError("Invalid/oversized cached molecule; no silent truncation")
                with np.load(io.BytesIO(graph[2]), allow_pickle=False) as raw_graph:
                    molecule = {key: raw_graph[key] for key in ("atoms", "bonds", "distances", "valid")}
                if (molecule["atoms"].dtype != np.int64 or molecule["atoms"].shape != (n, 8) or
                        any(molecule[k].dtype != np.int64 or molecule[k].shape != (n, n)
                            for k in ("bonds", "distances")) or molecule["valid"].dtype != np.bool_ or
                        molecule["valid"].shape != (n,) or not molecule["valid"].all()):
                    raise ValueError("Invalid cached graph tensor shape/dtype")
                inputs["molecule"] = molecule
            else:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or not 0 < mol.GetNumAtoms() <= self.modalities["molecule"].get("max_atoms", 256):
                    raise ValueError("Invalid/oversized molecule")
                atoms, bonds, distances, valid = molecule_graph_tensors(smiles, max_atoms=mol.GetNumAtoms())
                inputs["molecule"] = dict(atoms=atoms, bonds=bonds, distances=distances, valid=valid)
        group_id = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") & ((1 << 63) - 1)
        return {"id": identifier, "group_id": group_id, "inputs": inputs,
                "conditions": {name: np.asarray(value, np.float32) for name, value in payload["conditions"].items()}}
