from __future__ import annotations

from collections import OrderedDict
import glob
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
import torch
from torch.utils.data import Dataset

from spect_vae.dual_jepa.graph_inputs import molecule_graph_tensors
from spect_vae.dual_jepa.preprocessing import SpectralInputConfig, prepare_spectral_input


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expanded(path):
    value = os.path.expandvars(str(path))
    if "$" in value:
        raise ValueError(f"Unresolved environment variable: {value}")
    return Path(value).expanduser().resolve()


def build_index(config, output, *, limit_per_split=0):
    """Join exact audited SMILES aliases to immutable row locators, never latent caches.

    Source iteration is sorted. Multiple observations are counted, with the first
    record retained per molecule/modality. SECS simulated observations have no
    acquisition-condition columns; no cross-dataset experimental pairing occurs.
    """
    output = expanded(output)
    output.mkdir(parents=True, exist_ok=False)
    root, manifest = expanded(config["source_root"]), expanded(config["manifest"])
    audit = json.loads((manifest / "audit.json").read_text())
    if config.get("purpose") == "pretrain":
        if audit.get("protocol") != "shared_pretraining_internal_monitor_v1" or audit.get("downstream_evaluation_rows") != 0:
            raise ValueError("Manifest is not the audited training/internal-monitor protocol")
        for filename in ["molecules.parquet", "aliases.parquet"]:
            if sha256(manifest / filename) != audit.get("sha256", {}).get(filename):
                raise ValueError(f"Audited manifest hash mismatch: {filename}")
    molecules = pq.read_table(manifest / "molecules.parquet").to_pandas()
    aliases = pq.read_table(manifest / "aliases.parquet", columns=["source_smiles", "molecule_id"]).to_pandas()
    protocol_hashes = {}
    if config.get("protocol_views"):
        if config.get("purpose") != "finetune":
            raise ValueError("Downstream selectors cannot be applied to pretraining")
        protocol_root = expanded(config["protocol_views"])
        protocols = json.loads((protocol_root / "protocols.json").read_text())
        spec = protocols["finetuning"]["secs_train"]
        if sha256(manifest / "molecules.parquet") != spec["source_sha256"]:
            raise ValueError("Fine-tuning selector does not match original molecule manifest")
        selected = []
        for split, filename in [("train", spec["selector"]), ("val", "secs_val_finetuning_validation_rows.parquet")]:
            path = protocol_root / filename
            selector = pq.read_table(path).to_pandas()
            original = molecules.iloc[selector.source_row.to_numpy()]
            if original.molecule_id.tolist() != selector.molecule_id.tolist() or not (original.split == split).all():
                raise ValueError("Selector source rows or split do not match manifest")
            selected.append(original)
            protocol_hashes[filename] = sha256(path)
        import pandas as pd
        molecules = pd.concat([*selected, molecules[molecules.split == "test"]], ignore_index=True)
        protocol_hashes["protocols.json"] = sha256(protocol_root / "protocols.json")
    if config.get("purpose") == "pretrain" and manifest.name != "secs_pretrain_manifest":
        raise ValueError("Pretraining requires the dedicated clean train/internal-monitor manifest")
    if config.get("purpose") not in {"pretrain", "finetune"}:
        raise ValueError("Declare data purpose: pretrain or finetune")
    alias_map = dict(zip(aliases.source_smiles, aliases.molecule_id))
    records = {str(r.molecule_id): (str(r.canonical_smiles), str(r.split), str(r.inchikey14))
               for r in molecules.itertuples() if str(r.split) in {"train", "val", "test"}}
    if config["purpose"] == "pretrain" and any(v[1] == "test" for v in records.values()):
        raise ValueError("Pretraining manifest must not contain test molecules")
    groups = {}
    for _, split, key in records.values():
        if key in groups and groups[key] != split:
            raise ValueError(f"Molecular connectivity crosses splits: {key}")
        groups[key] = split
    conn = sqlite3.connect(output / "index.sqlite")
    conn.executescript("""
        CREATE TABLE molecules (id TEXT PRIMARY KEY, smiles TEXT, split TEXT, group_key TEXT);
        CREATE TABLE observations (id TEXT, modality TEXT, source INTEGER, row_group INTEGER,
                                   row_offset INTEGER, duplicates INTEGER DEFAULT 0,
                                   PRIMARY KEY(id,modality));
        CREATE TABLE sources (number INTEGER PRIMARY KEY, path TEXT, size INTEGER, mtime_ns INTEGER, sha256 TEXT);
    """)
    seen, split_counts, provenance = set(), {}, []
    for source in config["sources"]:
        files = sorted(set(f for pattern in source["patterns"] for f in glob.glob(str(root / pattern))))
        if not files:
            raise FileNotFoundError(source["patterns"])
        for file in files:
            path = Path(file)
            parquet = pq.ParquetFile(path)
            columns = source["columns"]
            if not set(columns.values()).issubset(parquet.schema_arrow.names):
                raise ValueError(f"Missing columns in {path}")
            number = len(provenance)
            stat = path.stat()
            digest = sha256(path)
            conn.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (number, str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns, digest))
            provenance.append({"file": str(path.relative_to(root)), "sha256": digest, "columns": columns})
            for rg in range(parquet.num_row_groups):
                smiles_rows = parquet.read_row_group(rg, columns=["smiles"]).column("smiles").to_pylist()
                inserts = []
                for offset, smiles in enumerate(smiles_rows):
                    mol_id = alias_map.get(str(smiles))
                    if mol_id not in records:
                        continue
                    canonical, split, key = records[mol_id]
                    if mol_id not in seen:
                        if limit_per_split and split_counts.get(split, 0) >= limit_per_split:
                            continue
                        conn.execute("INSERT INTO molecules VALUES (?,?,?,?)", (mol_id, canonical, split, key))
                        seen.add(mol_id)
                        split_counts[split] = split_counts.get(split, 0) + 1
                    for modality in columns:
                        inserts.append((mol_id, modality, number, rg, offset))
                conn.executemany("""INSERT INTO observations(id,modality,source,row_group,row_offset)
                    VALUES (?,?,?,?,?) ON CONFLICT(id,modality) DO UPDATE SET duplicates=duplicates+1""", inserts)
            conn.commit()
            print(json.dumps({"indexed": str(path.relative_to(root)), "molecules": split_counts}), flush=True)
    conn.execute("CREATE INDEX molecules_split ON molecules(split)")
    coverage = conn.execute("SELECT modality,count(*),sum(duplicates) FROM observations GROUP BY modality").fetchall()
    conn.close()
    report = {"format": "dual_jepa_index_v1", "purpose": config["purpose"], "source_root": str(root),
              "manifest": str(manifest), "manifest_sha256": {name: sha256(manifest / name)
              for name in ["molecules.parquet", "aliases.parquet", "audit.json"]},
              "selection": "first_sorted_source_record_per_molecule_modality", "sources": provenance,
              "counts": split_counts, "coverage": coverage, "limit_per_split": limit_per_split,
              "protocol_selector_sha256": protocol_hashes,
              "index_sha256": sha256(output / "index.sqlite")}
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


class JointDataset(Dataset):
    def __new__(cls, index, split, modalities, **kwargs):
        root = expanded(index)
        provenance = json.loads((root / "provenance.json").read_text())
        if provenance.get("format") == "dual_jepa_unimol_records_v1":
            from .unimol_data import UniMolRecordDataset
            return UniMolRecordDataset(index, split, modalities)
        if provenance.get("format") == "dual_jepa_unimol_secs_paired_v1":
            from .unimol_secs import UniMolSecsPairedDataset
            return UniMolSecsPairedDataset(index, split, modalities, **kwargs)
        if provenance.get("format") == "dual_jepa_mixture_v1":
            from .mixture import MixedDataset
            return MixedDataset(index, split, modalities)
        if provenance.get("format") == "raw_records_v1":
            from .records import RecordDataset
            return RecordDataset(index, split, modalities)
        if provenance.get("format") == "dual_jepa_secs_paired_v1":
            from .secs_paired import SecsPairedDataset
            return SecsPairedDataset(index, split, modalities, **kwargs)
        return super().__new__(cls)

    def __init__(self, index, split, modalities, *, source_root=None, row_group_cache=3):
        self.root, self.split, self.modalities = expanded(index), split, modalities
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if sha256(self.root / "index.sqlite") != self.provenance["index_sha256"]:
            raise ValueError("Index hash mismatch")
        self.source_root = expanded(source_root or self.provenance["source_root"])
        conn = sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True)
        self.rows = conn.execute("SELECT id,smiles,group_key FROM molecules WHERE split=? ORDER BY id", (split,)).fetchall()
        if not self.rows:
            raise ValueError(f"No records for split {split}")
        self.sources = {r[0]: r[1:] for r in conn.execute("SELECT number,path,size,mtime_ns,sha256 FROM sources")}
        conn.close()
        self.cache_size, self.cache, self.connection = row_group_cache, OrderedDict(), None
        for path, size, mtime, _ in self.sources.values():
            stat = (self.source_root / path).stat()
            if stat.st_size != size or stat.st_mtime_ns != mtime:
                raise ValueError(f"Source changed since indexing: {path}; rebuild or verify a new index")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True)
        mol_id, smiles, group = self.rows[index]
        inputs = {}
        if "molecule" in self.modalities:
            mol = Chem.MolFromSmiles(smiles)
            limit = self.modalities["molecule"].get("max_atoms", 256)
            if mol is None or not 0 < mol.GetNumAtoms() <= limit:
                raise ValueError(f"Invalid/oversized graph {mol_id}; do not silently truncate")
            atoms, bonds, distances, valid = molecule_graph_tensors(smiles, max_atoms=mol.GetNumAtoms())
            inputs["molecule"] = dict(atoms=atoms, bonds=bonds, distances=distances, valid=valid)
        for name, source, rg, offset in self.connection.execute(
                "SELECT modality,source,row_group,row_offset FROM observations WHERE id=?", (mol_id,)):
            if name not in self.modalities:
                continue
            key = (source, rg, name)
            if key not in self.cache:
                column = self.provenance["sources"][source]["columns"][name]
                file = self.source_root / self.sources[source][0]
                self.cache[key] = pq.ParquetFile(file).read_row_group(rg, columns=[column]).column(column)
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            value = self.cache[key][offset].as_py()
            if value is None or len(value) == 0:
                continue
            spec = self.modalities[name]
            settings = dict(spec["input"], normalization="none", augment=False)
            config = SpectralInputConfig.from_mapping(name, settings)
            values = prepare_spectral_input(value, config, training=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite raw spectrum {mol_id}/{name}")
            inputs[name] = {"values": values}
        group_id = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") & ((1 << 63) - 1)
        return {"id": mol_id, "group_id": group_id, "inputs": inputs}


class JointCollator:
    def __init__(self, names):
        self.names = tuple(names)

    def __call__(self, rows):
        available = torch.tensor([[name in row["inputs"] for name in self.names] for row in rows], dtype=torch.bool)
        inputs = {}
        for name in self.names:
            selected = [r["inputs"][name] for r in rows if name in r["inputs"]]
            if not selected:
                continue
            if name == "molecule":
                n = max(len(item["valid"]) for item in selected)
                inputs[name] = {}
                for key in selected[0]:
                    padded = []
                    for item in selected:
                        a = item[key]
                        padding = ((0, n - len(a)),) if key in {"valid", "tokens"} else (
                            (0, n - len(a)), (0, n - len(a)) if key in {"bonds", "distances"} else (0, 0))
                        padded.append(np.pad(a, padding))
                    inputs[name][key] = torch.from_numpy(np.stack(padded))
            elif name in {"geometry", "ms"}:
                n = max(len(item["valid"]) for item in selected)
                inputs[name] = {}
                for key in selected[0]:
                    arrays = []
                    for item in selected:
                        a = np.asarray(item[key])
                        if key != "conditions":
                            a = np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1))
                        arrays.append(a)
                    inputs[name][key] = torch.from_numpy(np.stack(arrays))
            else:
                inputs[name] = {"values": torch.from_numpy(np.stack([s["values"] for s in selected]))}
        from .extensions import CONDITION_DIM
        conditions = {name: torch.from_numpy(np.stack([r.get("conditions", {}).get(name, np.zeros(CONDITION_DIM, dtype=np.float32)) for r in rows])) for name in self.names if name == "ms"}
        batch = {"sources": [r.get("source", "single") for r in rows], "conditions": conditions, "ids": [r["id"] for r in rows], "group_ids": torch.tensor([r["group_id"] for r in rows]),
                 "available": available, "inputs": inputs}
        if any("ms_condition" in row for row in rows):
            batch["ms_condition_ids"] = torch.tensor(
                [row.get("ms_condition", {}).get("index", -1) for row in rows], dtype=torch.long)
        return batch


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value
