"""Audited, complete SECS pairs with one condition-specific MS observation.

The immutable index keeps source row locators, not spectra or model latents.
Existing four-spectrum selections and molecular split assignments are preserved.
Only allowed train/internal-monitor records are inspected for spectral quality.
"""
from collections import Counter, OrderedDict
import glob
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem
from torch.utils.data import Dataset

from .data import expanded, sha256
from .extensions import CONDITION_DIM
from .graph_inputs import molecule_graph_tensors
from .preprocessing import SpectralInputConfig, prepare_spectral_input


FORMAT = "dual_jepa_secs_paired_v1"
SPECTRA = ("ir", "h_nmr", "c_nmr", "hsqc")
MODALITIES = {"molecule", "ms", *SPECTRA}
MS_CONDITIONS = tuple(
    {"name": f"msms_{polarity}_{energy}ev", "index": index,
     "polarity": polarity, "energy_ev": energy,
     "adduct": "[M+H]+" if polarity == "positive" else None}
    for index, (polarity, energy) in enumerate(
        (p, e) for p in ("positive", "negative") for e in (10, 20, 40)))
MS_COLUMNS = tuple(c["name"] for c in MS_CONDITIONS)
F32_MAX = np.finfo(np.float32).max


def ms_condition_vector(condition):
    """Encode only source-declared energy, polarity and positive proton adduct.

    Precursor, NCE, instrument and fragmentation mode remain unknown. In
    particular the simulated eV value is never substituted for NCE.
    """
    vector = np.zeros(CONDITION_DIM, np.float32)
    vector[4:6] = float(condition["energy_ev"]) / 100., 1.
    vector[6] = condition["adduct"] == "[M+H]+"
    vector[10] = condition["adduct"] is None
    vector[15] = condition["polarity"] == "negative"
    return vector


def condition_index(molecule_id, seed, epoch=0):
    base = int.from_bytes(hashlib.sha256(
        f"secs_ms_cycle_v1\0{seed}\0{molecule_id}".encode()).digest()[:8], "big") % 6
    return (base + epoch) % 6


def _row_totals(values, offsets):
    cumulative = np.empty(len(values) + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(values, dtype=np.int64, out=cumulative[1:])
    return cumulative[offsets[1:]] - cumulative[offsets[:-1]]


def _vector_value_quality(value, spec):
    if value is None:
        return "missing"
    try:
        values = np.asarray(value)
        valid = values.ndim == 1 and np.issubdtype(values.dtype, np.number)
        finite = np.isfinite(values).all() and not (np.abs(values) > F32_MAX).any() if valid else False
    except (TypeError, ValueError):
        return "invalid_numeric_type"
    settings = spec["input"]
    start, end = int(settings.get("crop_start", 0)), int(settings.get("crop_end", 0))
    expected = int(settings["input_length"])
    if not valid:
        return "invalid_vector_type"
    source_length = int(spec.get("source_length", expected + start))
    if len(values) != source_length or not (end - start == expected if end else len(values) - start == expected):
        return "invalid_length"
    return "" if finite else "nonfinite_or_float32_overflow"


def vector_quality(array, spec):
    """Arrow row-group quality checks; never convert H-NMR to Python floats.

    Return one reason per row and a zero-signal mask. Check the entire source
    vector before cropping, because preprocessing historically repairs NaN/Inf.
    Explicit, well-formed zero vectors remain available observations.
    """
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if not (pa.types.is_list(array.type) or pa.types.is_large_list(array.type)):
        return ["invalid_vector_type"] * len(array), np.zeros(len(array), bool)
    offsets = array.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if not (pa.types.is_floating(array.values.type) or pa.types.is_integer(array.values.type)):
        return ["invalid_numeric_type"] * len(array), np.zeros(len(array), bool)
    values = array.values.to_numpy(zero_copy_only=False)
    lengths = np.diff(offsets)
    null = array.is_null().to_numpy(zero_copy_only=False)
    bad = ~np.isfinite(values) | (np.abs(values) > F32_MAX)
    bad_counts = _row_totals(bad, offsets)
    settings = spec["input"]
    start, end = int(settings.get("crop_start", 0)), int(settings.get("crop_end", 0))
    expected = int(settings["input_length"])
    source_length = int(spec.get("source_length", expected + start))
    shape_valid = (lengths == source_length) & ((end - start == expected) if end else lengths - start == expected)
    cumulative = np.empty(len(values) + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(values != 0, dtype=np.int64, out=cumulative[1:])
    starts = np.minimum(offsets[:-1] + start, offsets[1:])
    ends = np.minimum(offsets[:-1] + end, offsets[1:]) if end else offsets[1:]
    nonzero = cumulative[ends] - cumulative[starts]
    reasons = ["missing" if null[i] else "invalid_length" if not shape_valid[i]
               else "nonfinite_or_float32_overflow" if bad_counts[i] else ""
               for i in range(len(array))]
    return reasons, (nonzero == 0) & ~null & shape_valid & (bad_counts == 0)


def hsqc_quality(peaks):
    if peaks is None:
        return "missing", False
    if not isinstance(peaks, (list, tuple)):
        return "invalid_peak_type", False
    # A successful observation without C-H correlations is a real zero matrix.
    if not peaks:
        return "", True
    for peak in peaks:
        try:
            values = [float(peak[key]) for key in (
                "1H_centroid", "1H_min", "1H_max", "13C_centroid", "13C_min", "13C_max", "nH")]
        except (KeyError, TypeError, ValueError):
            return "missing_or_invalid_peak_field", False
        if not np.isfinite(values).all() or max(map(abs, values)) > F32_MAX:
            return "nonfinite_or_float32_overflow", False
        h, hmin, hmax, c, cmin, cmax, intensity = values
        if not hmin <= h <= hmax or not cmin <= c <= cmax or intensity <= 0:
            return "invalid_peak_bounds_or_intensity", False
        if not -2. <= h <= 10. or not 0. <= c <= 300.:
            return "centroid_outside_physical_axis", False
    return "", False


def ms_quality(value):
    if value is None:
        return "missing", False
    try:
        peaks = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return "invalid_peak_type", False
    if peaks.size == 0:
        # Distinguish an explicit no-peak observation from a missing value.
        # The current peak encoder requires a nonempty sequence; do not invent one.
        return "empty_observation_no_encoder_context", True
    if peaks.ndim != 2 or peaks.shape[1] != 2:
        return "invalid_peak_pair_shape", False
    if not np.isfinite(peaks).all() or (np.abs(peaks) > F32_MAX).any():
        return "nonfinite_or_float32_overflow", False
    if (peaks[:, 0] <= 0).any() or (peaks[:, 1] < 0).any():
        return "nonpositive_mz_or_negative_intensity", False
    return "", bool(not np.any(peaks[:, 1]))


def _protected(config, clean_root, current):
    revision = clean_root / current["active_data_revision"]
    files = sorted((revision / "provenance/exclusion_v4").glob("*_protected_rows.parquet"))
    overlay = current.get("canopus_pretraining_override", {})
    if overlay:
        files.append(clean_root / overlay["additional_protected_keys"])
    for overlay in current.get("required_safety_overlays", []):
        path = clean_root / overlay["audit_report"]
        if sha256(path) != overlay["audit_report_sha256"]:
            raise ValueError("Safety-overlay audit hash mismatch")
        if overlay.get("other_v4_pretraining_sources_affected") is not False:
            raise ValueError("Unresolved safety overlay for SECS")
    extra = config.get("extra_protected_manifest", [])
    if isinstance(extra, (str, Path)):
        extra = [extra]
    extras = [expanded(path) for path in extra]
    protected, extra_keys, hashes = set(), set(), {}
    for path in [*files, *extras]:
        digest = sha256(path)
        hashes[str(path)] = digest
        schema = pq.ParquetFile(path).schema_arrow.names
        field = next((name for name in ("audit_key", "inchikey14", "group_key") if name in schema), None)
        if field is None:
            raise ValueError(f"Protected manifest lacks molecular identity: {path}")
        keys = {str(k) for k in pq.read_table(path, columns=[field])[field].to_pylist() if k}
        protected.update(keys)
        if path in extras:
            extra_keys.update(keys)
    if not files or not protected:
        raise ValueError("No audited downstream protected identity union")
    return protected, extra_keys, hashes


def build_secs_paired(config, output, *, limit_per_split=0):
    """Build a new complete-pair index using the immutable four-spectrum index."""
    cfg = config["data"]
    specs = config["model"]["modalities"]
    if cfg.get("purpose") != "pretrain" or cfg.get("family") != "secs_paired":
        raise ValueError("SECS paired index requires the strict pretraining protocol")
    if set(specs) != MODALITIES:
        raise ValueError("SECS paired pretraining requires exactly molecule/MS/IR/H/C/HSQC")
    for name in SPECTRA:
        if specs[name]["input"].get("crop_end") and "source_length" not in specs[name]:
            raise ValueError(f"Declare exact native source_length before cropping {name}")
    if type(limit_per_split) is not int or limit_per_split < 0:
        raise ValueError("Invalid bounded-index limit")
    clean_root, source_root, base_root = map(expanded, (
        cfg["clean_root"], cfg["source_root"], cfg["base_index"]))
    current = json.loads((clean_root / "CURRENT.json").read_text())
    verification = clean_root / current["active_data_revision"] / "provenance/verification.json"
    if sha256(verification) != current["verification_sha256"]:
        raise ValueError("Active clean-data verification hash mismatch")
    protected, extra_keys, protected_hashes = _protected(cfg, clean_root, current)
    base = json.loads((base_root / "provenance.json").read_text())
    if (base.get("format") != "dual_jepa_index_v1" or base.get("purpose") != "pretrain"
            or base.get("limit_per_split", 0)):
        raise ValueError("Expected the full audited SECS train/internal-monitor index")
    if sha256(base_root / "index.sqlite") != base["index_sha256"]:
        raise ValueError("Base SECS index hash mismatch")
    manifest = expanded(base["manifest"])
    audit = json.loads((manifest / "audit.json").read_text())
    if (manifest.name != "secs_pretrain_manifest"
            or audit.get("protocol") != "shared_pretraining_internal_monitor_v1"
            or audit.get("downstream_evaluation_rows") != 0):
        raise ValueError("Expected the dedicated audited pretraining manifest")
    for filename in ("molecules.parquet", "aliases.parquet", "audit.json"):
        if sha256(manifest / filename) != base["manifest_sha256"][filename]:
            raise ValueError(f"Base manifest changed: {filename}")

    output = expanded(output)
    output.mkdir(parents=True, exist_ok=False)
    conn = sqlite3.connect(output / "index.sqlite")
    original = sqlite3.connect(f"file:{base_root / 'index.sqlite'}?mode=ro", uri=True)
    conn.executescript("""
        CREATE TABLE molecules (id TEXT PRIMARY KEY, smiles TEXT, split TEXT, group_key TEXT);
        CREATE TABLE observations (id TEXT, modality TEXT, source INTEGER, row_group INTEGER,
            row_offset INTEGER, duplicates INTEGER, PRIMARY KEY(id,modality));
        CREATE TABLE ms_observations (id TEXT PRIMARY KEY, source INTEGER, row_group INTEGER,
            row_offset INTEGER, duplicates INTEGER DEFAULT 0);
        CREATE TABLE sources (number INTEGER PRIMARY KEY, path TEXT, size INTEGER, mtime_ns INTEGER, sha256 TEXT);
        CREATE TABLE quality (id TEXT PRIMARY KEY, split TEXT, retained INTEGER, reasons TEXT, zero_signal TEXT);
    """)
    masks = {}
    for identifier, name in original.execute("SELECT id,modality FROM observations"):
        if name in SPECTRA:
            masks[identifier] = masks.get(identifier, 0) | (1 << SPECTRA.index(name))
    candidates, quality, reasons, zeros = {}, [], {}, {}
    original_counts, candidate_counts, exclusions = Counter(), Counter(), Counter()
    groups = {}
    for identifier, smiles, split, key in original.execute("SELECT id,smiles,split,group_key FROM molecules ORDER BY id"):
        original_counts[split] += 1
        if split not in {"train", "val"}:
            raise ValueError("Downstream evaluation split in base index")
        if key in protected and key not in extra_keys:
            raise ValueError("Previously protected evaluation molecule in base SECS index")
        if key in groups and groups[key] != split:
            raise ValueError("Base molecular connectivity crosses train/internal-monitor")
        groups[key] = split
        reason = "extra_protected_identity" if key in extra_keys else (
            "missing_four_spectrum_locator" if masks.get(identifier) != 15 else "")
        if reason:
            exclusions[reason] += 1
            quality.append((identifier, split, 0, json.dumps([reason]), "[]"))
            continue
        if limit_per_split and candidate_counts[split] >= limit_per_split:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not 0 < mol.GetNumAtoms() <= specs["molecule"].get("max_atoms", 256):
            exclusions["invalid_or_oversized_molecule"] += 1
            quality.append((identifier, split, 0, '["invalid_or_oversized_molecule"]', "[]"))
            continue
        candidates[identifier] = (split, key)
        candidate_counts[split] += 1
        conn.execute("INSERT INTO molecules VALUES (?,?,?,?)", (identifier, smiles, split, key))
    del masks, groups
    conn.executemany("INSERT INTO quality VALUES (?,?,?,?,?)", quality)
    source_info = []
    print(json.dumps({"phase": "verify_immutable_four_spectrum_sources",
                      "counts": dict(candidate_counts)}), flush=True)
    for number, path, size, mtime, digest in original.execute("SELECT number,path,size,mtime_ns,sha256 FROM sources ORDER BY number"):
        file = source_root / path
        stat = file.stat()
        if stat.st_size != size or stat.st_mtime_ns != mtime or sha256(file) != digest:
            raise ValueError(f"Immutable four-spectrum source changed: {file}")
        conn.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (number, path, size, mtime, digest))
        source_info.append({"number": number, "file": path, "sha256": digest,
                            "columns": base["sources"][number]["columns"]})
    inserts = []
    for record in original.execute("SELECT id,modality,source,row_group,row_offset,duplicates FROM observations"):
        if record[0] in candidates and record[1] in SPECTRA:
            inserts.append(record)
            if len(inserts) >= 4096:
                conn.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?)", inserts)
                inserts.clear()
    conn.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?)", inserts)
    conn.executescript("CREATE INDEX observations_source ON observations(source,row_group,row_offset);"
                       "CREATE INDEX molecules_split ON molecules(split);")
    conn.commit()
    print(json.dumps({"phase": "complete_locator_candidates", "counts": dict(candidate_counts),
                      "protected_keys": len(protected), "exclusions": dict(exclusions)}), flush=True)

    def reject(identifier, reason):
        reasons.setdefault(identifier, set()).add(reason)

    def mark_zero(identifier, name):
        zeros.setdefault(identifier, set()).add(name)

    # QA selected source rows only, grouped for sequential I/O. Vector arrays
    # stay Arrow/NumPy; a 10k-point H-NMR row never becomes 10k Python objects.
    for source in source_info:
        number = source["number"]
        rgs = [row[0] for row in conn.execute(
            "SELECT DISTINCT row_group FROM observations WHERE source=?", (number,))]
        if not rgs:
            continue
        parquet = pq.ParquetFile(source_root / source["file"])
        for rg in rgs:
            locators = conn.execute("SELECT id,modality,row_offset FROM observations WHERE source=? AND row_group=?",
                                    (number, rg)).fetchall()
            names = sorted({r[1] for r in locators})
            table = parquet.read_row_group(rg, columns=[source["columns"][n] for n in names])
            for name in names:
                records = [(identifier, offset) for identifier, modality, offset in locators if modality == name]
                column = table[source["columns"][name]].take([offset for _, offset in records])
                if name == "hsqc":
                    assessments = [hsqc_quality(value) for value in column.to_pylist()]
                else:
                    codes, zero = vector_quality(column, specs[name])
                    assessments = zip(codes, zero)
                for (identifier, _), (code, zero) in zip(records, assessments):
                    if code:
                        reject(identifier, f"{name}:{code}")
                    if zero:
                        mark_zero(identifier, name)
        print(json.dumps({"phase": "four_spectrum_quality", "file": source["file"],
                          "rejected_molecules_so_far": len(reasons)}), flush=True)

    aliases = pq.read_table(manifest / "aliases.parquet", columns=["source_smiles", "molecule_id"])
    alias_map = {smiles: identifier for smiles, identifier in zip(
        aliases["source_smiles"].to_pylist(), aliases["molecule_id"].to_pylist()) if identifier in candidates}
    patterns = cfg.get("raw_ms_patterns", ["spectral-dataset/spectral-data-790k/*.parquet"])
    files = sorted({Path(path) for pattern in patterns for path in glob.glob(str(source_root / pattern))})
    if not files:
        raise FileNotFoundError("No raw SECS MS parquet files")
    ms_seen = set()
    for file in files:
        parquet = pq.ParquetFile(file)
        if not {"smiles", *MS_COLUMNS}.issubset(parquet.schema_arrow.names):
            raise ValueError(f"Missing raw MS condition columns: {file}")
        digest, stat = sha256(file), file.stat()
        number = len(source_info)
        relative = str(file.relative_to(source_root))
        conn.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (number, relative, stat.st_size, stat.st_mtime_ns, digest))
        source_info.append({"number": number, "file": relative, "sha256": digest,
                            "columns": {"ms": list(MS_COLUMNS)}})
        for rg in range(parquet.num_row_groups):
            smiles = parquet.read_row_group(rg, columns=["smiles"])["smiles"].to_pylist()
            selected = []
            for offset, raw_smiles in enumerate(smiles):
                identifier = alias_map.get(raw_smiles)
                if identifier is None:
                    continue
                if identifier in ms_seen:
                    conn.execute("UPDATE ms_observations SET duplicates=duplicates+1 WHERE id=?", (identifier,))
                    continue
                # Select the first source record, even if its QA later fails.
                # Never silently substitute an easier alternate observation.
                ms_seen.add(identifier)
                conn.execute("INSERT INTO ms_observations VALUES (?,?,?,?,0)", (identifier, number, rg, offset))
                selected.append((identifier, offset))
            if selected:
                table = parquet.read_row_group(rg, columns=list(MS_COLUMNS)).take([offset for _, offset in selected])
                for column in MS_COLUMNS:
                    for (identifier, _), value in zip(selected, table[column].to_pylist()):
                        code, zero = ms_quality(value)
                        if code:
                            reject(identifier, f"{column}:{code}")
                        if zero:
                            mark_zero(identifier, column)
        conn.commit()
        print(json.dumps({"phase": "six_condition_ms_quality", "file": relative,
                          "matched_molecules": len(ms_seen), "rejected_molecules_so_far": len(reasons)}), flush=True)
    for identifier in candidates.keys() - ms_seen:
        reject(identifier, "missing_raw_ms_locator")
    counts, zero_counts, reason_counts = Counter(), Counter(), Counter()
    rows = []
    for identifier, (split, _) in candidates.items():
        bad = sorted(reasons.get(identifier, set()))
        zero = sorted(zeros.get(identifier, set()))
        retained = not bad
        if retained:
            counts[split] += 1
            zero_counts.update(zero)
        reason_counts.update(bad)
        rows.append((identifier, split, int(retained), json.dumps(bad), json.dumps(zero)))
        if len(rows) >= 4096:
            conn.executemany("INSERT INTO quality VALUES (?,?,?,?,?)", rows)
            rows.clear()
    conn.executemany("INSERT INTO quality VALUES (?,?,?,?,?)", rows)
    conn.executescript("DELETE FROM observations WHERE id IN (SELECT id FROM quality WHERE retained=0);"
                       "DELETE FROM ms_observations WHERE id IN (SELECT id FROM quality WHERE retained=0);"
                       "DELETE FROM molecules WHERE id IN (SELECT id FROM quality WHERE retained=0);")
    conn.commit()
    quality_schema = pa.schema([("molecule_id", pa.string()), ("split", pa.string()),
                                ("retained", pa.bool_()), ("reasons", pa.list_(pa.string())),
                                ("zero_signal_modalities", pa.list_(pa.string()))])
    with pq.ParquetWriter(output / "quality_molecules.parquet", quality_schema, compression="zstd") as writer, \
            pq.ParquetWriter(output / "rejected_molecules.parquet", quality_schema, compression="zstd") as rejected_writer:
        cursor = conn.execute("SELECT * FROM quality ORDER BY id")
        while records := cursor.fetchmany(4096):
            table = pa.Table.from_pylist([
                {"molecule_id": identifier, "split": split, "retained": bool(retained),
                 "reasons": json.loads(bad), "zero_signal_modalities": json.loads(zero)}
                for identifier, split, retained, bad, zero in records], schema=quality_schema)
            writer.write_table(table)
            rejected_writer.write_table(table.filter(pc.invert(table["retained"])))
    conn.close()
    original.close()
    protocol = cfg.get("extra_protocol_provenance")
    protocol_hash = {str(expanded(protocol)): sha256(expanded(protocol))} if protocol else {}
    provenance = {
        "format": FORMAT, "purpose": "pretrain", "family": "secs_paired", "counts": dict(counts),
        "original_counts": dict(original_counts), "complete_locator_candidates": dict(candidate_counts),
        "modalities": specs, "source_root": str(source_root), "sources": source_info,
        "base_index": str(base_root), "base_index_sha256": base["index_sha256"],
        "base_provenance_sha256": sha256(base_root / "provenance.json"),
        "manifest": str(manifest), "manifest_sha256": base["manifest_sha256"],
        "current_sha256": sha256(clean_root / "CURRENT.json"), "protected_keys": len(protected),
        "protected_sources_sha256": protected_hashes, "protected_overlap": 0,
        "extra_protocol_sha256": protocol_hash, "extra_protected_keys": len(extra_keys),
        "exclusion_counts": dict(exclusions), "quality_reason_counts": dict(reason_counts),
        "zero_signal_retained_counts": dict(zero_counts), "limit_per_split": limit_per_split,
        "ms_conditions": list(MS_CONDITIONS), "ms_selection_seed": int(cfg.get("ms_selection_seed", 42)),
        "ms_selection": "sha256(seed,molecule_id)%6 + train_epoch modulo6; monitor fixed base",
        "ms_sampling_version": "secs_ms_cycle_v1", "pairing": "existing audited full molecule ID; first sorted source row",
        "conditions": "Only eV/polarity and source-declared positive [M+H]+; negative adduct/precursor/NCE/instrument/fragmentation unknown",
        "quality_policy": "Validate raw finite/float32 range/length/peak geometry before preprocessing; retain explicit valid zero signals; no numeric repairs",
        "builder_sha256": sha256(Path(__file__)),
        "quality_sha256": sha256(output / "quality_molecules.parquet"),
        "rejected_sha256": sha256(output / "rejected_molecules.parquet"),
        "index_sha256": sha256(output / "index.sqlite")}
    if not counts.get("train") or not counts.get("val"):
        raise ValueError("No complete quality-certified train/internal-monitor records remain")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"phase": "completed", "counts": dict(counts), "quality_reasons": dict(reason_counts),
                      "retained_zero_signals": dict(zero_counts)}), flush=True)
    return provenance


class SecsPairedDataset(Dataset):
    def __init__(self, index, split, modalities, *, source_root=None, row_group_cache=3):
        self.root, self.split, self.modalities = expanded(index), split, modalities
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if self.provenance.get("format") != FORMAT or split not in {"train", "val"}:
            raise ValueError("Not a SECS paired pretraining train/internal-monitor index")
        carbon_revision = self.provenance.get('carbon_revision')
        binary_carbon = self.provenance.get('modalities', {}).get('c_nmr', {}).get('representation') == 'secs_shift_binary512_v1'
        if binary_carbon:
            if (not carbon_revision or carbon_revision.get('status') != 'certified'
                    or carbon_revision.get('representation') != 'secs_shift_binary512_v1'):
                raise ValueError('Binary carbon pretraining index is not certified')
            canonical = expanded(carbon_revision['canonical_provenance'])
            if sha256(canonical) != carbon_revision['canonical_provenance_sha256']:
                raise ValueError('Binary carbon canonical provenance changed')
            if json.loads(canonical.read_text()).get('status') != 'certified':
                raise ValueError('Binary carbon canonical inputs are still pending checks')
        if sha256(self.root / "index.sqlite") != self.provenance["index_sha256"]:
            raise ValueError("SECS paired index hash mismatch")
        for name, spec in modalities.items():
            if self.provenance["modalities"].get(name) != spec:
                raise ValueError(f"SECS paired preprocessing differs: {name}")
        self.source_root = expanded(source_root or self.provenance["source_root"])
        with sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True) as conn:
            self.rows = conn.execute("SELECT id,smiles,group_key FROM molecules WHERE split=? ORDER BY id", (split,)).fetchall()
            self.sources = {r[0]: r[1:] for r in conn.execute("SELECT number,path,size,mtime_ns,sha256 FROM sources")}
        if not self.rows:
            raise ValueError(f"No SECS paired records for {split}")
        for path, size, mtime, _ in self.sources.values():
            stat = (self.source_root / path).stat()
            if stat.st_size != size or stat.st_mtime_ns != mtime:
                raise ValueError(f"Immutable SECS source changed: {path}")
        self.columns = {source["number"]: source["columns"] for source in self.provenance["sources"]}
        self.seed, self.epoch = self.provenance["ms_selection_seed"], 0
        if type(row_group_cache) is not int or row_group_cache < 1:
            raise ValueError("A positive row-group cache size is required")
        self.cache_size, self.cache, self.connection = row_group_cache, OrderedDict(), None
        self.connection_pid = None

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Invalid MS-condition epoch")
        self.epoch = epoch if self.split == "train" else 0

    def _value(self, source, rg, offset, column):
        key = (source, rg, column)
        if key not in self.cache:
            file = self.source_root / self.sources[source][0]
            self.cache[key] = pq.ParquetFile(file).read_row_group(rg, columns=[column])[column]
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        value = self.cache[key][offset]
        # Avoid constructing 10,000 Python float objects for every H-NMR read.
        if (pa.types.is_list(value.type) or pa.types.is_large_list(value.type)) and \
                (pa.types.is_floating(value.type.value_type) or pa.types.is_integer(value.type.value_type)):
            return value.values.to_numpy(zero_copy_only=False) if value.is_valid else None
        return value.as_py()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(connection=None, connection_pid=None, cache=OrderedDict())
        return state

    def __getitem__(self, index):
        if self.connection is None or self.connection_pid != os.getpid():
            if self.connection is not None:
                self.connection.close()
            self.cache.clear()
            self.connection = sqlite3.connect(f"file:{self.root / 'index.sqlite'}?mode=ro", uri=True)
            self.connection_pid = os.getpid()
        identifier, smiles, group = self.rows[index]
        inputs = {}
        if "molecule" in self.modalities:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not 0 < mol.GetNumAtoms() <= self.modalities["molecule"].get("max_atoms", 256):
                raise ValueError("Invalid paired molecule graph")
            graph = molecule_graph_tensors(smiles, max_atoms=mol.GetNumAtoms())
            inputs["molecule"] = dict(zip(("atoms", "bonds", "distances", "valid"), graph))
        for name, source, rg, offset in self.connection.execute(
                "SELECT modality,source,row_group,row_offset FROM observations WHERE id=?", (identifier,)):
            if name not in self.modalities:
                continue
            value = self._value(source, rg, offset, self.columns[source][name])
            if name == "hsqc":
                reason, _ = hsqc_quality(value)
            else:
                reason = _vector_value_quality(value, self.modalities[name])
            if reason:
                raise ValueError(f"Certified raw SECS value became invalid: {identifier}/{name}/{reason}")
            setting = dict(self.modalities[name]["input"], normalization="none", augment=False)
            values = prepare_spectral_input(value, SpectralInputConfig.from_mapping(name, setting), training=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid prepared spectrum: {identifier}/{name}")
            inputs[name] = {"values": values}
        condition = dict(MS_CONDITIONS[condition_index(identifier, self.seed, self.epoch)])
        conditions = {}
        if "ms" in self.modalities:
            locator = self.connection.execute("SELECT source,row_group,row_offset FROM ms_observations WHERE id=?", (identifier,)).fetchone()
            if locator is None:
                raise ValueError("Certified paired record lost its MS locator")
            value = self._value(*locator, condition["name"])
            reason, _ = ms_quality(value)
            if reason:
                raise ValueError(f"Certified MS observation became invalid: {identifier}/{reason}")
            peaks = np.asarray(value, np.float32)
            c = ms_condition_vector(condition)
            inputs["ms"] = {"mz": peaks[:, 0], "intensity": peaks[:, 1],
                            "valid": np.ones(len(peaks), bool), "conditions": c}
            conditions["ms"] = c
        if set(inputs) != set(self.modalities):
            raise ValueError("Certified complete pair became incomplete")
        group_id = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") & ((1 << 63) - 1)
        return {"id": identifier, "group_id": group_id, "inputs": inputs, "conditions": conditions,
                "source": "secs", "ms_condition": condition,
                "metadata": {"source_type": "simulated", "ms_generator": "CFM-ID 4.0",
                             "ms_condition": condition, "source_molecule_id": identifier}}
