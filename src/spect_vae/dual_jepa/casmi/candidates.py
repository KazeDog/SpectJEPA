"""Versioned structure-only library and observed-mass / fingerprint retrieval.

The lookup API accepts observed acquisition fields only. Identity labels enter
the separate coverage auditor, never candidate selection or ranking.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
from pathlib import Path
import sqlite3
import time
import zipfile

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

from .core import identity_policy, neutral_mass, sha256, structure, write_json
from .reference import connect


FP_PROTOCOL = dict(kind="Morgan", radius=2, bits=4096, include_chirality=False,
                   representation="official-canonical SMILES", packing="little")
SOURCE_BITS = dict(development_train=1, coconut=2, pubchem_subset=4)


def fingerprint(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096,
                                                         includeChirality=False)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid candidate structure")
    return np.packbits(generator.GetFingerprintAsNumPy(mol), bitorder="little").tobytes()


def _convert(batch):
    result = []
    with rdBase.BlockLogs():
        for source, identifier, smiles in batch:
            try:
                info = structure(smiles)
                result.append((source, identifier, smiles, info, fingerprint(info["smiles"]), None))
            except Exception as error:
                result.append((source, identifier, smiles, None, None, str(error)))
    # Each worker handles bounded batches; no unbounded molecule cache per worker.
    structure.cache_clear()
    return result


def inputs(train_parquet, coconut_zip, pubchem=None):
    import pyarrow.parquet as pq
    # Re-serializing a canonical tautomer is not necessarily idempotent under
    # the official function. Normalize original source SMILES exactly once.
    seen = set()
    for batch in pq.ParquetFile(train_parquet).iter_batches(columns=['normalized_smiles'], batch_size=65536):
        for smiles in batch.column(0).to_pylist():
            if smiles not in seen:
                seen.add(smiles)
                yield 'development_train', smiles, smiles
    with zipfile.ZipFile(coconut_zip) as archive:
        members = archive.namelist()
        if len(members) != 1 or not members[0].endswith(".csv"):
            raise ValueError("Expected one COCONUT CSV member")
        with io.TextIOWrapper(archive.open(members[0])) as stream:
            reader = csv.DictReader(stream)
            if not {"identifier", "canonical_smiles"} <= set(reader.fieldnames or ()):
                raise ValueError("Missing COCONUT fields")
            for row in reader:
                yield "coconut", row["identifier"], row["canonical_smiles"]
    if pubchem:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(pubchem).iter_batches(columns=["candidate_index", "smiles"], batch_size=4096):
            for row in batch.to_pylist():
                yield "pubchem_subset", str(row["candidate_index"]), row["smiles"]


def build(data, coconut_zip, output, workers=8, pubchem=None, allow_provisional=False, train_parquet=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    policy = identity_policy(allow_provisional)
    data, output = Path(data), Path(output)
    audit = json.loads((data/"audit.json").read_text())
    if audit["identity_policy"] != policy or sha256(data/"index.sqlite") != audit["index_sha256"]:
        raise ValueError("Source identity policy or index hash mismatch")
    train_parquet = Path(train_parquet) if train_parquet else data.parent/'raw/extracted/train.parquet'
    if sha256(train_parquet) != audit['source_hashes']['train']:
        raise ValueError('Original train parquet changed')
    source_db = connect(data/'index.sqlite')
    allowed = {r[0] for r in source_db.execute("SELECT key FROM molecules WHERE split='train'")}
    source_db.close()
    inserted_train = set()
    output.mkdir(parents=True, exist_ok=False)
    sources = dict(data_audit=sha256(data/"audit.json"), train_parquet=sha256(train_parquet), coconut_zip=sha256(coconut_zip))
    if pubchem:
        sources["pubchem_subset"] = sha256(pubchem)
    write_json(output/"build_config.json", dict(identity_policy=policy, sources=sources,
        paths=dict(data=str(data), train_parquet=str(train_parquet), coconut_zip=str(coconut_zip), pubchem=str(pubchem) if pubchem else None),
        workers=workers, fingerprint=FP_PROTOCOL, source_bits=SOURCE_BITS))
    db = sqlite3.connect(output/"candidates.sqlite")
    db.executescript("""
      PRAGMA journal_mode=WAL;
      CREATE TABLE candidates(key TEXT PRIMARY KEY, smiles TEXT NOT NULL, mass REAL NOT NULL,
        formula TEXT NOT NULL, neutral INTEGER NOT NULL, fingerprint BLOB NOT NULL,
        sources INTEGER NOT NULL);
      CREATE TABLE provenance(source TEXT, source_id TEXT, key TEXT);
    """)
    counts, errors, input_counts = Counter(), Counter(), Counter()
    iterator = iter(inputs(train_parquet, coconut_zip, pubchem))
    excluded_eval_rows = 0
    start = time.monotonic()
    with (output/"rejected.jsonl").open("x") as rejected, ProcessPoolExecutor(max_workers=workers) as pool, tqdm(desc="CASMI structure candidates", unit="structures") as bar:
        while True:
            batches = []
            for _ in range(workers):
                batch = []
                for _ in range(256):
                    row = next(iterator, None)
                    if row is None:
                        break
                    batch.append(row)
                if batch:
                    batches.append(batch)
            if not batches:
                break
            for rows in pool.map(_convert, batches):
                for source, identifier, smiles, info, packed, error in rows:
                    input_counts[source] += 1
                    if error:
                        errors[source] += 1
                        rejected.write(json.dumps(dict(source=source, id=identifier, smiles=smiles, error=error))+"\n")
                        if source == "development_train":
                            raise ValueError("Previously audited training structure now invalid")
                        continue
                    if source == 'development_train':
                        if info['key'] not in allowed:
                            excluded_eval_rows += 1
                            continue
                        inserted_train.add(info['key'])
                    counts[source] += 1
                    db.execute("""INSERT INTO candidates VALUES (?,?,?,?,?,?,?)
                        ON CONFLICT(key) DO UPDATE SET sources=candidates.sources | excluded.sources""",
                        (info["key"], smiles, info["mass"], info["formula"], int(info["neutral"]), packed, SOURCE_BITS[source]))
                    db.execute("INSERT INTO provenance VALUES (?,?,?)", (source, str(identifier), info["key"]))
                bar.update(len(rows))
            db.commit()
            write_json(output/"progress.json", dict(rows=dict(counts), rejected=dict(errors), elapsed_seconds=time.monotonic()-start))
    if inserted_train != allowed:
        raise ValueError('Original train structures do not cover the audited development train')
    db.executescript("CREATE INDEX candidate_mass ON candidates(mass) WHERE neutral=1; CREATE INDEX provenance_key ON provenance(key);")
    unique, neutral = db.execute("SELECT count(*),sum(neutral) FROM candidates").fetchone()
    by_source = {name: db.execute("SELECT count(*) FROM candidates WHERE sources & ? != 0", (bit,)).fetchone()[0]
                 for name, bit in SOURCE_BITS.items()}
    integrity = db.execute("PRAGMA quick_check").fetchone()[0]
    if integrity != "ok":
        raise ValueError(integrity)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.execute("PRAGMA journal_mode=DELETE")
    db.close()
    report = dict(format="casmi26_structure_candidates_v1", identity_policy=policy,
        fingerprint=FP_PROTOCOL, source_bits=SOURCE_BITS, source_hashes=sources,
        input_rows=dict(input_counts), accepted_rows=dict(counts), rejected_rows=dict(errors), unique_candidates=unique,
        excluded_development_eval_input_rows=excluded_eval_rows,
        neutral_candidates=neutral, unique_by_source=by_source,
        index_sha256=sha256(output/"candidates.sqlite"), integrity=integrity,
        elapsed_seconds=time.monotonic()-start,
        scope="Development-train labels plus independent external structures; no validation/holdout label injection",
        limitation="Neutral single-fragment mass retrieval only; charged/multifragment records retained but not mass eligible")
    write_json(output/"audit.json", report)
    return report


class CandidateLibrary:
    def __init__(self, directory):
        directory = Path(directory)
        self.audit = json.loads((directory/"audit.json").read_text())
        if sha256(directory/"candidates.sqlite") != self.audit["index_sha256"]:
            raise ValueError("Candidate index changed after audit")
        self.db = connect(directory/"candidates.sqlite")

    def close(self):
        self.db.close()

    def lookup(self, observations, ppm=10., minimum_da=.002):
        if not np.isfinite([ppm, minimum_da]).all() or min(ppm, minimum_da) <= 0:
            raise ValueError("Positive finite mass tolerances required")
        masses = []
        for observation in observations:
            if set(observation) - {"precursor_mz", "adduct", "mode"}:
                raise ValueError("Candidate queries accept observed fields only")
            mass = neutral_mass(observation.get("precursor_mz"), observation.get("adduct"), observation.get("mode"))
            if mass is not None:
                masses.append(mass)
        unique = sorted(set(masses))
        candidates = {}
        intervals = []
        for mass in unique:
            window = max(mass*ppm*1e-6, minimum_da)
            lo, hi = mass-window, mass+window
            if intervals and lo <= intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1], hi)
            else:
                intervals.append([lo, hi])
        for lo, hi in intervals:
            for row in self.db.execute("SELECT key,smiles,mass,sources FROM candidates WHERE neutral=1 AND mass BETWEEN ? AND ?", (lo, hi)):
                candidates[row["key"]] = dict(row)
        # Use the union, not an intersection: conflicts cannot erase candidates.
        conflict = bool(unique and max(m-max(m*ppm*1e-6,minimum_da) for m in unique) >
                        min(m+max(m*ppm*1e-6,minimum_da) for m in unique))
        for row in candidates.values():
            row["minimum_abs_ppm"] = min(abs(row["mass"]-m)/m*1e6 for m in unique)
        ordered = sorted(candidates.values(), key=lambda r:(r["minimum_abs_ppm"],r["key"]))
        return ordered, dict(observations=len(observations), supported_observations=len(masses),
            unique_mass_estimates=len(unique), median_mass=float(np.median(masses)) if masses else None,
            conflicting_mass_windows=conflict, candidate_count=len(ordered),
            policy="union of observed-mass windows, no expansion, no candidate truncation")

    def rank_fingerprints(self, candidates, predictions, top_k=25):
        """Cosine to equal-weight mean of per-spectrum normalized predictions.

        Predictions must come from spectra only. No real label fingerprints may
        be supplied during evaluation. Unpack at most 512 candidates at a time.
        """
        pred = np.asarray(predictions, dtype=np.float32)
        if pred.ndim != 2 or pred.shape[1] != 4096 or not len(pred) or not np.isfinite(pred).all():
            raise ValueError("Expected finite [spectra,4096] predicted fingerprints")
        if not 1 <= top_k <= 25:
            raise ValueError("top_k must be 1..25")
        norms = np.linalg.norm(pred, axis=1, keepdims=True)
        fused = (pred/np.maximum(norms,1e-12)).mean(axis=0)
        fused /= max(float(np.linalg.norm(fused)),1e-12)
        ranked = []
        for offset in range(0,len(candidates),512):
            rows = candidates[offset:offset+512]
            packed = np.stack([np.frombuffer(self.db.execute("SELECT fingerprint FROM candidates WHERE key=?", (r["key"],)).fetchone()[0], dtype=np.uint8) for r in rows])
            fp = np.unpackbits(packed, axis=1, bitorder="little").astype(np.float32)
            values = (fp @ fused)/np.maximum(np.linalg.norm(fp,axis=1),1e-12)
            ranked.extend(dict(row,score=float(score)) for row,score in zip(rows,values))
        return sorted(ranked, key=lambda r:(-r["score"],r["minimum_abs_ppm"],r["key"]))[:top_k]
