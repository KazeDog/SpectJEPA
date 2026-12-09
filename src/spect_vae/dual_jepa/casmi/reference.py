"""Observed-mass filtering and an explicit same-adduct reference baseline."""
import json
import sqlite3
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .core import greedy_cosine, reciprocal_rank, sha256, write_json


def connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def rank(db, queries, excluded_hashes=(), ppm=10., minimum_da=0.002, tolerance=0.02):
    """Queries need only observed peaks/conditions, never identity or formula.

    Reference identities are training labels. Every mass-filtered candidate is
    scored on each compatible query; absent evidence counts as zero. No oracle
    neutral mass from a query structure is used here.
    """
    scores, reference_ids = {}, set()
    unknown_mass = 0
    for query in queries:
        if query["mass"] is None:
            unknown_mass += 1
            continue
        window = max(query["mass"]*ppm*1e-6, minimum_da)
        refs = db.execute("SELECT id,key,peaks,peak_hash,mass FROM spectra "
                          "WHERE split='train' AND mass BETWEEN ? AND ? "
                          "AND adduct=? AND mode=? AND peak_error IS NULL",
                          (query["mass"]-window, query["mass"]+window, query["adduct"], query["mode"]))
        per_query = {}
        for ref in refs:
            if ref["peak_hash"] in excluded_hashes:
                continue
            reference_ids.add(ref["id"])
            value = greedy_cosine(np.frombuffer(query["peaks"], dtype="<f8").reshape(-1,2),
                                  np.frombuffer(ref["peaks"], dtype="<f8").reshape(-1,2), tolerance)
            per_query[ref["key"]] = max(value, per_query.get(ref["key"], 0.))
        for key, value in per_query.items():
            scores[key] = scores.get(key, 0.) + value/len(queries)
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return ordered, dict(candidate_count=len(ordered), reference_spectra=len(reference_ids),
                         unknown_mass_queries=unknown_mass,
                         top_scores=[scores[key] for key in ordered[:25]])


def evaluate(data, output, protocol="known_replicate", max_molecules=500,
             ppm=10., minimum_da=0.002, tolerance=0.02, instrument=None):
    if protocol not in ("known_replicate", "unseen_valid"):
        raise ValueError("Unknown protocol")
    if max_molecules < 1 or min(ppm, minimum_da, tolerance) <= 0:
        raise ValueError("Limits and tolerances must be positive")
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((data/"audit.json").read_text())
    if sha256(data/"index.sqlite") != audit["index_sha256"]:
        raise ValueError("Index changed after audit")
    db = connect(data/"index.sqlite")
    restriction = " AND lower(instrument)=lower(?)" if instrument else ""
    params = (instrument,) if instrument else ()
    if protocol == "known_replicate":
        # Different processed peak arrays only; independent acquisitions cannot
        # be certified from the available metadata, so this is a diagnostic.
        all_groups = [row[0] for row in db.execute("SELECT key FROM spectra WHERE split='train' "
                      "AND peak_error IS NULL"+restriction+
                      " GROUP BY key HAVING count(DISTINCT peak_hash)>1 ORDER BY key", params)]
    else:
        all_groups = [row[0] for row in db.execute("SELECT DISTINCT key FROM spectra WHERE split='valid'"+
                      restriction+" ORDER BY key",params)]
    # Deterministic spread across the sorted population; never select on score.
    take = np.linspace(0, len(all_groups)-1, min(max_molecules,len(all_groups)),dtype=int)
    groups = [all_groups[i] for i in take]
    ledger = []
    for key in tqdm(groups, desc=f"CASMI {protocol}"):
        rows = list(db.execute("SELECT * FROM spectra WHERE kind='train' AND key=?"+restriction+
                               " ORDER BY spectrum_id", (key,)+params))
        if protocol == "known_replicate":
            eligible = [r for r in rows if r["peak_error"] is None]
            rows = eligible[:1]
        # Exclude all exact processed copies, even with another label/source.
        excluded = {r["peak_hash"] for r in rows}
        queries = [{name:r[name] for name in ("mass","peaks","adduct","mode")} for r in rows]
        keys, detail = rank(db, queries, excluded, ppm, minimum_da, tolerance)
        ledger.append(dict(key=key, query_ids=[r["spectrum_id"] for r in rows],
                           instruments=sorted({str(r['instrument']) for r in rows}),
                           modes=sorted({str(r['mode']) for r in rows}),
                           query_spectra=len(rows), top25=keys[:25], rr25=reciprocal_rank(keys,key),
                           top1=bool(keys and keys[0]==key), answer_in_references=key in keys, **detail))
    db.close()
    with (output/"queries.jsonl").open("x") as f:
        for row in ledger:
            f.write(json.dumps(row)+"\n")
    n = len(ledger)
    report = dict(protocol=protocol, population=len(all_groups), evaluated_molecules=n,
                  bounded=n<len(all_groups), selection="evenly spaced canonical identity order, score-independent",
                  mrr25=sum(r["rr25"] for r in ledger)/n if n else None,
                  top1=sum(r["top1"] for r in ledger)/n if n else None,
                  reference_coverage=sum(r["answer_in_references"] for r in ledger)/n if n else None,
                  no_candidates=sum(r["candidate_count"]==0 for r in ledger),
                  identity_policy=audit["identity_policy"], data_sha256=sha256(data/"audit.json"),
                  parameters=dict(ppm=ppm,minimum_da=minimum_da,fragment_tolerance_da=tolerance,
                                  query_instrument=instrument,reference_instrument="all training sources"),
                  scope="No model training; same-adduct reference spectra from development train only",
                  limitation=("Known-identity replicate diagnostic; exact processed duplicates removed, "
                              "near duplicates or independent acquisition not certified" if protocol=="known_replicate"
                              else "Molecule-disjoint sanity check: exact identities absent from reference library, so exact retrieval is necessarily zero"))
    write_json(output/"report.json", report)
    return report
