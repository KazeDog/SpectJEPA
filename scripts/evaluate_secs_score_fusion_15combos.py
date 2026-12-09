"""Evaluate SECS Eq. (3) mean pairwise cosine score fusion across up to 15 spectral subsets.

Reads each independent SECS single-spectrum model's test_molecule.npy, test_spectrum.npy,
and test_rows.parquet read-only, verifies row-for-row candidate/query identity alignment,
and computes full-library exact_smiles, inchikey14, formula-isomer, and Top-25 artifacts.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spect_vae.dual_jepa.data import sha256
from spect_vae.dual_jepa.secs_cross_retrieval import ALL_SUBSETS_15, subset_key


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_fused_subset(
    subset: tuple[str, ...],
    banks: dict[str, torch.Tensor],
    queries: dict[str, torch.Tensor],
    frame: pd.DataFrame,
    formulas: list[str],
    device: torch.device,
    *,
    chunk: int = 512,
    top_n: int = 25,
) -> tuple[dict, dict[str, np.ndarray]]:
    n = len(frame)
    k_save = min(int(top_n), n)
    smiles_codes, _ = pd.factorize(frame["smiles"], sort=False)
    ik_codes, _ = pd.factorize(frame["inchikey14"], sort=False)
    f_codes, uniques = pd.factorize(pd.Series(formulas), sort=False)
    f_counts = np.bincount(f_codes)
    isomer_ge2 = f_counts[f_codes] >= 2
    isomer_ge5 = f_counts[f_codes] >= 5

    s_codes_t = torch.as_tensor(smiles_codes, device=device)
    ik_codes_t = torch.as_tensor(ik_codes, device=device)
    f_codes_t = torch.as_tensor(f_codes, device=device)
    col_indices = torch.arange(n, device=device)

    dev_banks = {m: banks[m].to(device=device, dtype=torch.float32) for m in subset}
    dev_queries = {m: queries[m].to(device=device, dtype=torch.float32) for m in subset}

    ranks_smiles, ranks_ik, wf_ranks = [], [], []
    top_idx_parts, top_score_parts = [], []

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        scores = None
        for m in subset:
            part = dev_queries[m][start:end] @ dev_banks[m].T
            scores = part if scores is None else (scores + part)
        scores = scores / float(len(subset))

        for codes_t, dest in ((s_codes_t, ranks_smiles), (ik_codes_t, ranks_ik)):
            hits = codes_t[None, :].eq(codes_t[start:end, None])
            pos_scores = scores.masked_fill(~hits, float("-inf"))
            best, pos = pos_scores.max(dim=1)
            rank = ((scores > best[:, None]) | ((scores == best[:, None]) & (col_indices[None, :] < pos[:, None]))).sum(dim=1) + 1
            dest.append(rank.cpu())

        same_f = f_codes_t[None, :].eq(f_codes_t[start:end, None])
        f_scores = scores.masked_fill(~same_f, float("-inf"))
        hits_s = s_codes_t[None, :].eq(s_codes_t[start:end, None])
        best_f, pos_f = f_scores.masked_fill(~hits_s, float("-inf")).max(dim=1)
        r_wf = (
            (f_scores > best_f[:, None])
            | ((f_scores == best_f[:, None]) & same_f & (col_indices[None, :] < pos_f[:, None]))
        ).sum(dim=1) + 1
        wf_ranks.append(r_wf.cpu())

        vals, idxs = torch.topk(scores, k=k_save, dim=1, largest=True, sorted=True)
        top_score_parts.append(vals.cpu().numpy().astype(np.float32))
        top_idx_parts.append(idxs.cpu().numpy().astype(np.int32))

    r_sm = torch.cat(ranks_smiles, dim=0)
    r_ik = torch.cat(ranks_ik, dim=0)
    r_wf_all = torch.cat(wf_ranks, dim=0)

    metrics = {}
    for label, r_t in (("exact_smiles", r_sm), ("inchikey14", r_ik)):
        metrics[label] = {f"top{k}": float((r_t <= k).float().mean()) for k in (1, 2, 5, 10, 20, 25, 50, 100)}
        metrics[label].update(
            mrr=float((1.0 / r_t.float()).mean()),
            mrr25=float(torch.where(r_t <= 25, 1.0 / r_t.float(), 0.0).mean()),
        )

    isomer_report = {
        "total_molecules": n,
        "unique_formulas": int(len(uniques)),
        "isomer_queries_ge2": int(isomer_ge2.sum()),
        "isomer_queries_ge5": int(isomer_ge5.sum()),
    }
    for tag, mask_np in (("unrestricted_bank_isomers_ge2", isomer_ge2), ("unrestricted_bank_isomers_ge5", isomer_ge5)):
        if mask_np.any():
            sub_r = r_sm[torch.from_numpy(mask_np)]
            isomer_report[tag] = {
                "queries": int(mask_np.sum()),
                "top1": float((sub_r <= 1).float().mean()),
                "top5": float((sub_r <= 5).float().mean()),
                "mrr25": float(torch.where(sub_r <= 25, 1.0 / sub_r.float(), 0.0).mean()),
            }
        else:
            isomer_report[tag] = {"queries": 0, "top1": None, "top5": None, "mrr25": None}
    if isomer_ge2.any():
        wf_sub = r_wf_all[torch.from_numpy(isomer_ge2)]
        isomer_report["within_formula_pool_isomers_ge2"] = {
            "queries": int(isomer_ge2.sum()),
            "top1": float((wf_sub <= 1).float().mean()),
            "top5": float((wf_sub <= 5).float().mean()),
            "mrr25": float(torch.where(wf_sub <= 25, 1.0 / wf_sub.float(), 0.0).mean()),
        }

    c_key = subset_key(subset)
    metrics.update(
        queries=n,
        candidates=n,
        subset=list(subset),
        cardinality=len(subset),
        direction=f"{c_key}_to_structure",
        candidate_filter="none",
        fusion="secs_eq3_mean_pairwise_cosine",
        formula_isomers=isomer_report,
    )
    artifacts = {
        f"{c_key}__top25_indices": np.concatenate(top_idx_parts, axis=0),
        f"{c_key}__top25_scores": np.concatenate(top_score_parts, axis=0),
        f"{c_key}__exact_smiles_ranks": r_sm.numpy().astype(np.int32),
        f"{c_key}__inchikey14_ranks": r_ik.numpy().astype(np.int32),
    }
    return metrics, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir-dir", type=Path)
    parser.add_argument("--c-nmr-dir", type=Path)
    parser.add_argument("--h-nmr-dir", type=Path)
    parser.add_argument("--hsqc-dir", type=Path)
    parser.add_argument("--require-all-15", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    provided = {
        k: v
        for k, v in (
            ("ir", args.ir_dir),
            ("c_nmr", args.c_nmr_dir),
            ("h_nmr", args.h_nmr_dir),
            ("hsqc", args.hsqc_dir),
        )
        if v is not None
    }
    if not provided:
        raise ValueError("At least one single-spectrum test directory is required")
    if args.require_all_15 and set(provided.keys()) != {"ir", "c_nmr", "h_nmr", "hsqc"}:
        raise ValueError("--require-all-15 requires all 4 single-spectrum test directories")

    args.output.mkdir(parents=True, exist_ok=False)
    ref_frame = None
    banks, queries, source_provenance = {}, {}, {}

    for m_name, d_path in provided.items():
        d_path = d_path.resolve()
        rows_df = pd.read_parquet(d_path / "test_rows.parquet")[["record_id", "smiles", "inchikey14"]]
        if ref_frame is None:
            ref_frame = rows_df
        elif not ref_frame.equals(rows_df):
            raise ValueError(f"Row ordering/identity mismatch in {m_name}: {d_path}")
        mol_arr = np.load(d_path / "test_molecule.npy", allow_pickle=False)
        sp_arr = np.load(d_path / "test_spectrum.npy", allow_pickle=False)
        if len(mol_arr) != len(ref_frame) or mol_arr.shape != sp_arr.shape:
            raise ValueError(f"Embedding shape mismatch in {m_name}: {mol_arr.shape} vs {sp_arr.shape}")
        if not np.isfinite(mol_arr).all() or not np.isfinite(sp_arr).all():
            raise ValueError(f"Nonfinite embeddings in {m_name}")
        banks[m_name] = torch.from_numpy(mol_arr)
        queries[m_name] = torch.from_numpy(sp_arr)
        source_provenance[m_name] = {
            "directory": str(d_path),
            "embedding_width": int(mol_arr.shape[1]),
            "artifacts_sha256": {
                fn: sha256(d_path / fn)
                for fn in ("test_molecule.npy", "test_spectrum.npy", "test_rows.parquet", "test_report.json")
                if (d_path / fn).is_file()
            },
        }

    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    formulas = []
    for smi in ref_frame["smiles"]:
        m_obj = Chem.MolFromSmiles(smi)
        formulas.append(rdMolDescriptors.CalcMolFormula(m_obj) if m_obj is not None else f"UNPARSED:{smi}")

    # Evaluate canonical subsets whose constituent modalities are all available
    target_subsets = [s for s in ALL_SUBSETS_15 if all(m in provided for m in s)]
    device = torch.device(args.device)
    combo_reports = {}
    npz_payload = {}
    for s in target_subsets:
        c_key = subset_key(s)
        c_rep, c_art = evaluate_fused_subset(s, banks, queries, ref_frame, formulas, device)
        combo_reports[c_key] = c_rep
        npz_payload.update(c_art)

    by_cardinality = {}
    for k_size in (1, 2, 3, 4):
        keys = [subset_key(s) for s in target_subsets if len(s) == k_size]
        if keys:
            by_cardinality[f"{k_size}_spectra"] = {
                "combinations": keys,
                "exact_smiles_top1": float(np.mean([combo_reports[k]["exact_smiles"]["top1"] for k in keys])),
                "exact_smiles_top5": float(np.mean([combo_reports[k]["exact_smiles"]["top5"] for k in keys])),
                "exact_smiles_mrr25": float(np.mean([combo_reports[k]["exact_smiles"]["mrr25"] for k in keys])),
                "inchikey14_top1": float(np.mean([combo_reports[k]["inchikey14"]["top1"] for k in keys])),
            }

    rows_out = ref_frame.copy()
    rows_out["formula"] = formulas
    rows_out.to_parquet(args.output / "test_rows.parquet", index=False)
    np.savez_compressed(args.output / "test_top25.npz", **npz_payload)

    report = {
        "protocol": "secs_eq3_score_fusion_v1",
        "complete_15_combinations": len(target_subsets) == 15,
        "evaluated_combinations": [subset_key(s) for s in target_subsets],
        "queries": len(ref_frame),
        "candidates": len(ref_frame),
        "by_cardinality": by_cardinality,
        "combinations": combo_reports,
        "sources": source_provenance,
        "code_sha256": {"scripts/evaluate_secs_score_fusion_15combos.py": sha256(__file__)},
    }
    atomic_json(args.output / "test_report.json", report)


if __name__ == "__main__":
    main()
