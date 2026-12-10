#!/usr/bin/env python3
"""Run library-free closed-loop GraphGA de novo structure elucidation on a 13C NMR query."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
import yaml

from spect_vae.dual_jepa.forward_spectra_models import build_forward_model
from spect_vae.dual_jepa.graph_ga import FastConformerBank, run_closed_loop_graphga, shifts_to_bin512
from spect_vae.dual_jepa.secs_spectra_model import SpectrumRetrievalModel

REPO_ROOT = _Path(__file__).resolve().parents[1]


def _load_ckpt_any(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop GraphGA de novo molecular elucidation with SpectJEPA.")
    ap.add_argument("--retriever-ckpt", type=Path, required=True, help="Trained 13C NMR SpectrumRetrievalModel checkpoint or pure state_dict")
    ap.add_argument("--forward-ckpt", type=Path, default=None, help="Optional trained forward 13C NMR checkpoint or pure state_dict for closed-loop verification")
    ap.add_argument(
        "--retriever-config",
        type=Path,
        default=REPO_ROOT / "configs" / "retrieval_nmr_hsqc_secs.yaml",
        help="Retriever YAML config used when --retriever-ckpt is a pure state_dict",
    )
    ap.add_argument(
        "--forward-config",
        type=Path,
        default=REPO_ROOT / "configs" / "forward_ir_nmr_hsqc.yaml",
        help="Forward YAML config used when --forward-ckpt is a pure state_dict",
    )
    ap.add_argument("--formula", type=str, required=True, help="Target molecular formula from HRMS, e.g. C14H11FN2")
    ap.add_argument("--shifts-ppm", type=float, nargs="+", required=True, help="Observed 13C NMR chemical shifts in ppm")
    ap.add_argument("--seeds", type=str, nargs="+", required=True, help="Initial distant seed SMILES (e.g. Morgan Tanimoto <= 0.35)")
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--alpha-forward", type=float, default=0.35)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    obs_bin = shifts_to_bin512(args.shifts_ppm)

    ck_ret = _load_ckpt_any(args.retriever_ckpt)
    if isinstance(ck_ret, dict) and "model" in ck_ret and "config" in ck_ret:
        retriever = SpectrumRetrievalModel(ck_ret["config"], ck_ret["group"], ck_ret["modality"], initialize=False)
        retriever.load_state_dict(ck_ret["model"], strict=True)
    else:
        ret_cfg = yaml.safe_load(args.retriever_config.read_text(encoding="utf-8"))
        jepa_cfg_path = Path(ret_cfg["jepa_config"])
        if not jepa_cfg_path.is_file() and (REPO_ROOT / jepa_cfg_path).is_file():
            ret_cfg["jepa_config"] = str(REPO_ROOT / jepa_cfg_path)
        retriever = SpectrumRetrievalModel(ret_cfg, "jepa", "c_nmr", initialize=False)
        retriever.load_state_dict(ck_ret, strict=True)
    retriever.to(device).eval()

    fwd_model = None
    if args.forward_ckpt is not None:
        ck_fwd = _load_ckpt_any(args.forward_ckpt)
        if isinstance(ck_fwd, dict) and "model" in ck_fwd and "binding" in ck_fwd:
            fwd_model = build_forward_model(ck_fwd["binding"]["config"], "c_nmr", "jepa", initialize=False)
            fwd_model.load_state_dict(ck_fwd["model"], strict=True)
        else:
            fwd_cfg = yaml.safe_load(args.forward_config.read_text(encoding="utf-8"))
            fwd_model = build_forward_model(fwd_cfg, "c_nmr", "jepa", initialize=False)
            fwd_model.load_state_dict(ck_fwd, strict=True)
        fwd_model.to(device).float().eval()

    conf_bank = FastConformerBank(workers=4)
    try:
        with torch.no_grad():
            q_emb = retriever.encode_spectrum(torch.from_numpy(obs_bin[None, :]).to(device)).float().cpu().numpy()[0]

            def inv_scorer(smis: list[str]):
                valid = conf_bank.ensure(smis)
                idx_map = {}
                if valid:
                    inp = {k: v.to(device) for k, v in conf_bank.collate(valid).items()}
                    embs = retriever.encode_molecule(inp).float().cpu().numpy()
                    idx_map = {s: float(e @ q_emb) for s, e in zip(valid, embs)}
                return [idx_map.get(s, -1.0) for s in smis]

            def fwd_pred(smis: list[str]):
                conf_bank.ensure(smis)
                inp = {k: v.to(device) for k, v in conf_bank.collate(smis).items()}
                return F.normalize(fwd_model(inp).flatten(1).float(), dim=1).cpu().numpy()

            ranked = run_closed_loop_graphga(
                seed_smiles=args.seeds,
                target_formula=args.formula,
                obs_cnmr_bin512=obs_bin,
                inverse_scorer=inv_scorer,
                forward_predictor=fwd_pred if fwd_model is not None else None,
                generations=args.generations,
                alpha_forward=args.alpha_forward,
            )
    finally:
        conf_bank.close()

    result = {"formula": args.formula, "top_candidates": ranked[:10]}
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
