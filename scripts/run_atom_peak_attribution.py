#!/usr/bin/env python3
"""Zero-shot single-molecule 3D atom-to-peak counterfactual attribution CLI."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

from rdkit import Chem
import torch
import yaml

from spect_vae.dual_jepa.atom_peak_attribution import compute_atom_by_cnmr_peak_attribution
from spect_vae.dual_jepa.graph_ga import _embed_heavy_conformer, shifts_to_bin512
from spect_vae.dual_jepa.model import DualJEPA

REPO_ROOT = _Path(__file__).resolve().parents[1]


def _load_ckpt_any(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot 3D atom-to-peak attribution with frozen SpectJEPA.")
    ap.add_argument("--jepa-ckpt", type=Path, required=True, help="Pretrained DualJEPA checkpoint or pure state_dict")
    ap.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pretrain_spectjepa_6mod.yaml",
        help="Model YAML config used when --jepa-ckpt is a pure state_dict",
    )
    ap.add_argument("--smiles", type=str, required=True, help="Target molecule SMILES")
    ap.add_argument("--shifts-ppm", type=float, nargs="+", required=True, help="Observed 13C NMR chemical shifts in ppm")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {args.smiles}")
    _, conf = _embed_heavy_conformer(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    if conf is None:
        raise RuntimeError("Failed to generate 3D conformer")

    ckpt = _load_ckpt_any(args.jepa_ckpt)
    if isinstance(ckpt, dict) and "model" in ckpt and "config" in ckpt:
        model = DualJEPA(ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        model = DualJEPA(cfg["model"])
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("teacher.") or k == "updates")]
        if unexpected or bad_missing:
            raise ValueError(f"Incompatible pure state_dict (missing={bad_missing[:5]}, unexpected={unexpected[:5]})")
    model.to(device).eval()

    res = compute_atom_by_cnmr_peak_attribution(model, mol, conf, shifts_to_bin512(args.shifts_ppm), device)
    out = {
        "smiles": args.smiles,
        "atom_symbols": [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumHeavyAtoms())],
        "active_ppm": [round(float(x), 2) for x in res["active_ppm"]],
        "attribution_matrix": res["attribution_matrix"].round(4).tolist(),
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
