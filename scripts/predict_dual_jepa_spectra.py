#!/usr/bin/env python
"""Inference accepts molecular structure/conditions only; no target spectrum."""
import argparse
import json
from pathlib import Path
import sys
if str(Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import yaml
from rdkit import Chem
from spect_vae.dual_jepa.data import JointCollator, to_device, sha256
from spect_vae.dual_jepa.graph_inputs import molecule_graph_tensors
from spect_vae.dual_jepa.model import DualJEPA
from spect_vae.dual_jepa.records import condition_vector
from spect_vae.dual_jepa.training import load_model
from spect_vae.dual_jepa.generation import prediction_sqrt_max

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_forward_dual_jepa(checkpoint_path: str, config_path: Path, device: str) -> DualJEPA:
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and payload.get("format") == DualJEPA.format_version:
        model, _ = load_model(checkpoint_path, device)
        return model
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model = DualJEPA(cfg["model"])
    missing, unexpected = model.load_state_dict(payload, strict=False)
    required_missing = [k for k in missing if k.startswith(("online.molecule.", "decoders."))]
    if unexpected or required_missing:
        raise ValueError(
            f"Incompatible pure state_dict for forward generation (missing={required_missing[:5]}, unexpected={unexpected[:5]})"
        )
    return model.to(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Full DualJEPA checkpoint or pure state_dict")
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "forward_msms_nist.yaml",
        help="Model YAML config used when --checkpoint is a pure state_dict",
    )
    p.add_argument("--smiles", required=True)
    p.add_argument("--geometry-json", help="atomic_numbers and positions in Angstrom, explicit hydrogens permitted")
    p.add_argument("--conditions-json", help="MS precursor_mz/adduct/nce/collision_energy/instrument_family/frag_mode/ion_mode")
    p.add_argument("--output", required=True, help="New NPZ file with raw predicted normalized spectra and axes")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    model = _load_forward_dual_jepa(a.checkpoint, a.config, a.device)
    model.eval()
    if not model.decoders:
        raise ValueError("Checkpoint has no supervised spectrum decoders")
    mol = Chem.MolFromSmiles(a.smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= model.config["modalities"]["molecule"].get("max_atoms", 256):
        raise ValueError("Invalid/oversized SMILES")
    atoms, bonds, distances, valid = molecule_graph_tensors(a.smiles, max_atoms=mol.GetNumAtoms())
    inputs = {"molecule": dict(atoms=atoms, bonds=bonds, distances=distances, valid=valid)}
    conformer_metadata=None
    if model.encoder_settings['molecule']['kind']=='unimol_v1':
        from spect_vae.dual_jepa.unimol_conformers import conformer
        from spect_vae.dual_jepa.unimol_encoder import SYMBOLS
        _,raw,_=conformer(a.smiles);raw=json.loads(raw)
        conformer_metadata={k:raw[k] for k in ['status','mmff_code']}
        conformer_metadata['protocol']='RDKit EmbedMolecule seed42 + MMFF200; no-H; 2D fallback'
        inputs['molecule']=dict(tokens=np.array([SYMBOLS.index(s) if s in SYMBOLS else 1 for s in raw['symbols']],np.int64),
                                positions=np.array(raw['positions'],np.float32),valid=np.ones(len(raw['symbols']),bool))
    if a.geometry_json:
        raw = json.loads(Path(a.geometry_json).read_text())
        z, xyz = np.asarray(raw["atomic_numbers"], np.int64), np.asarray(raw["positions"], np.float32)
        if "geometry" not in model.names or xyz.shape != (len(z), 3) or not np.isfinite(xyz).all() or not len(z) or min(z) < 1 or max(z) > 118:
            raise ValueError("Invalid or unsupported geometry")
        if len(z) > model.config["modalities"]["geometry"].get("max_atoms", 256):
            raise ValueError("Geometry exceeds configured max_atoms")
        # Check composition without assuming an RDKit-to-XYZ atom ordering.
        expected = sorted(atom.GetAtomicNum() for atom in Chem.AddHs(mol).GetAtoms())
        if sorted(z.tolist()) != expected:
            raise ValueError("Geometry elemental composition differs from explicit-H SMILES")
        inputs["geometry"] = dict(atomic_numbers=z, positions=xyz, valid=np.ones(len(z), bool))
    raw_cond = (
        (json.loads(a.conditions_json) if a.conditions_json.lstrip().startswith("{") else json.loads(Path(a.conditions_json).read_text()))
        if a.conditions_json
        else {}
    )
    conditions = condition_vector(raw_cond)
    batch = JointCollator(model.names)([{"id": "input", "group_id": 0, "inputs": inputs, "conditions": {"ms": conditions}}])
    with torch.no_grad():
        prediction, _ = model.generate(to_device(batch, a.device))
    arrays = {name: value[0, 0].cpu().numpy() for name, value in prediction.items()}
    for name, spec in model.config["generation"].items():
        if spec.get("normalization") == "massformer_log10over3_l1":
            arrays[name + "_sqrt_max"] = prediction_sqrt_max(prediction[name], spec)[0, 0].cpu().numpy()
        if "axis" in spec:
            arrays[name + "_axis"] = np.linspace(*spec["axis"], spec["shape"][0])
    arrays["metadata_json"] = np.asarray(json.dumps({"checkpoint_sha256": sha256(a.checkpoint), "checkpoint_updates": int(model.updates), "conditions": conditions.tolist(), "smiles": a.smiles, "generation": model.config["generation"], "geometry_provided": bool(a.geometry_json), "unimol_conformer": conformer_metadata}))
    with Path(a.output).open("xb") as handle:
        np.savez_compressed(handle, **arrays)
