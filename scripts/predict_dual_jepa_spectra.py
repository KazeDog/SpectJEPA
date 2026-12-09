#!/usr/bin/env python
"""Inference accepts molecular structure/conditions only; no target spectrum."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem
from spect_vae.dual_jepa.data import JointCollator, to_device, sha256
from spect_vae.dual_jepa.graph_inputs import molecule_graph_tensors
from spect_vae.dual_jepa.records import condition_vector
from spect_vae.dual_jepa.training import load_model
from spect_vae.dual_jepa.generation import prediction_sqrt_max

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--smiles", required=True)
    p.add_argument("--geometry-json", help="atomic_numbers and positions in Angstrom, explicit hydrogens permitted")
    p.add_argument("--conditions-json", help="MS precursor_mz/adduct/nce/collision_energy/instrument_family/frag_mode/ion_mode")
    p.add_argument("--output", required=True, help="New NPZ file with raw predicted normalized spectra and axes")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    model, _ = load_model(a.checkpoint, a.device)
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
    conditions = condition_vector(json.loads(Path(a.conditions_json).read_text()) if a.conditions_json else {})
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
