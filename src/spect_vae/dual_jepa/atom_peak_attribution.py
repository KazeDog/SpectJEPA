"""Zero-shot single-molecule 3D atom-to-peak counterfactual attribution in frozen SpectJEPA."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
import torch
from torch.nn import functional as F

from .model import DualJEPA

CNMR_POINTS = 512
CNMR_PPM_MAX = 300.0
CNMR_AXIS = np.arange(CNMR_POINTS, dtype=np.float64) * (CNMR_PPM_MAX / CNMR_POINTS)

IR_LOW_CM1 = 600.1111728738188
IR_HIGH_CM1 = 3799.8888271261812
IR_POINTS = 1600
IR_AXIS = np.linspace(IR_LOW_CM1, IR_HIGH_CM1, IR_POINTS, dtype=np.float64)

MOTIF_SPECS = [
    ("carbonyl", "Carbonyl (C=O)", "[CX3]=[OX1]", (163.0, 216.0), [(1650.0, 1810.0)]),
    ("nitrile", "Nitrile (C#N)", "[CX2]#[NX1]", (112.0, 125.0), [(2180.0, 2280.0)]),
    ("aromatic", "Aromatic (Ar)", "[c]", (118.0, 156.0), [(700.0, 900.0), (1475.0, 1620.0)]),
    ("hetero_sp3", "Hetero-alpha (C-O/N)", "[CX4]([#7,#8;!$(*=O)])", (46.0, 84.0), [(1020.0, 1260.0)]),
    ("aliph_sp3", "Aliphatic (sp3 C)", "[CX4;!$([#6][#7,#8,#9,#16,#17,#35])]", (8.0, 38.0), [(2840.0, 3000.0)]),
]


def build_one_hop_masks(mol: Chem.Mol) -> np.ndarray:
    """Return (N_heavy, N_heavy) boolean mask where row i masks heavy atom i and terminal attached heteroatoms."""
    n_hv = mol.GetNumHeavyAtoms()
    masks = np.zeros((n_hv, n_hv), dtype=bool)
    for i in range(n_hv):
        masks[i, i] = True
        atom = mol.GetAtomWithIdx(i)
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if j < n_hv and nb.GetDegree() == 1:
                masks[i, j] = True
    for i in range(n_hv):
        atom = mol.GetAtomWithIdx(i)
        if atom.GetDegree() == 1 and atom.GetSymbol() in ("O", "N", "F", "Cl", "Br", "S"):
            for nb in atom.GetNeighbors():
                j = nb.GetIdx()
                if j < n_hv:
                    masks[i, j] = True
    return masks


def get_motif_atom_masks(mol: Chem.Mol) -> dict[str, np.ndarray]:
    n_hv = mol.GetNumHeavyAtoms()
    out: dict[str, np.ndarray] = {}
    for mkey, _, smarts, _, _ in MOTIF_SPECS:
        pat = Chem.MolFromSmarts(smarts)
        mask = np.zeros(n_hv, dtype=bool)
        if pat is not None:
            for match in mol.GetSubstructMatches(pat):
                for idx in match:
                    if idx < n_hv:
                        mask[idx] = True
        out[mkey] = mask
    return out


@torch.no_grad()
def compute_atom_by_cnmr_peak_attribution(
    model: DualJEPA,
    mol: Chem.Mol,
    conformer: dict[str, np.ndarray],
    cnmr_bin512: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute bidirectional counterfactual cosine attribution (N_heavy x N_active_peaks) between 3D atoms and 13C peaks."""
    names = list(model.names)
    idx_mol = names.index("molecule")
    idx_c = names.index("c_nmr")
    n_hv = mol.GetNumHeavyAtoms()
    one_hop = build_one_hop_masks(mol)

    b = 1 + n_hv
    toks = torch.from_numpy(np.repeat(conformer["tokens"][None, :], b, axis=0)).to(device)
    pos = torch.from_numpy(np.repeat(conformer["positions"][None, :, :], b, axis=0)).to(device)
    val = torch.ones((b, n_hv), dtype=torch.bool, device=device)
    lmask = torch.zeros((b, n_hv), dtype=torch.bool, device=device)
    lmask[1:] = torch.from_numpy(one_hop).to(device)

    z_mol_all = model.online["molecule"]({"tokens": toks, "positions": pos, "valid": val}, local_mask=lmask).global_latent
    dz_mol = z_mol_all[0:1] - z_mol_all[1:]  # (N_heavy, D)

    full_m = torch.zeros((b, len(names), z_mol_all.size(-1)), dtype=z_mol_all.dtype, device=device)
    full_m[:, idx_mol] = z_mol_all
    vis_m = torch.zeros((b, len(names)), dtype=torch.bool, device=device)
    vis_m[:, idx_mol] = True
    tgt_m = torch.zeros((b, len(names)), dtype=torch.bool, device=device)
    tgt_m[:, idx_c] = True
    preds_m2c, _ = model.predict_cross(full_m, vis_m, tgt_m)
    dz_m2c = preds_m2c[0:1, idx_c] - preds_m2c[1:, idx_c]  # (N_heavy, D)

    active_bins = np.flatnonzero(cnmr_bin512 > 0.5)
    c_pert = np.repeat(cnmr_bin512[None, :].astype(np.float32), 1 + len(active_bins), axis=0)
    for k_i, b_idx in enumerate(active_bins):
        lo_b, hi_b = max(0, int(b_idx) - 1), min(511, int(b_idx) + 1)
        c_pert[1 + k_i, lo_b : hi_b + 1] = 0.0

    ct_all = torch.from_numpy(c_pert)[:, None, :].to(device)
    zc_all = model.online["c_nmr"]({"values": ct_all}, local_mask=None).global_latent
    dzc_peaks = zc_all[0:1] - zc_all[1:]  # (P, D)

    fc_all = torch.zeros((1 + len(active_bins), len(names), zc_all.size(-1)), dtype=zc_all.dtype, device=device)
    fc_all[:, idx_c] = zc_all
    vc_all = torch.zeros((1 + len(active_bins), len(names)), dtype=torch.bool, device=device)
    vc_all[:, idx_c] = True
    tc_all = torch.zeros((1 + len(active_bins), len(names)), dtype=torch.bool, device=device)
    tc_all[:, idx_mol] = True
    pc2m_all, _ = model.predict_cross(fc_all, vc_all, tc_all)
    dz_c2m_peaks = pc2m_all[0:1, idx_mol] - pc2m_all[1:, idx_mol]  # (P, D)

    mat_a = F.normalize(dz_mol, dim=-1) @ F.normalize(dz_c2m_peaks, dim=-1).T
    mat_b = F.normalize(dz_m2c, dim=-1) @ F.normalize(dzc_peaks, dim=-1).T
    attribution = (0.5 * (mat_a + mat_b)).cpu().numpy()
    return {
        "active_bins": active_bins,
        "active_ppm": CNMR_AXIS[active_bins],
        "attribution_matrix": attribution,
    }
