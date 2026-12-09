"""Library-free closed-loop GraphGA de novo molecular elucidation with 3D forward spectral verification."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
from typing import Callable

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy.ndimage import gaussian_filter1d
import torch
from torch.nn import functional as F

from .unimol_secs import conformer_input

RDLogger.DisableLog("rdApp.*")

ALLOWED_ELEMENTS = ("C", "H", "N", "O", "F", "S", "Cl", "Br")
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

CORE_SCAFFOLD_MOTIFS = [
    ("c1ccccc1", {"C": 6}, 4),
    ("c1ccncc1", {"C": 5, "N": 1}, 4),
    ("c1cnccc1", {"C": 5, "N": 1}, 4),
    ("c1ccoc1", {"C": 4, "O": 1}, 3),
    ("c1ccsc1", {"C": 4, "S": 1}, 3),
    ("c1c[nH]cc1", {"C": 4, "N": 1}, 3),
    ("c1cncnc1", {"C": 4, "N": 2}, 4),
    ("C1CCCCC1", {"C": 6}, 1),
    ("C1CCCC1", {"C": 5}, 1),
    ("C1CCOC1", {"C": 4, "O": 1}, 1),
    ("C1CCNCC1", {"C": 5, "N": 1}, 1),
    ("C1CC1", {"C": 3}, 1),
]


def shifts_to_bin512(shifts_ppm: list[float]) -> np.ndarray:
    """Discretize 13C NMR chemical shifts (0-300 ppm) into a 512-bin binary vector."""
    vec = np.zeros(512, dtype=np.float32)
    for sh in shifts_ppm:
        val = float(sh)
        if 0.0 <= val < 300.0:
            b = max(0, min(511, int(val / 300.0 * 512.0)))
            vec[b] = 1.0
    return vec


def parse_formula_counts(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for el, num in FORMULA_RE.findall(formula):
        if el:
            out[el] = out.get(el, 0) + (int(num) if num else 1)
    return out


def compute_ihd(f: dict[str, int]) -> float:
    c = f.get("C", 0)
    h = f.get("H", 0)
    n = f.get("N", 0)
    x = f.get("F", 0) + f.get("Cl", 0) + f.get("Br", 0)
    return c + 1.0 - 0.5 * (h + x - n)


def formula_l1_distance(f1: dict[str, int], f2: dict[str, int]) -> float:
    dist = 0.0
    for k in set(f1) | set(f2):
        w = 0.35 if k == "H" else 1.0
        dist += w * abs(f1.get(k, 0) - f2.get(k, 0))
    return dist


def sanitize_and_canon(rw_mol: Chem.Mol, max_heavy: int = 24) -> str | None:
    """Validate valence, unstrained ring topology, and neutral allowed elements."""
    try:
        mol = rw_mol.GetMol() if isinstance(rw_mol, Chem.RWMol) else Chem.Mol(rw_mol)
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        n_hv = mol.GetNumHeavyAtoms()
        if n_hv < 4 or n_hv > max_heavy:
            return None
        ri = mol.GetRingInfo()
        atom_rings = ri.AtomRings()
        if len(atom_rings) > 4:
            return None
        for r_atoms in atom_rings:
            if len(r_atoms) < 3 or len(r_atoms) > 7:
                return None
        for i_r in range(len(atom_rings)):
            s_i = set(atom_rings[i_r])
            for j_r in range(i_r + 1, len(atom_rings)):
                if len(s_i & set(atom_rings[j_r])) >= 3:
                    return None
        for ring in ri.BondRings():
            if len(ring) <= 5:
                for bidx in ring:
                    if mol.GetBondWithIdx(bidx).GetBondType() == Chem.BondType.TRIPLE:
                        return None
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if "." in smi or not smi:
            return None
        for a in mol.GetAtoms():
            if a.GetSymbol() not in ALLOWED_ELEMENTS or a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0:
                return None
        return smi
    except Exception:
        return None


def mutate_ring_substituent_walk(mol: Chem.Mol, rng: random.Random) -> str | None:
    exo_bonds = []
    for b in mol.GetBonds():
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
            u, v = b.GetBeginAtom(), b.GetEndAtom()
            if u.IsInRing() and not v.IsInRing():
                exo_bonds.append((u.GetIdx(), v.GetIdx()))
            elif v.IsInRing() and not u.IsInRing():
                exo_bonds.append((v.GetIdx(), u.GetIdx()))
    if not exo_bonds:
        return None
    ring_atom_idx, sub_idx = rng.choice(exo_bonds)
    rw = Chem.RWMol(mol)
    rw.RemoveBond(ring_atom_idx, sub_idx)
    frags = Chem.GetMolFrags(rw, asMols=False)
    if len(frags) != 2:
        return None
    core_set = set(frags[0]) if ring_atom_idx in frags[0] else set(frags[1])
    ring_targets = [
        idx for idx in core_set
        if idx != ring_atom_idx and mol.GetAtomWithIdx(idx).IsInRing() and mol.GetAtomWithIdx(idx).GetTotalNumHs() >= 1
    ]
    if not ring_targets:
        return None
    rw.AddBond(rng.choice(ring_targets), sub_idx, Chem.BondType.SINGLE)
    return sanitize_and_canon(rw)


def mutate_substituent_migration(mol: Chem.Mol, rng: random.Random) -> str | None:
    acyclic_bonds = [b for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if not acyclic_bonds:
        return None
    b = rng.choice(acyclic_bonds)
    u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    rw = Chem.RWMol(mol)
    rw.RemoveBond(u, v)
    frags = Chem.GetMolFrags(rw, asMols=False)
    if len(frags) != 2:
        return None
    f0, f1 = set(frags[0]), set(frags[1])
    if u not in f0:
        f0, f1 = f1, f0
    host_set, anchor_old, guest_root = (f0, u, v) if rng.random() < 0.5 else (f1, v, u)
    candidates = [idx for idx in host_set if idx != anchor_old and mol.GetAtomWithIdx(idx).GetTotalNumHs() >= 1]
    if not candidates:
        return None
    rw.AddBond(rng.choice(candidates), guest_root, Chem.BondType.SINGLE)
    return sanitize_and_canon(rw)


def mutate_two_bond_switch(mol: Chem.Mol, rng: random.Random) -> str | None:
    single_bonds = [b for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()]
    if len(single_bonds) < 2:
        return None
    for _ in range(8):
        b1, b2 = rng.sample(single_bonds, 2)
        a, b = b1.GetBeginAtomIdx(), b1.GetEndAtomIdx()
        c, d = b2.GetBeginAtomIdx(), b2.GetEndAtomIdx()
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            c, d = d, c
        if mol.GetBondBetweenAtoms(a, c) is not None or mol.GetBondBetweenAtoms(b, d) is not None:
            continue
        rw = Chem.RWMol(mol)
        rw.RemoveBond(a, b)
        rw.RemoveBond(c, d)
        rw.AddBond(a, c, Chem.BondType.SINGLE)
        rw.AddBond(b, d, Chem.BondType.SINGLE)
        res = sanitize_and_canon(rw)
        if res is not None:
            return res
    return None


def mutate_ring_double_trade(mol: Chem.Mol, rng: random.Random) -> str | None:
    rw = Chem.RWMol(mol)
    if rng.random() < 0.5:
        dbls = [b for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic()]
        if not dbls:
            return None
        b = rng.choice(dbls)
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
        h_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in (u, v) and a.GetTotalNumHs() >= 1]
        src = rng.choice([u, v])
        dsts = [w for w in h_atoms if mol.GetBondBetweenAtoms(src, w) is None]
        if not dsts:
            return None
        rw.AddBond(src, rng.choice(dsts), Chem.BondType.SINGLE)
        return sanitize_and_canon(rw)
    ring_singles = [b for b in mol.GetBonds() if b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()]
    if not ring_singles:
        return None
    b = rng.choice(ring_singles)
    u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    rw.RemoveBond(u, v)
    src = rng.choice([u, v])
    nbrs = [
        nb.GetIdx() for nb in mol.GetAtomWithIdx(src).GetNeighbors()
        if nb.GetIdx() not in (u, v)
        and mol.GetBondBetweenAtoms(src, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
        and nb.GetTotalNumHs() >= 1
    ]
    if not nbrs:
        return None
    rw.GetBondBetweenAtoms(src, rng.choice(nbrs)).SetBondType(Chem.BondType.DOUBLE)
    return sanitize_and_canon(rw)


def mutate_heteroatom_swap(mol: Chem.Mol, rng: random.Random) -> str | None:
    n = mol.GetNumAtoms()
    if n < 4:
        return None
    for _ in range(8):
        i, j = rng.sample(range(n), 2)
        s1, s2 = mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol()
        if s1 == s2:
            continue
        rw = Chem.RWMol(mol)
        rw.GetAtomWithIdx(i).SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(s2))
        rw.GetAtomWithIdx(j).SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(s1))
        for k in (i, j):
            rw.GetAtomWithIdx(k).SetNoImplicit(False)
            rw.GetAtomWithIdx(k).SetNumExplicitHs(0)
        res = sanitize_and_canon(rw)
        if res is not None:
            return res
    return None


def mutate_motif_graft(mol: Chem.Mol, target_f: dict[str, int], rng: random.Random) -> str | None:
    t_ihd = compute_ihd(target_f)
    compat = [
        smi for smi, req, ihd in CORE_SCAFFOLD_MOTIFS
        if ihd <= t_ihd + 0.5 and all(target_f.get(el, 0) >= cnt for el, cnt in req.items())
    ]
    if not compat:
        return None
    core_mol = Chem.MolFromSmiles(rng.choice(compat))
    acyclic = [b for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if acyclic:
        b = rng.choice(acyclic)
        rw = Chem.RWMol(mol)
        rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        frags = Chem.GetMolFrags(rw, asMols=True, sanitizeFrags=False)
        side = min(frags, key=lambda m: m.GetNumAtoms())
        try:
            Chem.SanitizeMol(side)
            h_core = [a.GetIdx() for a in core_mol.GetAtoms() if a.GetTotalNumHs() >= 1]
            h_side = [a.GetIdx() for a in side.GetAtoms() if a.GetTotalNumHs() >= 1]
            if h_core and h_side:
                comb = Chem.RWMol(Chem.CombineMols(core_mol, side))
                comb.AddBond(rng.choice(h_core), core_mol.GetNumAtoms() + rng.choice(h_side), Chem.BondType.SINGLE)
                return sanitize_and_canon(comb)
        except Exception:
            pass
    return None


def mutate_general_graph(mol: Chem.Mol, target_f: dict[str, int], rng: random.Random) -> str | None:
    cur_f = parse_formula_counts(rdMolDescriptors.CalcMolFormula(mol))
    deficit = [el for el in ("C", "N", "O", "F", "S", "Cl", "Br") if cur_f.get(el, 0) < target_f.get(el, 0)]
    surplus = [el for el in ("C", "N", "O", "F", "S", "Cl", "Br") if cur_f.get(el, 0) > target_f.get(el, 0)]
    rw = Chem.RWMol(mol)
    op = rng.random()
    if deficit and surplus and op < 0.40:
        s_from, s_to = rng.choice(surplus), rng.choice(deficit)
        cands = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == s_from]
        if cands:
            idx = rng.choice(cands)
            rw.GetAtomWithIdx(idx).SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(s_to))
            rw.GetAtomWithIdx(idx).SetNumExplicitHs(0)
            return sanitize_and_canon(rw)
    if deficit and op < 0.68:
        s_add = rng.choice(deficit)
        hosts = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() >= 1]
        if hosts:
            h_idx = rng.choice(hosts)
            new_idx = rw.AddAtom(Chem.Atom(s_add))
            btype = (
                Chem.BondType.DOUBLE
                if (s_add in ("O", "N", "C") and mol.GetAtomWithIdx(h_idx).GetTotalNumHs() >= 2 and rng.random() < 0.40)
                else Chem.BondType.SINGLE
            )
            rw.AddBond(h_idx, new_idx, btype)
            return sanitize_and_canon(rw)
    if surplus and op < 0.88:
        s_rem = rng.choice(surplus)
        deg1 = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == s_rem and a.GetDegree() == 1]
        if deg1:
            rw.RemoveAtom(rng.choice(deg1))
            return sanitize_and_canon(rw)
    h_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() >= 1]
    if len(h_atoms) >= 2:
        u, v = rng.sample(h_atoms, 2)
        if rw.GetBondBetweenAtoms(u, v) is None:
            rw.AddBond(u, v, Chem.BondType.SINGLE)
            return sanitize_and_canon(rw)
    return None


def crossover_acyclic_or_ring(m1: Chem.Mol, m2: Chem.Mol, rng: random.Random) -> str | None:
    b1s = [b for b in m1.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    b2s = [b for b in m2.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if b1s and b2s:
        b1, b2 = rng.choice(b1s), rng.choice(b2s)
        rw1, rw2 = Chem.RWMol(m1), Chem.RWMol(m2)
        rw1.RemoveBond(b1.GetBeginAtomIdx(), b1.GetEndAtomIdx())
        rw2.RemoveBond(b2.GetBeginAtomIdx(), b2.GetEndAtomIdx())
        f1s = Chem.GetMolFrags(rw1, asMols=True, sanitizeFrags=False)
        f2s = Chem.GetMolFrags(rw2, asMols=True, sanitizeFrags=False)
        if len(f1s) == 2 and len(f2s) == 2:
            p1, p2 = Chem.Mol(rng.choice(f1s)), Chem.Mol(rng.choice(f2s))
            try:
                Chem.SanitizeMol(p1)
                Chem.SanitizeMol(p2)
                h1 = [a.GetIdx() for a in p1.GetAtoms() if a.GetTotalNumHs() >= 1]
                h2 = [a.GetIdx() for a in p2.GetAtoms() if a.GetTotalNumHs() >= 1]
                if h1 and h2:
                    comb = Chem.RWMol(Chem.CombineMols(p1, p2))
                    comb.AddBond(rng.choice(h1), p1.GetNumAtoms() + rng.choice(h2), Chem.BondType.SINGLE)
                    return sanitize_and_canon(comb)
            except Exception:
                pass
    return None


def generate_offspring(
    parents: list[str],
    parent_weights: np.ndarray,
    target_f: dict[str, int],
    n_offspring: int,
    seen: set[str],
    rng: random.Random,
) -> list[str]:
    valid_pairs = [(s, Chem.MolFromSmiles(s)) for s in parents]
    p_mols = [m for _, m in valid_pairs if m is not None]
    if not p_mols:
        return []
    w = parent_weights[: len(p_mols)]
    w = w / max(float(w.sum()), 1e-9)

    out: list[str] = []
    local_set = set(seen)
    attempts = 0
    while len(out) < n_offspring and attempts < n_offspring * 16:
        attempts += 1
        r = rng.random()
        m1 = p_mols[rng.choices(range(len(p_mols)), weights=w, k=1)[0]]
        if r < 0.24 and len(p_mols) >= 2:
            m2 = p_mols[rng.choices(range(len(p_mols)), weights=w, k=1)[0]]
            cand = crossover_acyclic_or_ring(m1, m2, rng)
        elif r < 0.46:
            cand = mutate_ring_substituent_walk(m1, rng) or mutate_substituent_migration(m1, rng)
        elif r < 0.64:
            cand = mutate_substituent_migration(m1, rng)
        elif r < 0.76:
            cand = mutate_two_bond_switch(m1, rng)
        elif r < 0.85:
            cand = mutate_ring_double_trade(m1, rng)
        elif r < 0.92:
            cand = mutate_heteroatom_swap(m1, rng)
        elif r < 0.96:
            cand = mutate_motif_graft(m1, target_f, rng)
        else:
            cand = mutate_general_graph(m1, target_f, rng)

        if cand is not None and cand not in local_set:
            local_set.add(cand)
            out.append(cand)
    return out


def _embed_heavy_conformer(smi: str) -> tuple[str, dict | None]:
    base = Chem.MolFromSmiles(smi)
    if base is None or not (0 < base.GetNumAtoms() <= 256):
        return smi, None
    mol = Chem.AddHs(base)
    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.maxIterations = 12
        params.numThreads = 1
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError("embed failed")
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=15)
        except Exception:
            pass
        xyz = mol.GetConformer().GetPositions().astype(np.float32)
    except Exception:
        mol = Chem.AddHs(base)
        AllChem.Compute2DCoords(mol)
        xyz = mol.GetConformer().GetPositions().astype(np.float32)
    keep = [i for i, a in enumerate(mol.GetAtoms()) if a.GetSymbol() != "H"]
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in keep]
    xyz = xyz[keep]
    if not symbols or len(symbols) > 256 or not np.isfinite(xyz).all():
        return smi, None
    payload = json.dumps({"symbols": symbols, "positions": xyz.tolist(), "status": "3d_mmff"})
    try:
        return smi, conformer_input(payload)
    except Exception:
        return smi, None


class FastConformerBank:
    """Thread-parallel in-memory RDKit ETKDGv3 + MMFF94 conformer cache."""

    def __init__(self, workers: int = 4):
        self.cache: dict[str, dict] = {}
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def ensure(self, smiles_list: list[str]) -> list[str]:
        missing = [s for s in set(smiles_list) if s not in self.cache]
        if missing:
            for s, cinp in self.pool.map(_embed_heavy_conformer, missing):
                if cinp is not None:
                    self.cache[s] = cinp
        return [s for s in smiles_list if s in self.cache]

    def collate(self, smiles_list: list[str]) -> dict[str, torch.Tensor]:
        mol_dicts = [self.cache[s] for s in smiles_list]
        n = max(len(x["tokens"]) for x in mol_dicts)
        b = len(mol_dicts)
        tokens = torch.full((b, n), 2, dtype=torch.long)
        positions = torch.zeros((b, n, 3), dtype=torch.float32)
        valid = torch.zeros((b, n), dtype=torch.bool)
        for i, row in enumerate(mol_dicts):
            sz = len(row["tokens"])
            tokens[i, :sz] = torch.from_numpy(row["tokens"])
            positions[i, :sz] = torch.from_numpy(row["positions"])
            valid[i, :sz] = torch.from_numpy(row["valid"])
        return {"tokens": tokens, "positions": positions, "valid": valid}


def score_forward_cnmr_agreement(pred_bins: np.ndarray, obs_bin512: np.ndarray) -> np.ndarray:
    """Compute 0.65 * Gaussian soft-cosine + 0.35 * (+/-2 bin) peak F1 for 13C NMR verification."""
    obs = obs_bin512.astype(np.float32)
    obs_smooth = gaussian_filter1d(obs, sigma=1.5)
    obs_smooth /= max(float(np.linalg.norm(obs_smooth)), 1e-8)
    obs_mask = obs > 0.5
    obs_dil = (
        F.max_pool1d(torch.from_numpy(obs_mask.astype(np.float32))[None, None, :], kernel_size=5, stride=1, padding=2)
        .squeeze()
        .numpy()
        > 0.5
    )
    n_obs = max(int(obs_mask.sum()), 1)

    sm_mat = gaussian_filter1d(pred_bins.astype(np.float32), sigma=1.5, axis=1)
    sm_mat /= np.maximum(np.linalg.norm(sm_mat, axis=1, keepdims=True), 1e-8)
    scos = sm_mat @ obs_smooth

    thr = np.maximum(0.03, np.percentile(pred_bins, 93, axis=1, keepdims=True))
    pmask = pred_bins >= thr
    pdil = (
        F.max_pool1d(torch.from_numpy(pmask.astype(np.float32)).unsqueeze(1), kernel_size=5, stride=1, padding=2)
        .squeeze(1)
        .numpy()
        > 0.5
    )
    rec = (obs_mask[None, :] & pdil).sum(axis=1) / n_obs
    prec = (pmask & obs_dil[None, :]).sum(axis=1) / np.maximum(pmask.sum(axis=1), 1)
    f1 = np.where((rec + prec) > 0, 2.0 * rec * prec / np.maximum(rec + prec, 1e-8), 0.0)
    return (0.65 * scos + 0.35 * f1).astype(np.float32)


def run_closed_loop_graphga(
    seed_smiles: list[str],
    target_formula: str,
    obs_cnmr_bin512: np.ndarray,
    inverse_scorer: Callable[[list[str]], np.ndarray],
    forward_predictor: Callable[[list[str]], np.ndarray] | None = None,
    *,
    generations: int = 20,
    population_size: int = 40,
    offspring_per_gen: int = 56,
    forward_topk: int = 20,
    alpha_forward: float = 0.35,
    seed: int = 42,
) -> list[dict]:
    """Run library-free closed-loop GraphGA molecular evolution and return ranked candidates."""
    rng = random.Random(seed)
    target_f = parse_formula_counts(target_formula)
    pop = [s for s in dict.fromkeys(seed_smiles) if Chem.MolFromSmiles(s) is not None]
    seen = set(pop)

    def evaluate_pool(pool: list[str]) -> list[dict]:
        ret_scores = np.asarray(inverse_scorer(pool), dtype=np.float32)
        penalties = np.array(
            [
                0.30 * formula_l1_distance(target_f, parse_formula_counts(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))))
                for s in pool
            ],
            dtype=np.float32,
        )
        totals = ret_scores - penalties
        fwd_scores = np.zeros(len(pool), dtype=np.float32)
        if forward_predictor is not None and alpha_forward > 0.0 and len(pool) > 0:
            top_idx = np.argsort(-totals)[: min(forward_topk, len(pool))]
            pred_c = forward_predictor([pool[i] for i in top_idx])
            f_ag = score_forward_cnmr_agreement(pred_c, obs_cnmr_bin512)
            for idx_i, fv in zip(top_idx, f_ag):
                fwd_scores[idx_i] = float(fv)
                totals[idx_i] = (1.0 - alpha_forward) * float(ret_scores[idx_i]) + alpha_forward * float(fv) - float(penalties[idx_i])
        ranked_items = [
            {
                "smiles": pool[i],
                "total_score": float(totals[i]),
                "inverse_cosine": float(ret_scores[i]),
                "forward_agreement": float(fwd_scores[i]),
                "formula_penalty": float(penalties[i]),
            }
            for i in range(len(pool))
        ]
        return sorted(ranked_items, key=lambda x: x["total_score"], reverse=True)

    ranked = evaluate_pool(pop)
    for _ in range(generations):
        elites = ranked[:population_size]
        parent_smis = [x["smiles"] for x in elites]
        scores = np.array([x["total_score"] for x in elites], dtype=np.float64)
        weights = np.exp((scores - scores.max()) / 0.08)
        offspring = generate_offspring(parent_smis, weights, target_f, offspring_per_gen, seen, rng)
        seen.update(offspring)
        ranked = evaluate_pool(parent_smis + offspring)[:population_size]
    return ranked
