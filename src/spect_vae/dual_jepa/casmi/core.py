"""CASMI development identities, observed ion masses and sparse peak matching.

Identity follows the official v14 metric, pinned in docs/provenance.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


OFFICIAL_RDKIT = "2026.03.3"
PROTON = 1.007276466621
WATER = 18.01056468403
# ion m/z = neutral mass + shift, singly charged. Atomic ionic masses include
# the electron convention; molecular losses are neutral masses.
ADDUCT_SHIFTS = {
    "[M+H]+": PROTON, "[M+NH4]+": 18.033825553,
    "[M-H2O+H]+": PROTON-WATER, "[M-2H2O+H]+": PROTON-2*WATER,
    "[M+Na]+": 22.989220702, "[M+K]+": 38.963157907,
    "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON-WATER,
    "[M+CH2O2-H]-": 46.0054793036-PROTON, "[M+Cl]-": 34.969401262,
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def identity_policy(allow_provisional=False):
    matched = rdBase.rdkitVersion == OFFICIAL_RDKIT
    if not matched and not allow_provisional:
        raise ValueError("Requires RDKit 2026.03.3; --allow-provisional-identity is development only")
    return dict(rdkit=rdBase.rdkitVersion, expected_rdkit=OFFICIAL_RDKIT,
                official_metric_verified=matched, submission_ready=False,
                official_source_sha256="c61d163f1bb768313fd0863822952f035f343924f37e3f5e4b5883ccef7e6201",
                algorithm="RemoveStereochemistry then TautomerEnumerator.Canonicalize then InChIKey14; official v14")


@lru_cache(maxsize=350000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid or empty SMILES")
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(mol).split("-")[0]
    if len(key) != 14:
        raise ValueError("Invalid molecular identity")
    return dict(key=key, smiles=Chem.MolToSmiles(mol),
                mass=float(Descriptors.ExactMolWt(mol)),
                formula=rdMolDescriptors.CalcMolFormula(mol),
                neutral=Chem.GetFormalCharge(mol) == 0 and len(Chem.GetMolFrags(mol)) == 1)


def split_for(key, seed=3407):
    value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) % 100
    return "train" if value < 80 else "valid" if value < 90 else "holdout"


def neutral_mass(precursor_mz, adduct, mode=None):
    adduct = str(adduct).replace(" ", "")
    if adduct not in ADDUCT_SHIFTS:
        return None
    if mode in ("positive", "negative") and (adduct.endswith("+") != (mode == "positive")):
        return None
    try:
        value = float(precursor_mz) - ADDUCT_SHIFTS[adduct]
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def clean_peaks(mzs, intensities, top_n=256):
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.ndim != 1 or intensity.shape != mz.shape:
        raise ValueError("Peak arrays must be aligned vectors")
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError("Nonfinite peak arrays")
    if (mz <= 0).any() or (intensity < 0).any():
        raise ValueError("Nonpositive m/z or negative intensity")
    keep = intensity > 0
    mz, intensity = mz[keep], intensity[keep]
    # Merge exact duplicate masses before deterministic intensity selection.
    mz, inverse = np.unique(mz, return_inverse=True)
    intensity = np.bincount(inverse, weights=intensity, minlength=len(mz))
    if len(mz) > top_n:
        ids = np.sort(np.argsort(-intensity, kind="stable")[:top_n])
        mz, intensity = mz[ids], intensity[ids]
    if len(intensity):
        intensity /= intensity.max()
    return np.stack((mz, intensity), axis=1).astype("<f8")


def peak_digest(peaks):
    return hashlib.sha256(peaks.tobytes()).hexdigest()


def greedy_cosine(left, right, tolerance=0.02):
    """One-to-one greedy peak matches; sqrt intensities; absolute Da tolerance.

    This is an explicit baseline, not an implementation claim for matchms or
    an optimal Hungarian assignment. It never matches a peak more than once.
    """
    if tolerance <= 0:
        raise ValueError("Peak tolerance must be positive")
    if not len(left) or not len(right):
        return 0.0
    a, b = np.sqrt(left[:, 1]), np.sqrt(right[:, 1])
    pairs = []
    for i, mz in enumerate(left[:, 0]):
        lo, hi = np.searchsorted(right[:, 0], [mz-tolerance, mz+tolerance], side="left")
        hi = np.searchsorted(right[:, 0], mz+tolerance, side="right")
        pairs.extend((float(a[i]*b[j]), i, j) for j in range(lo, hi))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_a, used_b, score = set(), set(), 0.0
    for weight, i, j in pairs:
        if i not in used_a and j not in used_b:
            score += weight
            used_a.add(i)
            used_b.add(j)
    return min(1.0, score / max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-30))


def reciprocal_rank(keys, truth, k=25):
    # Ranking pipeline deduplicates candidates BEFORE output; the metric must
    # preserve submitted positions, including duplicates and invalid guesses.
    submitted = list(keys)[:k]
    return 1.0/(submitted.index(truth)+1) if truth in submitted else 0.0
