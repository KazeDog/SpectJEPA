"""Deterministic 2D graph features; no fixed molecular latents."""
import numpy as np
from rdkit import Chem

HYBRIDIZATION_TO_ID = {
    Chem.rdchem.HybridizationType.S: 1,
    Chem.rdchem.HybridizationType.SP: 2,
    Chem.rdchem.HybridizationType.SP2: 3,
    Chem.rdchem.HybridizationType.SP3: 4,
    Chem.rdchem.HybridizationType.SP3D: 5,
    Chem.rdchem.HybridizationType.SP3D2: 6,
}

BOND_TYPE_TO_ID = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}

def molecule_graph_tensors(
    smiles: str | Chem.Mol,
    max_atoms: int = 128,
    max_distance: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert SMILES or an authoritative RDKit Mol into graph tensors.

    Mol inputs preserve the supplied binary graph and reject oversized graphs;
    the historical SMILES conversion remains unchanged for existing indexes.

    Returns atom feature ids ``[max_atoms, 8]``, bond type ids
    ``[max_atoms, max_atoms]``, shortest-path distances
    ``[max_atoms, max_atoms]`` and an atom mask ``[max_atoms]``.
    """

    atom_features = np.zeros((max_atoms, 8), dtype=np.int64)
    bond_types = np.zeros((max_atoms, max_atoms), dtype=np.int64)
    distances = np.full((max_atoms, max_atoms), max_distance + 1, dtype=np.int64)
    atom_mask = np.zeros((max_atoms,), dtype=bool)

    binary_graph = isinstance(smiles, Chem.Mol)
    mol = smiles if binary_graph else Chem.MolFromSmiles(smiles)
    if mol is None:
        return atom_features, bond_types, distances, atom_mask

    if binary_graph and not 0 < mol.GetNumAtoms() <= max_atoms:
        raise ValueError("Invalid/oversized authoritative graph; no silent truncation")

    num_atoms = min(int(mol.GetNumAtoms()), max_atoms)
    if num_atoms == 0:
        return atom_features, bond_types, distances, atom_mask

    atom_mask[:num_atoms] = True
    for idx in range(num_atoms):
        atom = mol.GetAtomWithIdx(idx)
        atom_features[idx] = np.asarray(
            [
                min(max(int(atom.GetAtomicNum()), 0), 118),
                min(max(int(atom.GetDegree()), 0), 6) + 1,
                min(max(int(atom.GetFormalCharge()), -5), 5) + 6,
                min(max(int(atom.GetChiralTag()), 0), 6) + 1,
                HYBRIDIZATION_TO_ID.get(atom.GetHybridization(), 7),
                int(atom.GetIsAromatic()) + 1,
                int(atom.IsInRing()) + 1,
                min(max(int(atom.GetTotalNumHs()), 0), 6) + 1,
            ],
            dtype=np.int64,
        )

    distances[:num_atoms, :num_atoms] = max_distance + 1
    np.fill_diagonal(distances[:num_atoms, :num_atoms], 0)
    for bond in mol.GetBonds():
        begin = int(bond.GetBeginAtomIdx())
        end = int(bond.GetEndAtomIdx())
        if begin >= num_atoms or end >= num_atoms:
            continue
        bond_id = BOND_TYPE_TO_ID.get(bond.GetBondType(), 5)
        bond_types[begin, end] = bond_id
        bond_types[end, begin] = bond_id
        distances[begin, end] = 1
        distances[end, begin] = 1

    # Floyd-Warshall is cheap at these graph sizes and avoids an extra dependency.
    sub = distances[:num_atoms, :num_atoms]
    for pivot in range(num_atoms):
        sub = np.minimum(sub, sub[:, pivot : pivot + 1] + sub[pivot : pivot + 1, :])
    distances[:num_atoms, :num_atoms] = np.minimum(sub, max_distance + 1)
    return atom_features, bond_types, distances, atom_mask
