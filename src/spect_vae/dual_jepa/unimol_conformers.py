"""Deterministic structure-only conformer generation; matches the audited builder."""
import json
import signal
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

def conformer(smiles, mol_binary=None):
    RDLogger.DisableLog('rdApp.warning')
    # New paper splits bind the authoritative graph, which need not survive a
    # SMILES round trip. The string remains only the unique cache lookup key.
    base=Chem.Mol(mol_binary) if mol_binary is not None else Chem.MolFromSmiles(smiles)
    if base is None or not 0<base.GetNumAtoms()<=256:raise ValueError('Invalid/oversized molecule')
    mol=Chem.AddHs(base)
    def timeout(*_):raise TimeoutError('conformer timeout')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(30)
    status='3d_mmff';code=None
    try:
        if AllChem.EmbedMolecule(mol,randomSeed=42)!=0:raise ValueError('embedding failed')
        try:
            code=AllChem.MMFFOptimizeMolecule(mol,maxIters=200)
            status='3d_mmff' if code==0 else '3d_mmff_not_converged' if code==1 else '3d_no_forcefield'
        except TimeoutError:raise
        except Exception:status='3d_no_forcefield'
        xyz=mol.GetConformer().GetPositions().astype(np.float32)
    except (ValueError,RuntimeError,TimeoutError) as error:
        status='2d_fallback_'+type(error).__name__
        signal.alarm(0);mol=Chem.AddHs(base);AllChem.Compute2DCoords(mol)
        xyz=mol.GetConformer().GetPositions().astype(np.float32)
    finally:signal.alarm(0)
    keep=[i for i,a in enumerate(mol.GetAtoms()) if a.GetSymbol()!='H']
    symbols=[mol.GetAtomWithIdx(i).GetSymbol() for i in keep];xyz=xyz[keep]
    if not len(symbols) or len(symbols)>256 or not np.isfinite(xyz).all():raise ValueError('Invalid conformer')
    return smiles,json.dumps(dict(symbols=symbols,positions=xyz.tolist(),status=status,mmff_code=code)),status
