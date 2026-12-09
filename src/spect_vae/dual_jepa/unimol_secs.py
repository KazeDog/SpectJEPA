"""SECS certified pairs plus structure-only Uni-Mol input coordinates."""
from collections import OrderedDict
import json
import os
import sqlite3

import numpy as np
from torch.utils.data import Dataset

from .data import expanded, sha256
from .secs_paired import SecsPairedDataset
from .unimol_encoder import SYMBOLS


FORMAT = "dual_jepa_unimol_secs_paired_v1"
MOLECULE_SPEC = {"max_atoms": 256, "representation": "unimol_v1_no_h"}


def conformer_input(payload):
    raw = json.loads(payload)
    symbols = raw["symbols"]
    if not 0 < len(symbols) <= 256 or "H" in symbols:
        raise ValueError("Uni-Mol SECS conformer must contain 1..256 heavy atoms")
    positions = np.asarray(raw["positions"], np.float32)
    if positions.shape != (len(symbols), 3) or not np.isfinite(positions).all():
        raise ValueError("Invalid Uni-Mol SECS coordinates")
    tokens = np.asarray([SYMBOLS.index(a) if a in SYMBOLS else 1 for a in symbols], np.int64)
    return {"tokens": tokens, "positions": positions, "valid": np.ones(len(tokens), bool)}


class UniMolSecsPairedDataset(Dataset):
    def __init__(self, index, split, modalities, *, source_root=None, row_group_cache=3):
        self.root, self.split, self.modalities = expanded(index), split, modalities
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if (self.provenance.get("format") != FORMAT or split not in {"train", "val"}
                or self.provenance.get("purpose") != "pretrain"
                or self.provenance.get("allowed_splits") != ["train", "val"]):
            raise ValueError("Expected SECS Uni-Mol pretraining train/internal-monitor inputs")
        source = expanded(self.provenance["source_index"])
        for path, key in ((source / "provenance.json", "source_provenance_sha256"),
                          (source / "index.sqlite", "source_index_sha256"),
                          (self.root / "conformers.sqlite", "conformers_sha256")):
            if sha256(path) != self.provenance[key]:
                raise ValueError(f"SECS Uni-Mol input hash mismatch: {key}")
        for name, spec in modalities.items():
            if spec != self.provenance["modalities"].get(name):
                raise ValueError(f"SECS Uni-Mol input specification differs: {name}")
        if self.provenance["modalities"]["molecule"] != MOLECULE_SPEC:
            raise ValueError("SECS Uni-Mol conformer representation differs")
        self.base = SecsPairedDataset(source, split, {n: s for n, s in modalities.items() if n != "molecule"},
                                      source_root=source_root, row_group_cache=row_group_cache)
        if len(self.base) != self.provenance["counts"][split]:
            raise ValueError("SECS Uni-Mol split coverage differs from source")
        self.rows = self.base.rows
        self.connection = None
        self.connection_pid = None
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch):
        # Train cycles one of six conditions each full epoch; monitor is fixed.
        self.base.set_epoch(epoch)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(connection=None, connection_pid=None, cache=OrderedDict())
        return state

    def __getitem__(self, index):
        row = self.base[index]
        if "molecule" not in self.modalities:
            return row
        if self.connection is None or self.connection_pid != os.getpid():
            if self.connection is not None:
                self.connection.close()
            self.connection = sqlite3.connect(f"file:{self.root / 'conformers.sqlite'}?mode=ro", uri=True)
            self.connection_pid = os.getpid()
            self.cache.clear()
        smiles = self.rows[index][1]
        if smiles not in self.cache:
            value = self.connection.execute("SELECT payload FROM conformers WHERE smiles=?", (smiles,)).fetchone()
            if value is None:
                raise ValueError("Missing certified SECS conformer; never silently drop a pair")
            self.cache[smiles] = conformer_input(value[0])
            while len(self.cache) > 512:
                self.cache.popitem(last=False)
        self.cache.move_to_end(smiles)
        # Copies keep a caller's masking/augmentation from changing cached raw
        # coordinates or another epoch's sample.
        row["inputs"]["molecule"] = {key: value.copy() for key, value in self.cache[smiles].items()}
        return row
