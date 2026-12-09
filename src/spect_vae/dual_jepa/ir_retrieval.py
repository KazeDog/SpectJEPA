"""SpectJEPA 3D-molecule <-> infrared structure retrieval model and evaluation."""
from __future__ import annotations

from pathlib import Path
import os
import sqlite3

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
import yaml

from .data import sha256
from .secs_encoders import SECSEncoder, spectral_view
from .unimol_encoder import UniMolEncoder
from .unimol_secs import conformer_input


def checked(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if expected and actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual} != {expected}")
    return path


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if config["format"] != "secs_ir_clean_retrieval_v1":
        raise ValueError("Wrong IR retrieval configuration format")
    return config


class RetrievalModel(nn.Module):
    """SpectJEPA paired 3D conformation and 1D IR encoder for unconstrained retrieval."""

    def __init__(self, config, group="jepa", initialize=True):
        super().__init__()
        if group != "jepa":
            raise ValueError(f"Only group='jepa' is supported, got {group!r}")
        self.group = "jepa"
        source = yaml.safe_load(Path(config["jepa_config"]).read_text())["model"]
        settings = dict(source["encoder_configs"]["molecule"])
        settings.pop("global_adapter", None)
        self.molecule = UniMolEncoder(512, settings)
        ir = SECSEncoder("ir", source["modalities"]["ir"], 512, source["encoder_configs"]["ir"])
        self.ir = nn.ModuleDict(dict(body=ir.body, head=ir.head))
        if initialize:
            path = checked(Path(config["jepa_checkpoint"]), config.get("jepa_checkpoint_sha256"))
            checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            state = checkpoint["model"]
            for name, module in (("molecule", self.molecule), ("ir", self.ir)):
                prefix = f"online.{name}."
                selected = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix) and k[len(prefix) :] in module.state_dict()}
                module.load_state_dict(selected, strict=True)
        self.molecule_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512))
        self.ir_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512))

    def encode_molecule(self, inputs):
        value = self.molecule(inputs, native_only=True).native_global_latent
        return F.normalize(self.molecule_head(value).float(), dim=-1)

    def encode_ir(self, values):
        x, mask = spectral_view(values[:, None], None, "minmax")
        value = self.ir["head"](self.ir["body"](torch.cat([x, mask], 1)).flatten(1))
        return F.normalize(self.ir_head(value).float(), dim=-1)

    def forward(self, molecule, ir):
        return self.encode_molecule(molecule), self.encode_ir(ir)


class IRDataset(Dataset):
    def __init__(self, root, split, group="jepa", limit=0):
        if group != "jepa":
            raise ValueError(f"Only group='jepa' is supported, got {group!r}")
        self.root = Path(root)
        self.split = split
        self.group = "jepa"
        self.frame = pd.read_parquet(self.root / f"{split}.parquet")
        if limit:
            self.frame = self.frame.iloc[:limit].copy()
        self.ir = np.load(self.root / f"{split}_ir.npy", mmap_mode="r")
        self.connection = None
        self.pid = None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.pid != os.getpid():
            self.connection = sqlite3.connect(f"file:{self.root}/conformers.sqlite?mode=ro", uri=True)
            self.pid = os.getpid()
        found = self.connection.execute("SELECT payload FROM conformers WHERE smiles=?", (row.smiles,)).fetchone()
        if found is None:
            raise ValueError(f"Missing 3D conformer input: {row.record_id}")
        return conformer_input(found[0]), np.array(self.ir[index]), index


class Collator:
    def __init__(self, config=None, group="jepa"):
        if group != "jepa":
            raise ValueError(f"Only group='jepa' is supported, got {group!r}")
        self.group = "jepa"

    def __call__(self, rows):
        mol, ir, index = zip(*rows)
        n = max(len(x["tokens"]) for x in mol)
        b = len(mol)
        inputs = dict(
            tokens=torch.full((b, n), 2, dtype=torch.long),
            positions=torch.zeros(b, n, 3),
            valid=torch.zeros(b, n, dtype=torch.bool),
        )
        for i, row in enumerate(mol):
            size = len(row["tokens"])
            for key in inputs:
                inputs[key][i, :size] = torch.from_numpy(row[key])
        return inputs, torch.from_numpy(np.stack(ir)), torch.tensor(index)


def symmetric_loss(mol, ir, temperature=0.07):
    logits = mol.float() @ ir.float().T / temperature
    target = torch.arange(len(mol), device=mol.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def retrieval_metrics(mol, ir, frame, device, chunk=256):
    bank = mol.to(device)
    queries = ir.to(device)
    result = {}
    all_ranks = {}
    for label, column in [("exact_smiles", "smiles"), ("inchikey14", "inchikey14")]:
        codes, _ = pd.factorize(frame[column], sort=False)
        codes = torch.as_tensor(codes, device=device)
        ranks = []
        for start in range(0, len(frame), chunk):
            scores = queries[start : start + chunk] @ bank.T
            hits = codes[None].eq(codes[start : start + chunk, None])
            positives = scores.masked_fill(~hits, float("-inf")).amax(dim=1, keepdim=True)
            ranks.append((scores > positives).sum(dim=1) + 1)
        r = torch.cat(ranks)
        all_ranks[label] = r.cpu().numpy()
        result[label] = {
            **{f"top_{k}": float((r <= k).float().mean().item()) for k in (1, 5, 10, 20, 25)},
            "mrr": float((1.0 / r.float()).mean().item()),
            "mrr25": float(torch.where(r <= 25, 1.0 / r.float(), 0.0).mean().item()),
        }
    return result, all_ranks
