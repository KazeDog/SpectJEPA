#!/usr/bin/env python
import argparse
import json
from pathlib import Path
import torch
from spect_vae.dual_jepa.data import JointDataset, sha256
from spect_vae.dual_jepa.training import load_model
from spect_vae.dual_jepa.generation import evaluate_generation

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Complete-split raw-spectrum evaluation; molecular balanced metrics")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    model, payload = load_model(a.checkpoint, a.device)
    dataset = JointDataset(a.index, a.split, model.config["modalities"])
    if a.split == "test" and dataset.provenance["purpose"] != "finetune":
        raise ValueError("Pretraining internal monitor is not a downstream test")
    result = evaluate_generation(model, dataset, a.batch_size, a.device)
    result.update(checkpoint_sha256=sha256(a.checkpoint), data_sha256=sha256(Path(a.index)/"provenance.json"),
                  split=a.split, bounded_index=bool(dataset.provenance.get("limit_per_split")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
