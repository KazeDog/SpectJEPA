"""Shared, spectrum-only SMILES decoding and metrics for optical benchmarks.

This is a declared common evaluation protocol, not TranSpec's threshold search
or SpectroMol's formula-constrained beam. Neither a formula nor a candidate
structure is accepted by the inference functions.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator


def canonical_smiles(value, *, kekule=False):
    if value is None or not str(value).strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(str(value))
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        try:
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True,
                                    kekuleSmiles=kekule)
        except (ValueError, RuntimeError):
            return None


class SmilesVocabulary:
    """Kekule labels and a train-only vocabulary; no held-out fitting/truncation."""
    specials = ("<pad>", "<bos>", "<eos>", "<unk>")
    pattern = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Na|Li|Al|Ca|Se|se|As|as|%\d{2}|.")

    def __init__(self, tokens, max_length=100):
        self.tokens = tuple(tokens)
        if self.tokens[:4] != self.specials or len(set(tokens)) != len(tokens):
            raise ValueError("Invalid SMILES vocabulary")
        if type(max_length) is not int or max_length < 3:
            raise ValueError("SMILES max_length must include BOS/EOS")
        self.lookup = {token: i for i, token in enumerate(self.tokens)}
        self.max_length = max_length
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = range(4)

    @classmethod
    def from_training(cls, smiles, max_length=100):
        seen = set()
        for raw in smiles:
            text = canonical_smiles(raw, kekule=True)
            if text is None:
                raise ValueError("Invalid train SMILES; explicit data repair required")
            parts = cls.pattern.findall(text)
            if "".join(parts) != text or len(parts) + 2 > max_length:
                raise ValueError("Train SMILES exceeds the fixed tokenizer contract")
            seen.update(parts)
        return cls(cls.specials + tuple(sorted(seen)), max_length)

    def encode(self, raw):
        text = canonical_smiles(raw, kekule=True)
        if text is None:
            raise ValueError("Invalid SMILES")
        parts = self.pattern.findall(text)
        if "".join(parts) != text or len(parts) + 2 > self.max_length:
            raise ValueError("SMILES cannot be encoded without truncation")
        return [self.bos_id, *[self.lookup.get(t, self.unk_id) for t in parts], self.eos_id]

    def decode(self, ids):
        parts = []
        for index in ids:
            index = int(index)
            if index == self.eos_id:
                break
            if index in (self.pad_id, self.bos_id):
                continue
            if index < 0 or index >= len(self.tokens) or index == self.unk_id:
                return None
            parts.append(self.tokens[index])
        return "".join(parts)

    def to_dict(self):
        return {"format": "optical_train_only_kekule_v1", "tokens": list(self.tokens),
                "max_length": self.max_length, "fit_split": "train",
                "identity": "RDKit canonical isomeric SMILES",
                "unknown_policy": "UNK; no held-out vocabulary fitting"}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text())
        if value.get("format") != "optical_train_only_kekule_v1":
            raise ValueError("Unknown SMILES tokenizer protocol")
        return cls(value["tokens"], value["max_length"])


def pad_sequences(sequences, pad_id=0, device=None):
    result = torch.full((len(sequences), max(map(len, sequences))), pad_id,
                        dtype=torch.long, device=device)
    for i, values in enumerate(sequences):
        result[i, :len(values)] = torch.as_tensor(values, device=device)
    return result


@torch.no_grad()
def beam_smiles(model, spectra, vocabulary, *, beam_width=10):
    """Return raw beams, ranked by unnormalized sequence log probability.

    ``model`` implements encode_spectrum(values)->(memory,padding) and
    decode_tokens(memory,ids,memory_padding_mask=padding)->logits. Finished
    beams may only emit EOS with zero additional score. PAD/BOS/UNK are never
    generated. Canonical deduplication is deliberately done after decoding.
    """
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("Positive integer beam width required")
    memory, padding = model.encode_spectrum(spectra)
    batch, _, _ = memory.shape
    device = memory.device
    width = min(beam_width, len(vocabulary.tokens) - 3)
    ids = torch.full((batch, width, 1), vocabulary.bos_id, device=device, dtype=torch.long)
    scores = torch.full((batch, width), -torch.inf, device=device)
    scores[:, 0] = 0
    finished = torch.zeros(batch, width, device=device, dtype=torch.bool)
    memory = memory.repeat_interleave(width, 0)
    if padding is not None:
        padding = padding.repeat_interleave(width, 0)
    for _ in range(vocabulary.max_length - 1):
        logits = model.decode_tokens(memory, ids.flatten(0, 1),
                                     memory_padding_mask=padding)[:, -1].float()
        probability = logits.log_softmax(-1)
        probability[:, [vocabulary.pad_id, vocabulary.bos_id, vocabulary.unk_id]] = -torch.inf
        probability = probability.reshape(batch, width, -1)
        probability = probability.masked_fill(finished[..., None], -torch.inf)
        probability[..., vocabulary.eos_id] = torch.where(
            finished, 0, probability[..., vocabulary.eos_id])
        candidate = scores[..., None] + probability
        scores, best = candidate.flatten(1).topk(width, dim=1)
        previous, next_id = best // len(vocabulary.tokens), best % len(vocabulary.tokens)
        ids = torch.cat([ids.gather(1, previous[..., None].expand(-1, -1, ids.size(-1))),
                         next_id[..., None]], -1)
        finished = finished.gather(1, previous) | next_id.eq(vocabulary.eos_id)
        if finished.all():
            break
    return [[{"smiles": vocabulary.decode(seq), "log_probability": float(score),
              "ended": bool(done)}
             for seq, score, done in zip(row, row_score, row_done)]
            for row, row_score, row_done in zip(ids.cpu().tolist(), scores.cpu().tolist(),
                                               finished.cpu().tolist())]


def canonical_candidates(beams):
    seen, result = set(), []
    for beam in beams:
        if not beam["ended"] or beam["smiles"] is None:
            continue
        text = canonical_smiles(beam["smiles"])
        if text is not None and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def bleu_tokens(reference, hypothesis, order=4):
    """Smoothed sentence BLEU diagnostic, with an explicit common definition."""
    if not hypothesis:
        return 0.
    scores = []
    for n in range(1, order + 1):
        ref = Counter(tuple(reference[i:i+n]) for i in range(max(0, len(reference)-n+1)))
        hyp = Counter(tuple(hypothesis[i:i+n]) for i in range(max(0, len(hypothesis)-n+1)))
        matched = sum(min(count, ref[key]) for key, count in hyp.items())
        scores.append((matched + 1) / (sum(hyp.values()) + 1))
    return math.exp(min(0., 1-len(reference)/len(hypothesis))
                    + sum(math.log(value) for value in scores) / order)


def structure_metrics(references, beam_rows, vocabulary):
    if len(references) != len(beam_rows) or not references:
        raise ValueError("Nonempty, aligned structure evaluation required")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    totals = {f"top{k}": 0. for k in (1, 3, 5, 10)}
    totals.update(validity=0., mrr10=0., morgan_tanimoto_top1=0., bleu4=0.)
    rows = []
    for reference, beams in zip(references, beam_rows):
        canonical = canonical_smiles(reference)
        if canonical is None:
            raise ValueError("Invalid reference molecule")
        candidates = canonical_candidates(beams)
        rank = candidates.index(canonical) + 1 if canonical in candidates else None
        valid_raw = [bool(item["ended"] and item["smiles"] is not None
                          and canonical_smiles(item["smiles"]) is not None) for item in beams]
        totals["validity"] += float(valid_raw[0]) if valid_raw else 0.
        for k in (1, 3, 5, 10):
            totals[f"top{k}"] += float(rank is not None and rank <= k)
        totals["mrr10"] += 1/rank if rank is not None and rank <= 10 else 0.
        similarity = 0.
        if candidates:
            similarity = DataStructs.TanimotoSimilarity(
                generator.GetFingerprint(Chem.MolFromSmiles(canonical)),
                generator.GetFingerprint(Chem.MolFromSmiles(candidates[0])))
        totals["morgan_tanimoto_top1"] += similarity
        predicted = candidates[0] if candidates else ""
        ref_tokens = vocabulary.pattern.findall(canonical_smiles(reference, kekule=True))
        pred_tokens = vocabulary.pattern.findall(canonical_smiles(predicted, kekule=True) or "")
        totals["bleu4"] += bleu_tokens(ref_tokens, pred_tokens)
        rows.append({"reference": canonical, "candidates": candidates, "rank": rank,
                     "valid_raw_top1": bool(valid_raw[0]) if valid_raw else False,
                     "morgan_tanimoto_top1": similarity})
    return {key: value/len(references) for key, value in totals.items()}, rows


def _average_ranks(row):
    order = np.argsort(row, kind="stable")
    ranks = np.empty(len(row), dtype=np.float64)
    sorted_row = row[order]
    starts = np.r_[0, np.flatnonzero(sorted_row[1:] != sorted_row[:-1]) + 1]
    ends = np.r_[starts[1:], len(row)]
    ranks[order] = np.repeat((starts + ends - 1)/2, ends-starts)
    return ranks


def spectrum_metrics(predictions, targets):
    """Per-record shape metrics plus pooled intensity R²; no molecule merging."""
    p, y = np.asarray(predictions, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2 or not len(p) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Aligned, finite 2-D spectra required")
    delta = p-y
    norm = np.linalg.norm(p, axis=1)*np.linalg.norm(y, axis=1)
    cosine = np.divide((p*y).sum(1), norm, out=np.zeros(len(p)), where=norm > 0)
    spearman = []
    for predicted, target in zip(p, y):
        a, b = _average_ranks(predicted), _average_ranks(target)
        a, b = a-a.mean(), b-b.mean()
        denominator = np.linalg.norm(a)*np.linalg.norm(b)
        spearman.append(float(a @ b / denominator) if denominator > 0 else 0.)
    sse = float((delta**2).sum())
    sst = float(((y-y.mean())**2).sum())
    return {"cosine": float(cosine.mean()), "spearman": float(np.mean(spearman)),
            "mae": float(np.abs(delta).mean()), "mse": float((delta**2).mean()),
            "rmse": float(np.sqrt((delta**2).mean())), "r2_pooled": 1-sse/sst if sst else None,
            "records": len(p), "zero_target_records": int((np.linalg.norm(y, axis=1) == 0).sum()),
            "aggregation": "equal_weight_records; pooled_intensity_r2; constant_rank_correlation=0"}
