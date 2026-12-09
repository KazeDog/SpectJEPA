"""Independent spectrum-query / graph-candidate full-library CLS evaluation."""
import torch
from torch.utils.data import DataLoader
from .data import JointDataset, JointCollator, to_device
from .extensions import STRUCTURES

def evaluate(model, query_index, candidate_index, split, combination, batch_size, device, *, row_group_cache=3):
    if type(row_group_cache) is not int or row_group_cache < 1:
        raise ValueError("row_group_cache must be a positive integer")
    if not combination or set(combination) & STRUCTURES or set(combination) - set(model.names):
        raise ValueError("Retrieval queries must contain spectra only")
    def encode(index, names):
        dataset = JointDataset(index, split, {n: model.config["modalities"][n] for n in names}, row_group_cache=row_group_cache)
        # Evaluation must not consume the training RNG saved before checkpoint selection.
        loader = DataLoader(dataset, batch_size=batch_size, collate_fn=JointCollator(model.names),
                            generator=torch.Generator().manual_seed(1729))
        embeddings, ids = [], []
        for batch in loader:
            batch = to_device(batch, device)
            keep = batch["available"][:, [model.names.index(n) for n in names]].all(1)
            full = model.encode_clean(batch)
            if keep.any():
                embeddings.append(model.retrieval(full[keep], batch["available"][keep]).cpu())
                ids.append(batch["group_ids"][keep].cpu())
        if not embeddings:
            return torch.empty(0, model.config["latent"]), torch.empty(0, dtype=torch.long)
        return torch.cat(embeddings), torch.cat(ids)
    candidates, candidate_ids = encode(candidate_index, ["molecule"])
    # Multiple MS energies/replicates must not duplicate a structure candidate.
    seen, keep = set(), []
    for j, key in enumerate(candidate_ids.tolist()):
        if key not in seen:
            seen.add(key)
            keep.append(j)
    candidates, candidate_ids = candidates[keep], candidate_ids[keep]
    queries, query_ids = encode(query_index, combination)
    if not len(candidates):
        raise ValueError("Empty candidate library")
    ranks, missing = [], 0
    for start in range(0, len(queries), batch_size):
        scores = queries[start:start + batch_size].float() @ candidates.float().T
        positive = query_ids[start:start + batch_size, None] == candidate_ids[None, :]
        for row, matched in zip(scores, positive):
            if not matched.any():
                missing += 1
                continue
            best = row.masked_fill(~matched, -torch.inf).max()
            first = int(((row == best) & matched).nonzero()[0])
            # Stable candidate ordering breaks ties; constant embeddings cannot score perfect recall.
            rank = 1 + int((row > best).sum()) + int((row[:first] == best).sum())
            ranks.append(rank)
    r = torch.tensor(ranks, dtype=torch.float32)
    denominator = len(queries)
    return {"spectra": combination, "queries": denominator, "ranked_queries": len(ranks),
            "missing_truth_candidates": missing, "candidates": len(candidates),
            "top1": float((r <= 1).sum() / max(1, denominator)),
            "top5": float((r <= 5).sum() / max(1, denominator)),
            "top10": float((r <= 10).sum() / max(1, denominator)),
            "mrr": float((1 / r).sum() / max(1, denominator)),
            "median_rank_present": float(r.median()) if len(r) else None,
            "identity": "InChIKey14; same-connectivity candidates are positives",
            "query_policy": "all requested spectra must be present; intersection differs by combination"}
