"""Detached, exact per-batch mask diagnostics across all participating ranks."""
from __future__ import annotations

import torch
import torch.distributed as dist


DIAGNOSTIC_FIELDS = (
    "status", "group_count", "hidden_group_count", "hidden_signal_fraction",
    "grid_fraction", "total_signal", "target_group_count",
)
SKIP_REASONS = (
    "no_signal", "single_group", "no_feasible_budget", "retry_exhausted",
    "nonfinite", "complexity_limit",
)


@torch.no_grad()
def summarize_mask_diagnostics(diagnostics, device, *, distributed=False):
    """Gather observed rows, including empty ranks, then compute exact summaries.

    All ranks must call once in the same modality order. ``distributed=False``
    is also used by rank-zero-only internal monitoring. Quantiles are over
    eligible observations in this batch, never averages of per-rank quantiles.
    With no eligible observations, conditional statistics are zero placeholders;
    ``eligible_count=0`` explicitly marks them undefined.
    """
    if diagnostics is None:
        rows = torch.empty((0, len(DIAGNOSTIC_FIELDS)), device=device, dtype=torch.float64)
    else:
        fields = [diagnostics[key].detach().to(device=device, dtype=torch.float64)
                  for key in DIAGNOSTIC_FIELDS]
        if any(value.ndim != 1 or value.shape != fields[0].shape for value in fields):
            raise ValueError("Mask diagnostic fields must be equal-length per-observation vectors")
        rows = torch.stack(fields, dim=1)
    if distributed:
        local_size = torch.tensor([len(rows)], device=device, dtype=torch.long)
        sizes = [torch.zeros_like(local_size) for _ in range(dist.get_world_size())]
        dist.all_gather(sizes, local_size)
        sizes = [int(size.item()) for size in sizes]
        maximum = max(sizes)
        if maximum:
            padded = torch.zeros((maximum, rows.shape[1]), device=device, dtype=rows.dtype)
            padded[:len(rows)] = rows
            parts = [torch.empty_like(padded) for _ in sizes]
            dist.all_gather(parts, padded)
            rows = torch.cat([part[:size] for part, size in zip(parts, sizes)], dim=0)
    status = rows[:, 0].long()
    if ((status < 0) | (status > len(SKIP_REASONS))).any():
        raise ValueError("Unknown peak-mask diagnostic status")
    eligible = status == 0
    n = int(eligible.sum().item())
    count = len(rows)
    report = {
        "observed_count": count, "eligible_count": n,
        "eligibility_rate": n / count if count else 0.,
        "group_count_mean_observed": float(rows[:, 1].mean()) if count else 0.,
    }
    for code, reason in enumerate(SKIP_REASONS, 1):
        report["skipped_" + reason] = int((status == code).sum().item())
    conditional = (
        "group_count_mean_eligible", "hidden_group_count_mean",
        "target_group_count_mean", "hidden_group_fraction_sample_mean",
        "hidden_signal_fraction_sample_mean", "hidden_signal_fraction_signal_weighted",
        "hidden_signal_fraction_p50", "hidden_signal_fraction_p90",
        "hidden_signal_fraction_p95", "hidden_signal_fraction_p99",
        "hidden_signal_fraction_max", "visible_signal_fraction_min",
        "grid_fraction_sample_mean", "grid_fraction_p95",
    )
    report.update({key: 0. for key in conditional})
    if n:
        selected = rows[eligible]
        if not torch.isfinite(selected).all():
            raise ValueError("Eligible mask diagnostic rows must be finite")
        groups, hidden_groups = selected[:, 1], selected[:, 2]
        signal, grid, total_signal, target = (selected[:, index] for index in (3, 4, 5, 6))
        if ((groups < 2) | (hidden_groups < 1) | (hidden_groups >= groups)
                | (signal <= 0) | (signal >= 1) | (total_signal <= 0)).any():
            raise ValueError("Eligible peak-mask diagnostics violate visible/hidden signal invariants")
        quantiles = torch.quantile(signal, signal.new_tensor([.5, .9, .95, .99])).tolist()
        report.update(
            group_count_mean_eligible=float(groups.mean()),
            hidden_group_count_mean=float(hidden_groups.mean()),
            target_group_count_mean=float(target.mean()),
            hidden_group_fraction_sample_mean=float((hidden_groups / groups).mean()),
            hidden_signal_fraction_sample_mean=float(signal.mean()),
            hidden_signal_fraction_signal_weighted=float((signal * total_signal).sum() / total_signal.sum()),
            hidden_signal_fraction_max=float(signal.max()),
            visible_signal_fraction_min=float(1 - signal.max()),
            grid_fraction_sample_mean=float(grid.mean()),
            grid_fraction_p95=float(torch.quantile(grid, .95)),
        )
        for key, value in zip(("p50", "p90", "p95", "p99"), quantiles):
            report["hidden_signal_fraction_" + key] = value
    assert report["observed_count"] == report["eligible_count"] + sum(
        report["skipped_" + reason] for reason in SKIP_REASONS)
    return report
