"""Signal-budgeted raw NMR corruption with explicit, versioned diagnostics.

The detector uses thresholded *input values*, not any learned representation.
A group is the connected above-threshold support plus its declared protection
border.  This is an operational mask group, not a chemical assignment.  In
particular, it does not claim to recover multiplet identities or nuclei.

One detached batch is copied to CPU for variable-length connected-component
work, then masks/diagnostics are copied back in batches.  No per-pixel CUDA
scalar reads, scipy dependency, persistent input cache or input mutation is
introduced.  Random draws use the checkpointed torch CPU generator only.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import torch


SPARSE_NMR_MODALITIES = frozenset({"h_nmr", "c_nmr", "hsqc"})
PEAK_CLUSTER_KINDS = frozenset({'peak_cluster_budget_v1', 'peak_cluster_no_signal_budget_v1'})
PEAK_CLUSTER_STATUS = {
    0: "eligible",
    1: "no_signal",
    2: "single_group",
    3: "no_feasible_budget",
    4: "retry_exhausted",
    5: "nonfinite_input",
    6: "complexity_limit",
}

_DEFAULTS = {
    "signal_threshold": 0.05,
    "min_visible_signal_fraction": 0.5,
    "min_visible_groups": 1,
    "group_gap_bins": 0,
    "protect_bins": 0,
    "jitter_bins": 1,
    "min_region_bins": 1,
    "max_attempts": 24,
    "max_active_points": 65536,
    "max_groups": 512,
}


def _integer(value, field, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return int(value)


def _axes(value, dimensions, field):
    values = [value] * dimensions if isinstance(value, Integral) else value
    if not isinstance(values, (tuple, list)) or len(values) != dimensions:
        raise ValueError(f"{field} must be an integer or {dimensions} integers")
    return tuple(_integer(v, field, 0) for v in values)


def validate_local_mask_policy(name, policy=None):
    """Validate before model work; return a fresh normalized policy mapping.

    Settings belong to ``training.local_mask_policies[modality]``.  The raw
    modality spec is deliberately not consulted for an implicit second policy.
    """
    if policy is None:
        return {"kind": "legacy_v1"}
    if not isinstance(policy, dict):
        raise ValueError("A local mask policy must be a mapping or None")
    kind = policy.get("kind")
    if kind == "legacy_v1":
        if set(policy) != {"kind"}:
            raise ValueError("legacy_v1 does not accept sparse-mask parameters")
        return {"kind": kind}
    if kind not in PEAK_CLUSTER_KINDS:
        raise ValueError(f"Unknown local mask policy: {kind!r}")
    if name not in SPARSE_NMR_MODALITIES:
        raise ValueError("peak_cluster_budget_v1 supports only h_nmr, c_nmr and hsqc")
    unknown = set(policy) - {"kind", *_DEFAULTS}
    if unknown:
        raise ValueError(f"Unknown peak-cluster mask parameters: {sorted(unknown)}")
    result = {**_DEFAULTS, **policy}
    dimensions = 2 if name == "hsqc" else 1
    for field in ("group_gap_bins", "protect_bins", "jitter_bins", "min_region_bins"):
        result[field] = _axes(result[field], dimensions, field)
    if min(result["min_region_bins"]) < 1:
        raise ValueError("min_region_bins must be >= 1 on every axis")
    for field in ("signal_threshold", "min_visible_signal_fraction"):
        value = result[field]
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{field} must be finite")
        result[field] = float(value)
    if not 0 < result["signal_threshold"] < 1:
        raise ValueError("signal_threshold must lie strictly between 0 and 1")
    if kind == 'peak_cluster_no_signal_budget_v1':
        if result['min_visible_signal_fraction'] != 0:
            raise ValueError('No-budget ablation must explicitly set min_visible_signal_fraction=0')
    elif not 0.5 <= result["min_visible_signal_fraction"] < 1:
        raise ValueError("min_visible_signal_fraction must be at least 0.5 and below 1")
    for field in ("min_visible_groups", "max_attempts", "max_active_points", "max_groups"):
        result[field] = _integer(result[field], field, 1)
    return result


class _ComplexityLimit(Exception):
    pass


def _component_boxes(active, gaps, max_groups):
    """Run-length connected components, including anisotropic empty-bin gaps.

    In 1D, consecutive active coordinates join if there are at most ``gap``
    empty bins between them.  In 2D the rule is coordinate-wise: active pixels
    join when their row/column distances are <= gap+1 (8-neighbour at gap=0).
    Row runs keep this efficient for dense, connected cross-peak footprints.
    """
    coordinates = np.argwhere(active)
    if active.ndim == 1:
        points = coordinates[:, 0]
        starts = np.r_[0, np.flatnonzero(np.diff(points) > gaps[0] + 1) + 1]
        ends = np.r_[starts[1:] - 1, len(points) - 1]
        if len(starts) > max_groups:
            raise _ComplexityLimit
        return np.stack((points[starts], points[ends] + 1), axis=1)[:, None, :]

    rows, columns = coordinates.T
    breaks = np.flatnonzero((np.diff(rows) != 0) | (np.diff(columns) > gaps[1] + 1)) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks - 1, len(rows) - 1]
    runs = np.stack((rows[starts], columns[starts], columns[ends]), axis=1)
    parent = list(range(len(runs)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    rows_to_runs = {}
    for index, (row, left, right) in enumerate(runs):
        for previous_row in range(max(0, int(row) - gaps[0] - 1), int(row)):
            prior = rows_to_runs.get(previous_row)
            if prior is None:
                continue
            # Sorted disjoint row runs allow binary selection, avoiding the
            # quadratic scan over all earlier pixels/components.
            indices, prior_left, prior_right = prior
            low = np.searchsorted(prior_right, left - gaps[1] - 1, side="left")
            high = np.searchsorted(prior_left, right + gaps[1] + 1, side="right")
            for previous_index in indices[low:high]:
                current_root, previous_root = find(index), find(int(previous_index))
                if current_root != previous_root:
                    parent[current_root] = previous_root
        # A row is registered as a sorted array only when its last run has
        # been visited, so a component is never spuriously joined to itself.
        if index + 1 == len(runs) or runs[index + 1, 0] != row:
            first = int(np.searchsorted(runs[:, 0], row, side="left"))
            ids = np.arange(first, index + 1)
            rows_to_runs[int(row)] = (ids, runs[ids, 1], runs[ids, 2])
    roots = np.array([find(i) for i in range(len(runs))], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    count = int(labels.max()) + 1
    if count > max_groups:
        raise _ComplexityLimit
    lower = np.full((count, 2), np.iinfo(np.int64).max, dtype=np.int64)
    upper = np.zeros((count, 2), dtype=np.int64)
    np.minimum.at(lower[:, 0], labels, runs[:, 0])
    np.minimum.at(lower[:, 1], labels, runs[:, 1])
    np.maximum.at(upper[:, 0], labels, runs[:, 0] + 1)
    np.maximum.at(upper[:, 1], labels, runs[:, 2] + 1)
    boxes = np.stack((lower, upper), axis=-1)
    order = np.lexsort(tuple(lower[:, axis] for axis in reversed(range(2))))
    return boxes[order]


def _intersects(box, boxes):
    return ((boxes[:, :, 0] < box[:, 1]) & (boxes[:, :, 1] > box[:, 0])).all(axis=1)


def _protected_boxes(active, policy):
    boxes = _component_boxes(active, policy["group_gap_bins"], policy["max_groups"])
    border = np.asarray(policy["protect_bins"], dtype=np.int64)
    shape = np.asarray(active.shape, dtype=np.int64)
    boxes[:, :, 0] = np.maximum(0, boxes[:, :, 0] - border)
    boxes[:, :, 1] = np.minimum(shape, boxes[:, :, 1] + border)
    # Windows have a declared minimum footprint, rather than revealing a
    # binary C peak by drawing the mask exactly on its one occupied pixel.
    minimum = np.minimum(shape, np.asarray(policy["min_region_bins"], dtype=np.int64))
    width = np.maximum(boxes[:, :, 1] - boxes[:, :, 0], minimum)
    start = boxes[:, :, 0] - (width - (boxes[:, :, 1] - boxes[:, :, 0])) // 2
    start = np.minimum(np.maximum(start, 0), shape - width)
    boxes[:, :, 0], boxes[:, :, 1] = start, start + width
    # Merge intersecting protection rectangles transitively.  A mask therefore
    # cannot slice an unselected component's protected support, including when
    # a 2D bounding rectangle encloses another disconnected cross-peak.
    while True:
        remaining = [box for box in boxes]
        groups = []
        merged = False
        while remaining:
            box = remaining.pop(0).copy()
            while remaining:
                other = np.stack(remaining)
                hits = _intersects(box, other)
                if not hits.any():
                    break
                merged = True
                box[:, 0] = np.minimum(box[:, 0], other[hits, :, 0].min(axis=0))
                box[:, 1] = np.maximum(box[:, 1], other[hits, :, 1].max(axis=0))
                remaining = [candidate for i, candidate in enumerate(remaining) if not hits[i]]
            groups.append(box)
        boxes = np.stack(groups)
        # A later merged 2D rectangle can grow around a group finalized early
        # in the pass.  Recheck to a fixed point, not just transitive pixel
        # connectivity, so all final protection rectangles are disjoint.
        if not merged:
            return boxes


def peak_cluster_boxes(name, signal, spec, policy):
    """Return deterministic protection boxes [group, axis, (start, stop)].

    ``signal`` must already be abs(raw)-min(abs(raw)), in raw input grid units.
    Boxes are left-closed/right-open; thresholding uses the global signal max.
    No RNG is consumed.  ``spec`` is accepted to share the public mask API,
    without changing or interpreting the original model/data spec.
    """
    del spec
    resolved = validate_local_mask_policy(name, policy)
    if resolved["kind"] not in PEAK_CLUSTER_KINDS:
        raise ValueError("peak_cluster_boxes requires peak_cluster_budget_v1")
    array = np.asarray(signal)
    dimensions = 2 if name == "hsqc" else 1
    if array.ndim != dimensions or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("signal must be finite, nonnegative and match modality dimensions")
    active = array > float(array.max(initial=0)) * resolved["signal_threshold"]
    count = int(np.count_nonzero(active))
    if count == 0:
        return np.zeros((0, dimensions, 2), dtype=np.int64)
    if count > resolved["max_active_points"]:
        raise _ComplexityLimit("too many active raw positions")
    return _protected_boxes(active, resolved)


def _slice(box):
    return tuple(slice(int(start), int(stop)) for start, stop in box)


def _integral(signal):
    total = signal.astype(np.float64, copy=False)
    for axis in range(signal.ndim):
        total = total.cumsum(axis=axis)
    return np.pad(total, ((1, 0),) * signal.ndim)


def _box_signal(integral, box):
    if len(box) == 1:
        start, stop = box[0]
        return float(integral[stop] - integral[start])
    (top, bottom), (left, right) = box
    return float(integral[bottom, right] - integral[top, right]
                 - integral[bottom, left] + integral[top, left])


@torch.no_grad()
def sample_peak_cluster_mask(name, data, fraction, spec, policy):
    """Return raw mask, eligible samples, and same-device [batch] diagnostics.

    All ineligible samples have an entirely false mask and zero hidden/grid
    fractions.  Their status/group_count still explains the failed view.  The
    signal budget includes sub-threshold signal/tails, not just detected peaks.
    """
    if not isinstance(fraction, Real) or not 0 < fraction < 1:
        raise ValueError("Local mask fraction must be strictly between zero and one")
    policy = validate_local_mask_policy(name, policy)
    if policy["kind"] not in PEAK_CLUSTER_KINDS:
        raise ValueError("sample_peak_cluster_mask requires peak_cluster_budget_v1")
    values = data["values"]
    dimensions = 2 if name == "hsqc" else 1
    if values.ndim != dimensions + 2 or values.shape[1] != 1:
        raise ValueError("Sparse NMR values must have shape [batch,1,*raw_grid]")
    raw = values.detach().to(dtype=torch.float32, device="cpu").numpy()
    masks = np.zeros(raw.shape, dtype=np.bool_)
    batch = len(raw)
    integer_fields = ("status", "group_count", "hidden_group_count", "target_group_count",
                      "visible_group_count", "masked_area", "active_count")
    float_fields = ("hidden_signal_fraction", "visible_signal_fraction", "grid_fraction", "total_signal")
    diagnostics = {key: np.zeros(batch, dtype=np.int64) for key in integer_fields}
    diagnostics.update({key: np.zeros(batch, dtype=np.float32) for key in float_fields})
    eligible = np.zeros(batch, dtype=np.bool_)
    maximum_hidden = 1.0 - policy["min_visible_signal_fraction"]
    # Only a roundoff-scale tolerance is used in the exact float64 final check.
    for index in range(batch):
        sample = raw[index, 0]
        if not np.isfinite(sample).all():
            diagnostics["status"][index] = 5
            continue
        signal = np.abs(sample)
        signal = signal - signal.min()
        total = float(signal.sum(dtype=np.float64))
        diagnostics["total_signal"][index] = total
        if total <= 0:
            diagnostics["status"][index] = 1
            continue
        diagnostics["visible_signal_fraction"][index] = 1.0
        active = signal > float(signal.max()) * policy["signal_threshold"]
        active_count = int(np.count_nonzero(active))
        diagnostics["active_count"][index] = active_count
        if not active_count:
            diagnostics["status"][index] = 1
            continue
        try:
            if active_count > policy["max_active_points"]:
                raise _ComplexityLimit
            boxes = _protected_boxes(active, policy)
        except _ComplexityLimit:
            diagnostics["status"][index] = 6
            continue
        count = len(boxes)
        diagnostics["group_count"][index] = count
        diagnostics["visible_group_count"][index] = count
        if count <= policy["min_visible_groups"]:
            diagnostics["status"][index] = 2 if count == 1 else 3
            continue
        target = max(1, min(count - policy["min_visible_groups"], round(count * fraction)))
        diagnostics["target_group_count"][index] = target
        integral = _integral(signal)
        tolerance = np.finfo(np.float64).eps * max(total, 1.0) * 16
        budget = total * maximum_hidden
        group_signal = np.array([_box_signal(integral, box) for box in boxes])
        feasible = np.flatnonzero(group_signal <= budget + tolerance)
        if not len(feasible):
            diagnostics["status"][index] = 3
            continue
        shape = np.asarray(signal.shape, dtype=np.int64)
        jitter = np.asarray(policy["jitter_bins"], dtype=np.int64)
        # Target group count is soft: try the sampled order and accept as many
        # whole groups as the hard budgets allow, but never an empty mask.
        for _ in range(policy["max_attempts"]):
            order = torch.randperm(count, device="cpu").numpy()
            candidate = np.zeros(signal.shape, dtype=np.bool_)
            chosen = np.zeros(count, dtype=np.bool_)
            masked_signal = 0.0
            for group in order:
                if chosen.sum() >= target:
                    break
                if group_signal[group] > budget + tolerance:
                    continue
                region = boxes[group].copy()
                for axis in range(dimensions):
                    offsets = torch.randint(int(jitter[axis]) + 1, (2,), device="cpu").numpy()
                    region[axis, 0] = max(0, region[axis, 0] - int(offsets[0]))
                    region[axis, 1] = min(shape[axis], region[axis, 1] + int(offsets[1]))
                hits = _intersects(region, boxes)
                # No partial cut or accidental hiding of any unselected group.
                hits[group] = False
                if (hits & ~chosen).any():
                    continue
                region_slice = _slice(region)
                new_signal = float(signal[region_slice][~candidate[region_slice]].sum(dtype=np.float64))
                if masked_signal + new_signal > budget + tolerance:
                    continue
                candidate[region_slice] = True
                chosen[group] = True
                masked_signal += new_signal
            if not chosen.any():
                continue
            # Audit exact union instead of trusting cumulative region estimates.
            hidden = float(signal[candidate].sum(dtype=np.float64))
            if hidden <= 0 or hidden > budget + tolerance:
                continue
            if count - int(chosen.sum()) < policy["min_visible_groups"]:
                continue
            masks[index, 0] = candidate
            eligible[index] = True
            diagnostics["hidden_group_count"][index] = int(chosen.sum())
            diagnostics["visible_group_count"][index] = count - int(chosen.sum())
            diagnostics["hidden_signal_fraction"][index] = hidden / total
            diagnostics["visible_signal_fraction"][index] = 1.0 - hidden / total
            diagnostics["masked_area"][index] = int(candidate.sum())
            diagnostics["grid_fraction"][index] = float(candidate.mean())
            break
        if not eligible[index]:
            diagnostics["status"][index] = 4
    device = values.device
    # Three batch transfers total (mask, integer block, floating block), rather
    # than a separate CUDA transfer/synchronization per diagnostic or sample.
    integer_block = np.stack([diagnostics[key] for key in integer_fields] + [eligible.astype(np.int64)])
    float_block = np.stack([diagnostics[key] for key in float_fields])
    integer_device = torch.from_numpy(integer_block).to(device=device)
    float_device = torch.from_numpy(float_block).to(device=device)
    output = {key: integer_device[i] for i, key in enumerate(integer_fields)}
    output.update({key: float_device[i] for i, key in enumerate(float_fields)})
    output["valid"] = integer_device[-1].bool()
    return torch.from_numpy(masks).to(device=device), output["valid"], output
