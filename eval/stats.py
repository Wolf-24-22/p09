"""Cluster bootstrap confidence intervals, paired bootstrap diffs, and seed aggregation."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def _group_indices(question_ids: Sequence[str]) -> tuple[list[str], list[np.ndarray]]:
    order: dict[str, list[int]] = {}
    for idx, qid in enumerate(question_ids):
        order.setdefault(str(qid), []).append(idx)
    keys = list(order.keys())
    groups = [np.asarray(order[k], dtype=int) for k in keys]
    return keys, groups


def cluster_bootstrap_ci(
    question_ids: Sequence[str],
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute a 95% (default) bootstrap CI clustered by ``question_id``.

    Clustering by question avoids understating uncertainty when multiple tokens
    or repeated observations originate from the same question. Single-class
    resamples are skipped gracefully.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    point = float(metric_fn(y, s))
    _, groups = _group_indices(question_ids)
    n_clusters = len(groups)
    if n_clusters < 2 or n_boot <= 0:
        return {"point": point, "ci_low": point, "ci_high": point, "n_valid_boot": 0}

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[c] for c in chosen])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        val = float(metric_fn(yb, s[idx]))
        if np.isfinite(val):
            boot_vals.append(val)

    if not boot_vals:
        return {"point": point, "ci_low": point, "ci_high": point, "n_valid_boot": 0}

    arr = np.asarray(boot_vals, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2.0))
    hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {"point": point, "ci_low": lo, "ci_high": hi, "n_valid_boot": len(boot_vals)}


def paired_cluster_bootstrap_diff(
    question_ids: Sequence[str],
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster bootstrap for ``metric(A) - metric(B)`` on identical questions."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    diff = float(metric_fn(y, sa) - metric_fn(y, sb))
    _, groups = _group_indices(question_ids)
    n_clusters = len(groups)
    if n_clusters < 2 or n_boot <= 0:
        return {"diff": diff, "ci_low": diff, "ci_high": diff, "p_value": 1.0, "n_valid_boot": 0}

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[c] for c in chosen])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        va = float(metric_fn(yb, sa[idx]))
        vb = float(metric_fn(yb, sb[idx]))
        if np.isfinite(va) and np.isfinite(vb):
            diffs.append(va - vb)

    if not diffs:
        return {"diff": diff, "ci_low": diff, "ci_high": diff, "p_value": 1.0, "n_valid_boot": 0}

    arr = np.asarray(diffs, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2.0))
    hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff": diff,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_val,
        "n_valid_boot": len(diffs),
    }


def aggregate_across_seeds(values: Sequence[float]) -> dict[str, float]:
    """Summarize a metric across random seeds."""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
