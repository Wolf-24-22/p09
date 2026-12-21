"""Tests for eval.stats."""

from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import compute_auroc
from eval.stats import (
    aggregate_across_seeds,
    cluster_bootstrap_ci,
    paired_cluster_bootstrap_diff,
)


def test_cluster_bootstrap_ci_and_paired_diff() -> None:
    rng = np.random.default_rng(0)
    qids = [f"q{i // 2}" for i in range(120)]
    y = rng.integers(0, 2, size=120)
    good = y.astype(float) + rng.normal(0, 0.25, size=120)
    noisy = rng.normal(0, 1.0, size=120)

    ci = cluster_bootstrap_ci(qids, y, good, compute_auroc, n_boot=100, seed=42)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
    assert ci["point"] > 0.90

    diff = paired_cluster_bootstrap_diff(qids, y, good, noisy, compute_auroc, n_boot=100, seed=42)
    assert diff["diff"] > 0.30 and diff["ci_low"] > 0.0 and diff["p_value"] < 0.05


def test_aggregate_across_seeds() -> None:
    agg = aggregate_across_seeds([0.6, 0.7, 0.8])
    assert agg["mean"] == pytest.approx(0.7)
    assert agg["min"] == pytest.approx(0.6)
    assert agg["max"] == pytest.approx(0.8)
