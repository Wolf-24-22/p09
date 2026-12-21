"""Tests for eval.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import (
    compute_auprc,
    compute_auroc,
    compute_brier,
    compute_cost_comparison,
    compute_ece,
    compute_tpr_at_fpr,
    evaluate_detector_suite,
)


def test_detection_and_calibration_metrics() -> None:
    y = np.array([0] * 40 + [1] * 40)
    s = np.concatenate([np.linspace(0.0, 0.4, 40), np.linspace(0.6, 1.0, 40)])
    assert compute_auroc(y, s) == pytest.approx(1.0)
    assert compute_auprc(y, s) == pytest.approx(1.0)
    tpr, thr, fpr = compute_tpr_at_fpr(y, s, target_fpr=0.05)
    assert tpr == pytest.approx(1.0) and fpr <= 0.05

    p_perfect = y.astype(float)
    assert compute_brier(y, p_perfect) == pytest.approx(0.0)
    assert compute_ece(y, p_perfect) == pytest.approx(0.0)

    # Single-class guard
    assert np.isnan(compute_auroc(np.zeros(5), np.arange(5)))


def test_cost_comparison_and_suite() -> None:
    cost = compute_cost_comparison(hidden_size=2048, avg_tokens=16.0, model_params_b=3.0, se_k=8)
    assert cost["probe_latency_ms_per_token"] >= 0.0
    assert cost["se_flops_ratio_vs_probe"] > 1e5

    qids = [f"q{i}" for i in range(40)]
    y = np.array([0] * 20 + [1] * 20)
    s = np.concatenate([np.linspace(0.0, 0.4, 20), np.linspace(0.5, 1.0, 20)])
    rows = evaluate_detector_suite(qids, y, {"probe": s}, {"probe": s}, n_boot=50)
    assert len(rows) == 1 and rows[0]["auroc"] == pytest.approx(1.0)
