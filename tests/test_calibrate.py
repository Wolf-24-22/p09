"""Tests for probes.calibrate (Platt & Isotonic reduce Brier on overconfident scores)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

from probes.calibrate import PlattCalibrator, fit_calibrator, oof_calibrate_predictions


def test_calibration_improves_overconfident_probs(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n = 300
    true_p = rng.uniform(0.2, 0.8, size=n)
    y = rng.binomial(1, true_p)
    # Systematically overconfident predictions (pushed toward 0 and 1).
    overconf = np.where(true_p > 0.5, 0.97, 0.03)
    raw_brier = brier_score_loss(y, overconf)

    platt = fit_calibrator("platt", overconf, y)
    p_platt = platt.transform(overconf)
    assert brier_score_loss(y, p_platt) < raw_brier

    iso = fit_calibrator("isotonic", overconf, y)
    p_iso = iso.transform(overconf)
    assert brier_score_loss(y, p_iso) < raw_brier

    saved = platt.save(tmp_path / "platt.json")
    reloaded = PlattCalibrator.load(saved)
    np.testing.assert_allclose(reloaded.transform(overconf), p_platt, atol=1e-6)


def test_oof_calibrate_predictions_returns_valid_probs_and_calibrator() -> None:
    rng = np.random.default_rng(7)
    true_p = rng.uniform(0.15, 0.85, size=200)
    y = rng.binomial(1, true_p)
    overconf = np.where(true_p > 0.5, 0.96, 0.04)
    groups = [f"g_{i // 2}" for i in range(200)]

    oof_p, full_cal = oof_calibrate_predictions("platt", overconf, y, groups=groups, n_splits=5, seed=42)
    assert oof_p.shape == (200,)
    assert np.all((oof_p >= 0.0) & (oof_p <= 1.0))
    assert brier_score_loss(y, oof_p) < brier_score_loss(y, overconf)
    full_p = full_cal.transform(overconf)
    assert full_p.shape == (200,)
    assert np.all((full_p >= 0.0) & (full_p <= 1.0))
