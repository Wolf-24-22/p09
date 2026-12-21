"""Tests for eval.noise_exp (D3 noise robustness & weak supervision)."""

from __future__ import annotations

import numpy as np

from eval.noise_exp import run_noise_robustness_experiment


def test_noise_robustness_and_weak_supervision() -> None:
    rng = np.random.default_rng(3)
    y_tr = rng.integers(0, 2, size=100)
    X_tr = rng.standard_normal((100, 10)) + (y_tr[:, None] * 2.5 - 1.25)
    y_dv = rng.integers(0, 2, size=80)
    X_dv = rng.standard_normal((80, 10)) + (y_dv[:, None] * 2.5 - 1.25)
    se_tr = y_tr.astype(float) * 1.4 + 0.1

    res = run_noise_robustness_experiment(
        X_tr, y_tr, X_dv, y_dv,
        noise_rates=[0.0, 0.2, 0.3],
        seeds=[42, 43],
        y_train_em_only=y_tr,
        se_train=se_tr,
        audit_noise_rate=0.08,
    )
    assert res["audit_noise_rate"] == 0.08
    names = {r["supervision"] for r in res["rows"]}
    assert names == {"gold_noisy", "em_only", "se_ridge_weak", "se_binary_weak"}
    clean_auc = next(r["mean_auroc"] for r in res["rows"] if r["supervision"] == "gold_noisy" and r["noise_rate"] == 0.0)
    assert clean_auc > 0.90
