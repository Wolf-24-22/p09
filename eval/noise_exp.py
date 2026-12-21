"""D3: Label-noise robustness and weak-supervision comparison (Gold vs EM-only vs SE)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from data.noise import inject_label_noise
from eval.metrics import compute_auroc, compute_brier, compute_ece
from probes.logreg import L2LogisticProbe, SELinearProbe, SEWeakLogisticProbe


def run_noise_robustness_experiment(
    X_train: np.ndarray,
    y_train_clean: np.ndarray,
    X_dev: np.ndarray,
    y_dev_clean: np.ndarray,
    noise_rates: Sequence[float] = (0.0, 0.1, 0.2, 0.3),
    seeds: Sequence[int] = (42, 43, 44),
    C: float = 1.0,
    y_train_em_only: np.ndarray | None = None,
    se_train: np.ndarray | None = None,
    se_train_indices: Sequence[int] | None = None,
    audit_noise_rate: float | None = None,
) -> dict[str, Any]:
    """Evaluate degradation under train-only noise and compare weak supervision sources.

    DEV labels remain strictly CLEAN across all conditions.
    """
    y_tr = np.asarray(y_train_clean, dtype=int)
    y_dv = np.asarray(y_dev_clean, dtype=int)
    rows: list[dict[str, Any]] = []

    for rate in noise_rates:
        aurocs: list[float] = []
        briers: list[float] = []
        eces: list[float] = []
        for seed in seeds:
            y_noisy = inject_label_noise(y_tr, noise_rate=float(rate), seed=int(seed), mode="symmetric")
            probe = L2LogisticProbe(C=C, seed=int(seed)).fit(X_train, y_noisy)
            probs = probe.predict_proba(X_dev)
            aurocs.append(compute_auroc(y_dv, probs))
            briers.append(compute_brier(y_dv, probs))
            eces.append(compute_ece(y_dv, probs))
        rows.append(
            {
                "supervision": "gold_noisy",
                "noise_rate": float(rate),
                "mean_auroc": round(float(np.nanmean(aurocs)), 4),
                "std_auroc": round(float(np.nanstd(aurocs)), 4),
                "mean_brier": round(float(np.nanmean(briers)), 4),
                "mean_ece": round(float(np.nanmean(eces)), 4),
            }
        )

    if y_train_em_only is not None and len(y_train_em_only) == len(y_tr):
        em_aurocs: list[float] = []
        em_briers: list[float] = []
        em_eces: list[float] = []
        for seed in seeds:
            probe = L2LogisticProbe(C=C, seed=int(seed)).fit(X_train, np.asarray(y_train_em_only, dtype=int))
            probs = probe.predict_proba(X_dev)
            em_aurocs.append(compute_auroc(y_dv, probs))
            em_briers.append(compute_brier(y_dv, probs))
            em_eces.append(compute_ece(y_dv, probs))
        rows.append(
            {
                "supervision": "em_only",
                "noise_rate": float(np.mean(np.asarray(y_train_em_only, dtype=int) != y_tr)),
                "mean_auroc": round(float(np.nanmean(em_aurocs)), 4),
                "std_auroc": round(float(np.nanstd(em_aurocs)), 4),
                "mean_brier": round(float(np.nanmean(em_briers)), 4),
                "mean_ece": round(float(np.nanmean(em_eces)), 4),
            }
        )

    X_tr_se: np.ndarray | None = None
    se_arr: np.ndarray | None = None
    if se_train is not None and len(se_train) > 0:
        if se_train_indices is not None and len(se_train_indices) == len(se_train):
            X_tr_se = X_train[np.asarray(list(se_train_indices), dtype=int)]
            se_arr = np.asarray(se_train, dtype=np.float64)
        elif len(se_train) == len(y_tr):
            X_tr_se = X_train
            se_arr = np.asarray(se_train, dtype=np.float64)

    if X_tr_se is not None and se_arr is not None and len(se_arr) >= 2:
        se_reg = SELinearProbe(alpha=10.0).fit(X_tr_se, se_arr)
        reg_probs = se_reg.predict_proba(X_dev)
        rows.append(
            {
                "supervision": "se_ridge_weak",
                "noise_rate": float("nan"),
                "mean_auroc": round(compute_auroc(y_dv, reg_probs), 4),
                "std_auroc": 0.0,
                "mean_brier": round(compute_brier(y_dv, reg_probs), 4),
                "mean_ece": round(compute_ece(y_dv, reg_probs), 4),
            }
        )
        weak_aurocs: list[float] = []
        weak_briers: list[float] = []
        weak_eces: list[float] = []
        for seed in seeds:
            wp = SEWeakLogisticProbe(C=C, seed=int(seed)).fit_from_se(X_tr_se, se_arr)
            probs = wp.predict_proba(X_dev)
            weak_aurocs.append(compute_auroc(y_dv, probs))
            weak_briers.append(compute_brier(y_dv, probs))
            weak_eces.append(compute_ece(y_dv, probs))
        rows.append(
            {
                "supervision": "se_binary_weak",
                "noise_rate": float("nan"),
                "mean_auroc": round(float(np.nanmean(weak_aurocs)), 4),
                "std_auroc": round(float(np.nanstd(weak_aurocs)), 4),
                "mean_brier": round(float(np.nanmean(weak_briers)), 4),
                "mean_ece": round(float(np.nanmean(weak_eces)), 4),
            }
        )

    return {
        "rows": rows,
        "audit_noise_rate": audit_noise_rate,
    }
