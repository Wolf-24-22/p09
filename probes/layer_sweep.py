"""Layer, feature-mode, and regularization sweeps selected strictly on DEV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from probes.features import FEATURE_SPECS, build_feature_matrix
from probes.logreg import L2LogisticProbe


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _safe_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))


@dataclass
class SweepEntry:
    layer_idx: int
    layer_pos: int
    feature_mode: str
    streaming_valid: bool
    C: float
    mean_auroc: float
    std_auroc: float
    mean_brier: float


def run_dev_layer_sweep(
    activations: dict[str, dict[str, Any]],
    layers: list[int],
    train_ids: list[str],
    y_train: np.ndarray,
    dev_ids: list[str],
    y_dev: np.ndarray,
    feature_modes: list[str],
    c_grid: list[float],
    seeds: list[int],
    streaming_only_for_best: bool = False,
) -> tuple[list[SweepEntry], SweepEntry]:
    """Sweep ``(layer, feature_mode, C)`` across ``seeds`` and pick best on DEV only.

    Selection criterion: highest mean DEV AUROC (tie-break: lowest mean Brier).
    """
    entries: list[SweepEntry] = []
    for layer_pos, layer_idx in enumerate(layers):
        for mode in feature_modes:
            X_tr = build_feature_matrix(activations, train_ids, layer_pos, mode)
            X_dv = build_feature_matrix(activations, dev_ids, layer_pos, mode)
            sv = bool(FEATURE_SPECS[mode].streaming_valid)
            for c_val in c_grid:
                aurocs: list[float] = []
                briers: list[float] = []
                for seed in seeds:
                    probe = L2LogisticProbe(C=c_val, seed=seed).fit(X_tr, y_train)
                    probs = probe.predict_proba(X_dv)
                    aurocs.append(_safe_auroc(y_dev, probs))
                    briers.append(_safe_brier(y_dev, probs))
                entries.append(
                    SweepEntry(
                        layer_idx=int(layer_idx),
                        layer_pos=int(layer_pos),
                        feature_mode=mode,
                        streaming_valid=sv,
                        C=float(c_val),
                        mean_auroc=float(np.mean(aurocs)),
                        std_auroc=float(np.std(aurocs)),
                        mean_brier=float(np.mean(briers)),
                    )
                )

    pool = [e for e in entries if e.streaming_valid] if streaming_only_for_best else entries
    if not pool:
        pool = entries
    best = max(pool, key=lambda e: (round(e.mean_auroc, 6), -e.mean_brier))
    return entries, best
