"""Selective prediction (accuracy-vs-coverage curve, AURC, and E-AURC)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def accuracy_coverage_curve(
    is_correct: np.ndarray,
    uncertainty_scores: np.ndarray,
    coverages: Sequence[float] | None = None,
) -> dict[str, list[float]]:
    """Compute selective accuracy and risk by abstaining on highest-uncertainty items."""
    corr = np.asarray(is_correct, dtype=np.float64)
    unc = np.asarray(uncertainty_scores, dtype=np.float64)
    if len(corr) == 0:
        return {"coverage": [], "accuracy": [], "risk": []}

    order = np.argsort(unc, kind="mergesort")  # lowest uncertainty kept first
    corr_sorted = corr[order]
    n = len(corr)
    if coverages is None:
        ks = np.arange(1, n + 1)
    else:
        ks = np.array([max(1, min(n, int(round(c * n)))) for c in coverages], dtype=int)
        ks = np.unique(ks)

    cov_list: list[float] = []
    acc_list: list[float] = []
    risk_list: list[float] = []
    for k in ks:
        acc = float(np.mean(corr_sorted[:k]))
        cov_list.append(float(k / n))
        acc_list.append(acc)
        risk_list.append(1.0 - acc)
    return {"coverage": cov_list, "accuracy": acc_list, "risk": risk_list}


def compute_aurc(is_correct: np.ndarray, uncertainty_scores: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better)."""
    curve = accuracy_coverage_curve(is_correct, uncertainty_scores)
    if not curve["risk"]:
        return float("nan")
    return float(np.mean(curve["risk"]))


def compute_eaurc(is_correct: np.ndarray, uncertainty_scores: np.ndarray) -> float:
    """Excess AURC = AURC - optimal oracle AURC (lower is better, >= 0)."""
    corr = np.asarray(is_correct, dtype=np.float64)
    if len(corr) == 0:
        return float("nan")
    aurc = compute_aurc(corr, uncertainty_scores)
    oracle_unc = 1.0 - corr  # perfect ranking: wrong items get highest uncertainty
    oracle_aurc = compute_aurc(corr, oracle_unc)
    return float(max(0.0, aurc - oracle_aurc))
