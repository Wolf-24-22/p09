"""Core detection, calibration, threshold-at-FPR, and cost-comparison metrics."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from baselines.semantic_entropy import estimate_se_cost
from eval.stats import cluster_bootstrap_ci


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC, returning NaN when only one class is present."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute precision-recall AUC (average precision), returning NaN if degenerate."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def select_threshold_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.05,
) -> float:
    """Select the smallest threshold on negatives (y==0) achieving FPR <= target_fpr.

    Fit strictly on DEV; never tune this threshold on TEST.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("inf")
    max_fp = int(math.floor(target_fpr * len(neg)))
    if max_fp <= 0:
        return float(neg[-1] + 1e-12)
    # Candidate threshold strictly above the (len(neg) - max_fp - 1)-th negative.
    idx = len(neg) - max_fp - 1
    if idx < 0:
        return float(neg[0] - 1e-12)
    return float(neg[idx] + 1e-12)


def compute_tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.05,
    threshold: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(tpr, threshold, achieved_fpr)`` at the requested false-alarm rate."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    thr = select_threshold_at_fpr(y, s, target_fpr=target_fpr) if threshold is None else float(threshold)
    pos = s[y == 1]
    neg = s[y == 0]
    tpr = float(np.mean(pos >= thr)) if len(pos) > 0 else float("nan")
    fpr = float(np.mean(neg >= thr)) if len(neg) > 0 else float("nan")
    return tpr, thr, fpr


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score on probabilities clipped to [0, 1]."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(brier_score_loss(y, p))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_cost_comparison(
    hidden_size: int = 2048,
    avg_tokens: float = 16.0,
    model_params_b: float = 3.0,
    se_k: int = 8,
    use_nli: bool = True,
    probe_latency_ms_per_tok: float | None = None,
) -> dict[str, Any]:
    """Compare single-pass linear probe overhead vs k-sample Semantic Entropy."""
    if probe_latency_ms_per_tok is None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((256, hidden_size)).astype(np.float32)
        w = rng.standard_normal(hidden_size).astype(np.float32)
        mean = np.zeros(hidden_size, dtype=np.float32)
        scale = np.ones(hidden_size, dtype=np.float32)
        # Warmup
        _ = ((x - mean) / scale) @ w
        t0 = time.perf_counter()
        n_iters = 20
        for _ in range(n_iters):
            _ = ((x - mean) / scale) @ w
        elapsed = time.perf_counter() - t0
        probe_latency_ms_per_tok = (elapsed * 1000.0) / (n_iters * 256.0)

    se_est = estimate_se_cost(
        n_questions=1,
        k=se_k,
        avg_tokens=avg_tokens,
        model_params_b=model_params_b,
        use_nli=use_nli,
    )
    probe_flops_per_tok = 2.0 * float(hidden_size)
    probe_flops_per_q = probe_flops_per_tok * avg_tokens
    se_flops_per_q = float(se_est["estimated_total_tflops"]) * 1e12

    return {
        "hidden_size": int(hidden_size),
        "avg_tokens": float(avg_tokens),
        "model_params_b": float(model_params_b),
        "se_k": int(se_k),
        "probe_flops_per_token": probe_flops_per_tok,
        "probe_flops_per_question": probe_flops_per_q,
        "probe_latency_ms_per_token": round(float(probe_latency_ms_per_tok), 6),
        "probe_latency_ms_per_question": round(float(probe_latency_ms_per_tok) * avg_tokens, 4),
        "se_flops_per_question": round(se_flops_per_q, 1),
        "se_extra_generations": int(se_k),
        "se_flops_ratio_vs_probe": round(se_flops_per_q / max(probe_flops_per_q, 1.0), 1),
        "se_estimated_t4_sec_per_question": round(float(se_est["estimated_t4_minutes"]) * 60.0, 3),
    }


def evaluate_detector_suite(
    question_ids: Sequence[str],
    y_true: np.ndarray,
    scores_by_method: dict[str, np.ndarray],
    probs_by_method: dict[str, np.ndarray] | None = None,
    target_fpr: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate all detectors on identical questions with 95% cluster bootstrap CIs."""
    y = np.asarray(y_true, dtype=int)
    rows: list[dict[str, Any]] = []
    for name, raw_scores in scores_by_method.items():
        s = np.asarray(raw_scores, dtype=np.float64)
        auroc_ci = cluster_bootstrap_ci(question_ids, y, s, compute_auroc, n_boot=n_boot, seed=seed)
        auprc_ci = cluster_bootstrap_ci(question_ids, y, s, compute_auprc, n_boot=n_boot, seed=seed)
        tpr, thr, achieved_fpr = compute_tpr_at_fpr(y, s, target_fpr=target_fpr)

        row: dict[str, Any] = {
            "method": name,
            "auroc": round(auroc_ci["point"], 4),
            "auroc_ci_low": round(auroc_ci["ci_low"], 4),
            "auroc_ci_high": round(auroc_ci["ci_high"], 4),
            "auprc": round(auprc_ci["point"], 4),
            "auprc_ci_low": round(auprc_ci["ci_low"], 4),
            "auprc_ci_high": round(auprc_ci["ci_high"], 4),
            "tpr_at_5fpr": round(tpr, 4),
            "achieved_fpr": round(achieved_fpr, 4),
            "threshold_at_5fpr": round(thr, 6) if math.isfinite(thr) else thr,
        }
        if probs_by_method and name in probs_by_method:
            p = np.asarray(probs_by_method[name], dtype=np.float64)
            row["ece"] = round(compute_ece(y, p), 4)
            row["brier"] = round(compute_brier(y, p), 4)
        else:
            row["ece"] = float("nan")
            row["brier"] = float("nan")
        rows.append(row)
    return rows
