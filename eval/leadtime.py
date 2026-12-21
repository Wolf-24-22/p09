"""D1: Streaming-valid early-warning lead-time analysis.

LEAD-TIME DEFINITION (for viva explanation):
- Only ``streaming_valid=True`` features (``pre_gen``, ``token_raw``,
  ``token_causal_mean``, ``token_delta_pregen``) are permitted. Calling
  ``evaluate_streaming_leadtime`` on any post-hoc feature raises ``ValueError``.
- Because a streaming probe inspects EVERY answer token ``t = 0..T-1``, the
  alarm threshold ``tau`` is calibrated on DEV using **trajectory-level FPR**:
      P(max_{0 <= t < T} s_t >= tau | correct answer) <= target_fpr (default 5%)
  This prevents inflating false alarms on longer correct answers.
- On wrong answers where the probe fires (``t* = min{t : s_t >= tau}``):
    * ``first_fire_fraction = (t* + 1) / T``    (smaller = earlier warning)
    * ``tokens_before_end   = T - 1 - t*``      (larger = more lead time)
    * ``fired_before_span   = (t* < span_start)`` (early warning before core answer)
- Pre-generation probe fires at ``t* = -1`` (before answer token 0) and is
  reported alongside streaming token baselines (``min_logprob``, ``max_entropy``).
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

from probes.features import assert_streaming_valid, build_token_features
from probes.logreg import L2LogisticProbe

_FILLER_TOKENS = {
    "", "the", "a", "an", "answer", "final", "is", "was", "are", "it",
    "its", "it's", ":", "-", "—", ".", ",", "\n", "</s>", "<eos>", "<bos>",
}


def find_answer_span_start_token(token_strings: Sequence[str]) -> int:
    """Identify the first non-filler content token index in a generated answer."""
    for i, raw in enumerate(token_strings):
        cleaned = re.sub(r"^[\sĠ▁]+", "", str(raw)).strip().lower()
        cleaned = re.sub(r"[^a-z0-9]+", "", cleaned)
        if cleaned and cleaned not in _FILLER_TOKENS:
            return i
    return 0


def select_trajectory_threshold(
    correct_trajectories: Sequence[Sequence[float]],
    target_fpr: float = 0.05,
) -> float:
    """Choose threshold ``tau`` on DEV so trajectory-level FPR on correct answers <= target_fpr."""
    max_scores = np.array(
        [max(traj) for traj in correct_trajectories if len(traj) > 0],
        dtype=np.float64,
    )
    if len(max_scores) == 0:
        return float("inf")
    max_scores.sort()
    max_fp = int(math.floor(target_fpr * len(max_scores)))
    if max_fp <= 0:
        return float(max_scores[-1] + 1e-12)
    idx = len(max_scores) - max_fp - 1
    if idx < 0:
        return float(max_scores[0] - 1e-12)
    return float(max_scores[idx] + 1e-12)


def fit_streaming_token_probe(
    activations: dict[str, dict[str, Any]],
    train_ids: Sequence[str],
    y_train: np.ndarray,
    layer_pos: int,
    feature_mode: str,
    C: float = 1.0,
    seed: int = 42,
) -> L2LogisticProbe:
    """Train a token-level streaming probe with equal weight ``1 / T_i`` per question."""
    assert_streaming_valid(feature_mode)
    if feature_mode == "pre_gen":
        X = np.stack([np.asarray(activations[qid]["pre_gen"][layer_pos], dtype=np.float32) for qid in train_ids], axis=0)
        return L2LogisticProbe(C=C, seed=seed).fit(X, y_train)

    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    w_rows: list[float] = []
    for qid, y in zip(train_ids, y_train):
        act = activations[qid]
        tok_feats = build_token_features(act["pre_gen"], act["streaming"], layer_pos, feature_mode)
        t_len = tok_feats.shape[0]
        if t_len == 0:
            continue
        x_rows.append(tok_feats)
        y_rows.extend([int(y)] * t_len)
        w_rows.extend([1.0 / t_len] * t_len)

    X_all = np.concatenate(x_rows, axis=0)
    y_all = np.asarray(y_rows, dtype=int)
    w_all = np.asarray(w_rows, dtype=np.float64)
    return L2LogisticProbe(C=C, seed=seed).fit(X_all, y_all, sample_weight=w_all)


def score_streaming_trajectory(
    probe: L2LogisticProbe,
    act: dict[str, Any],
    layer_pos: int,
    feature_mode: str,
) -> list[float]:
    """Return per-token hallucination probabilities ``s_0..s_{T-1}`` (or 1-element for pre_gen)."""
    assert_streaming_valid(feature_mode)
    if feature_mode == "pre_gen":
        x = np.asarray(act["pre_gen"][layer_pos], dtype=np.float32).reshape(1, -1)
        return [float(probe.predict_proba(x)[0])]
    feats = build_token_features(act["pre_gen"], act["streaming"], layer_pos, feature_mode)
    return [float(p) for p in probe.predict_proba(feats)]


def evaluate_streaming_leadtime(
    records: Sequence[dict[str, Any]],
    feature_mode: str,
    tau: float | None = None,
    target_fpr: float = 0.05,
    method_name: str | None = None,
) -> dict[str, Any]:
    """Evaluate D1 early-warning lead time strictly on streaming-valid trajectories.

    Each record requires: ``is_wrong`` (0/1), ``scores`` (sequence of float along
    answer tokens, or length 1 for ``pre_gen``), and optional ``token_strings``.
    """
    assert_streaming_valid(feature_mode)

    correct_trajs = [r["scores"] for r in records if int(r["is_wrong"]) == 0 and len(r["scores"]) > 0]
    wrong_recs = [r for r in records if int(r["is_wrong"]) == 1 and len(r["scores"]) > 0]

    thr = select_trajectory_threshold(correct_trajs, target_fpr=target_fpr) if tau is None else float(tau)
    achieved_fpr = (
        float(np.mean([max(traj) >= thr for traj in correct_trajs]))
        if correct_trajs
        else float("nan")
    )

    n_wrong = len(wrong_recs)
    n_fired = 0
    fire_fractions: list[float] = []
    lead_fractions: list[float] = []
    tokens_before_end: list[int] = []
    fired_before_span = 0
    first_fire_positions: list[int] = []

    for r in wrong_recs:
        traj = r["scores"]
        t_len = int(r.get("n_answer_tokens", len(traj)))
        t_len = max(1, t_len)
        span_start = find_answer_span_start_token(r.get("token_strings", []))

        fire_idx = next((i for i, val in enumerate(traj) if float(val) >= thr), None)
        if fire_idx is None:
            continue
        n_fired += 1
        if feature_mode == "pre_gen":
            first_fire_positions.append(-1)
            fire_fractions.append(0.0)
            lead_fractions.append(1.0)
            tokens_before_end.append(t_len)
            fired_before_span += 1
        else:
            first_fire_positions.append(fire_idx)
            fire_fractions.append((fire_idx + 1) / t_len)
            lead_fractions.append((t_len - 1 - fire_idx) / t_len)
            tokens_before_end.append(t_len - 1 - fire_idx)
            if fire_idx < span_start:
                fired_before_span += 1

    return {
        "method": method_name or feature_mode,
        "feature_mode": feature_mode,
        "streaming_valid": True,
        "threshold": float(thr) if math.isfinite(thr) else thr,
        "target_fpr": float(target_fpr),
        "achieved_trajectory_fpr": round(achieved_fpr, 4) if math.isfinite(achieved_fpr) else float("nan"),
        "n_correct": len(correct_trajs),
        "n_wrong": n_wrong,
        "n_wrong_detected": n_fired,
        "detection_recall": round(n_fired / n_wrong, 4) if n_wrong > 0 else float("nan"),
        "mean_fire_fraction": round(float(np.mean(fire_fractions)), 4) if fire_fractions else float("nan"),
        "median_fire_fraction": round(float(np.median(fire_fractions)), 4) if fire_fractions else float("nan"),
        "mean_lead_fraction": round(float(np.mean(lead_fractions)), 4) if lead_fractions else float("nan"),
        "mean_tokens_before_end": round(float(np.mean(tokens_before_end)), 4) if tokens_before_end else float("nan"),
        "median_tokens_before_end": round(float(np.median(tokens_before_end)), 4) if tokens_before_end else float("nan"),
        "frac_fired_before_answer_span": round(fired_before_span / n_wrong, 4) if n_wrong > 0 else float("nan"),
        "first_fire_fractions": fire_fractions,
        "tokens_before_end_list": tokens_before_end,
        "first_fire_positions": first_fire_positions,
    }
