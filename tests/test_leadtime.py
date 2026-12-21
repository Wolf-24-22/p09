"""Tests for eval.leadtime (D1 streaming-valid enforcement & trajectory FPR)."""

from __future__ import annotations

import pytest

from eval.leadtime import (
    evaluate_streaming_leadtime,
    find_answer_span_start_token,
    select_trajectory_threshold,
)


def test_leadtime_rejects_post_hoc_modes() -> None:
    recs = [{"is_wrong": 1, "scores": [0.9], "token_strings": ["paris"]}]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        evaluate_streaming_leadtime(recs, feature_mode="post_hoc_mean")
    with pytest.raises(ValueError, match="FORBIDDEN"):
        evaluate_streaming_leadtime(recs, feature_mode="post_hoc_last")


def test_trajectory_fpr_and_early_warning_metrics() -> None:
    assert find_answer_span_start_token(["The", "answer", "is", ":", "Paris"]) == 4

    records = []
    # 20 correct answers whose max score stays <= 0.4
    for i in range(20):
        records.append({
            "is_wrong": 0,
            "scores": [0.1, 0.2, 0.3, 0.4],
            "token_strings": ["The", "answer", "is", "Paris"],
        })
    # 10 wrong answers that spike at token 1 (before answer span at index 3!)
    for i in range(10):
        records.append({
            "is_wrong": 1,
            "scores": [0.2, 0.9, 0.95, 0.99],
            "token_strings": ["The", "answer", "is", "London"],
        })

    res = evaluate_streaming_leadtime(records, feature_mode="token_raw", target_fpr=0.05)
    assert res["achieved_trajectory_fpr"] <= 0.05
    assert res["detection_recall"] == pytest.approx(1.0)
    assert res["mean_fire_fraction"] == pytest.approx(0.5)
    assert res["mean_tokens_before_end"] == pytest.approx(2.0)
    assert res["frac_fired_before_answer_span"] == pytest.approx(1.0)

    # Pre-gen fires before token 0 (position -1)
    pre_recs = [
        {"is_wrong": 0, "scores": [0.2], "n_answer_tokens": 4, "token_strings": ["Paris"]},
        {"is_wrong": 1, "scores": [0.9], "n_answer_tokens": 4, "token_strings": ["London"]},
    ]
    pre_res = evaluate_streaming_leadtime(pre_recs, feature_mode="pre_gen", target_fpr=0.05)
    assert pre_res["first_fire_positions"] == [-1]
    assert select_trajectory_threshold([[0.1, 0.2], [0.3, 0.4]], target_fpr=0.05) > 0.4
