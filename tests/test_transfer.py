"""Tests for eval.transfer (D2 pairwise + LODO, normalized depth, popularity buckets)."""

from __future__ import annotations

import numpy as np

from eval.transfer import (
    compare_models_by_normalized_depth,
    evaluate_by_popularity_buckets,
    evaluate_domain_transfer,
)


def test_domain_transfer_matrix_and_lodo() -> None:
    rng = np.random.default_rng(0)
    acts = {}
    tr_recs, dv_recs = [], []
    for ds in ("triviaqa", "popqa", "sciq"):
        for split, bucket, n in (("tr", tr_recs, 24), ("dv", dv_recs, 16)):
            for i in range(n):
                qid = f"{ds}_{split}_{i}"
                y = i % 2
                vec = rng.standard_normal((2, 8)).astype(np.float32) + (y * 2.5 - 1.25)
                acts[qid] = {
                    "pre_gen": vec,
                    "streaming": vec[:, None, :],
                    "post_hoc_mean": vec,
                    "last_token": vec,
                }
                bucket.append({"question_id": qid, "dataset": ds, "is_wrong": y})

    res = evaluate_domain_transfer(acts, tr_recs, dv_recs, layer_pos=0, feature_mode="pre_gen", seeds=[42, 43], n_boot=40)
    assert len(res["pairwise"]) == 9
    assert len(res["lodo"]) == 3
    assert all(r["auroc"] > 0.85 for r in res["lodo"])


def test_normalized_depth_and_popularity_buckets() -> None:
    aligned = compare_models_by_normalized_depth(
        {
            "m1": {"num_layers": 36, "entries": [{"layer_idx": 0, "feature_mode": "pre_gen", "mean_auroc": 0.55, "mean_brier": 0.24}, {"layer_idx": 35, "feature_mode": "pre_gen", "mean_auroc": 0.80, "mean_brier": 0.18}]},
            "m2": {"num_layers": 22, "entries": [{"layer_idx": 21, "feature_mode": "pre_gen", "mean_auroc": 0.78, "mean_brier": 0.19}]},
        }
    )
    assert aligned[0]["normalized_depth"] == 0.0
    assert aligned[1]["normalized_depth"] == 1.0
    assert aligned[2]["normalized_depth"] == 1.0

    pop_recs = [{"question_id": f"p{i}", "popularity": float(i * 100), "is_wrong": i % 2} for i in range(30)]
    scores = np.array([0.8 if r["is_wrong"] else 0.2 for r in pop_recs])
    buckets = evaluate_by_popularity_buckets(pop_recs, scores, n_buckets=3, n_boot=30)
    assert [b["bucket"] for b in buckets] == ["Low", "Medium", "High"]
    assert all(b["auroc"] == 1.0 for b in buckets)
