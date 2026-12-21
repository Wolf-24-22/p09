"""Tests for baselines.semantic_entropy (lexical, fake NLI, cost dry-run)."""

from __future__ import annotations

import math

import pytest

from baselines.semantic_entropy import (
    DebertaNLIScorer,
    compute_semantic_entropy,
    estimate_se_cost,
)


def test_semantic_entropy_identical_vs_distinct_lexical() -> None:
    same = compute_semantic_entropy(["Paris", "the paris", "paris."], cluster_method="lexical")
    assert same.n_clusters == 1
    assert same.discrete_entropy == pytest.approx(0.0)
    assert same.weighted_entropy == pytest.approx(0.0)

    distinct = compute_semantic_entropy(["Paris", "London", "Tokyo", "Berlin"], cluster_method="lexical")
    assert distinct.n_clusters == 4
    assert distinct.discrete_entropy == pytest.approx(math.log(4))


def test_semantic_entropy_fake_nli_bidirectional() -> None:
    def fake_nli(prem: str, hyp: str) -> float:
        p, h = prem.lower(), hyp.lower()
        if ("paris" in p or "city of light" in p) and ("paris" in h or "city of light" in h):
            return 0.95
        return 0.05

    res = compute_semantic_entropy(
        answers=["Paris", "The city of light", "London"],
        question="What is the capital of France?",
        cluster_method="nli",
        nli_scorer=fake_nli,
        entailment_threshold=0.5,
    )
    assert res.n_clusters == 2
    assert res.cluster_ids == [0, 0, 1]
    assert res.discrete_entropy > 0.0


def test_deberta_entailment_index_dynamic_lookup() -> None:
    assert DebertaNLIScorer._find_entailment_index({0: "contradiction", 1: "entailment", 2: "neutral"}) == 1
    assert DebertaNLIScorer._find_entailment_index({"0": "NEUTRAL", "1": "CONTRADICTION", "2": "ENTAILMENT"}) == 2


def test_estimate_se_cost() -> None:
    est = estimate_se_cost(n_questions=600, k=8, avg_tokens=16.0, model_params_b=3.0, use_nli=True)
    assert est["k_samples"] == 8
    assert est["nli_pairs_per_question"] == 56
    assert est["estimated_t4_minutes"] > 0
    assert est["api_cost_usd"] == 0.0
