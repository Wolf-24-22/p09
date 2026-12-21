"""Tests for baselines.logprob."""

from __future__ import annotations

import math

import pytest

from baselines.logprob import (
    score_mean_logprob,
    score_min_logprob,
    score_perplexity,
    streaming_mean_logprob,
    streaming_min_logprob,
)


def test_logprob_and_perplexity_exact() -> None:
    lps = [-0.5, -1.5, -1.0]
    assert score_mean_logprob(lps) == pytest.approx(1.0)
    assert score_min_logprob(lps) == pytest.approx(1.5)
    assert score_perplexity(lps) == pytest.approx(math.exp(1.0))


def test_streaming_logprob_is_strictly_causal() -> None:
    a = [-0.2, -0.4, -0.1, -5.0]
    b = [-0.2, -0.4, -2.0, -0.1]
    assert streaming_mean_logprob(a)[:2] == pytest.approx(streaming_mean_logprob(b)[:2])
    assert streaming_min_logprob(a)[:2] == pytest.approx(streaming_min_logprob(b)[:2])
    assert streaming_min_logprob(a)[3] == pytest.approx(5.0)
