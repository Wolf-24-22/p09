"""Tests for baselines.entropy."""

from __future__ import annotations

import pytest

from baselines.entropy import (
    score_max_entropy,
    score_mean_entropy,
    streaming_max_entropy,
    streaming_mean_entropy,
)


def test_entropy_and_streaming_causality() -> None:
    a = [0.2, 0.8, 0.4, 3.0]
    b = [0.2, 0.8, 2.5, 0.1]
    assert score_mean_entropy(a) == pytest.approx(1.1)
    assert score_max_entropy(a) == pytest.approx(3.0)
    assert streaming_mean_entropy(a)[:2] == pytest.approx(streaming_mean_entropy(b)[:2])
    assert streaming_max_entropy(a)[:2] == pytest.approx(streaming_max_entropy(b)[:2])
    assert streaming_max_entropy(a)[3] == pytest.approx(3.0)
