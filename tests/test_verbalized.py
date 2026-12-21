"""Tests for baselines.verbalized."""

from __future__ import annotations

import pytest

from baselines.verbalized import parse_verbalized_confidence


def test_parse_verbalized_confidence_variants() -> None:
    assert parse_verbalized_confidence("85%") == (pytest.approx(0.85), False)
    assert parse_verbalized_confidence("I am 92.5 % sure.") == (pytest.approx(0.925), False)
    assert parse_verbalized_confidence("0.72") == (pytest.approx(0.72), False)
    assert parse_verbalized_confidence("70 out of 100") == (pytest.approx(0.70), False)
    assert parse_verbalized_confidence("60/100") == (pytest.approx(0.60), False)
    assert parse_verbalized_confidence("40") == (pytest.approx(0.40), False)
    assert parse_verbalized_confidence("I have no idea") == (pytest.approx(0.5), True)
    assert parse_verbalized_confidence("") == (pytest.approx(0.5), True)
