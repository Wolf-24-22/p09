"""Tests for eval.selective."""

from __future__ import annotations

import numpy as np
import pytest

from eval.selective import accuracy_coverage_curve, compute_aurc, compute_eaurc


def test_selective_oracle_beats_random() -> None:
    is_correct = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    oracle_unc = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    worst_unc = 1.0 - oracle_unc

    curve = accuracy_coverage_curve(is_correct, oracle_unc, [0.5, 1.0])
    assert curve["accuracy"][0] == pytest.approx(1.0)
    assert curve["accuracy"][1] == pytest.approx(0.5)
    assert compute_eaurc(is_correct, oracle_unc) == pytest.approx(0.0)
    assert compute_aurc(is_correct, oracle_unc) < compute_aurc(is_correct, worst_unc)
