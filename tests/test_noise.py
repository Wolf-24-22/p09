"""Tests for data.noise."""

from __future__ import annotations

import numpy as np
import pytest

from data.noise import inject_label_noise


def test_inject_label_noise_exact_rate_and_non_mutating() -> None:
    y = np.array([0] * 50 + [1] * 50, dtype=int)
    y_orig = y.copy()

    y0 = inject_label_noise(y, 0.0, seed=42)
    np.testing.assert_array_equal(y0, y)

    y20 = inject_label_noise(y, 0.20, seed=42, mode="symmetric")
    np.testing.assert_array_equal(y, y_orig)  # input untouched
    assert int(np.sum(y20 != y)) == 20

    y_fn = inject_label_noise(y, 0.30, seed=42, mode="fn_only")
    assert int(np.sum((y == 0) & (y_fn == 1))) == 15
    assert int(np.sum((y == 1) & (y_fn == 0))) == 0


def test_inject_label_noise_invalid_rate_raises() -> None:
    with pytest.raises(ValueError):
        inject_label_noise(np.array([0, 1]), 1.5)
