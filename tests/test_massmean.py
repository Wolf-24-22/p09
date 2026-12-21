"""Tests for probes.massmean."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from probes.massmean import MassMeanProbe


def test_massmean_separable() -> None:
    rng = np.random.default_rng(10)
    y_tr = rng.integers(0, 2, size=120)
    X_tr = rng.standard_normal((120, 16)) + (y_tr[:, None] * 2.5 - 1.25)
    y_dv = rng.integers(0, 2, size=80)
    X_dv = rng.standard_normal((80, 16)) + (y_dv[:, None] * 2.5 - 1.25)

    probe = MassMeanProbe(seed=42).fit(X_tr, y_tr)
    probs = probe.predict_proba(X_dv)
    assert roc_auc_score(y_dv, probs) > 0.95
    assert np.all((probs >= 0.0) & (probs <= 1.0))
