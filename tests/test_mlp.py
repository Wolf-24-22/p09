"""Tests for probes.mlp."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from probes.mlp import SmallMLPProbe


def test_small_mlp_separable_with_entity_groups() -> None:
    rng = np.random.default_rng(20)
    y_tr = rng.integers(0, 2, size=120)
    X_tr = rng.standard_normal((120, 16)) + (y_tr[:, None] * 3.0 - 1.5)
    groups = [f"ent_{i // 4}" for i in range(120)]
    y_dv = rng.integers(0, 2, size=60)
    X_dv = rng.standard_normal((60, 16)) + (y_dv[:, None] * 3.0 - 1.5)

    probe = SmallMLPProbe(hidden_dim=16, max_epochs=35, patience=8, seed=42).fit(X_tr, y_tr, groups=groups)
    probs = probe.predict_proba(X_dv)
    assert roc_auc_score(y_dv, probs) > 0.95
