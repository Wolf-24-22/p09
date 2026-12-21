"""Tests for probes.logreg (separable data, safe npz round-trip, SAPLMA, SE probes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from probes.logreg import L2LogisticProbe, SAPLMAProbe, SELinearProbe, SEWeakLogisticProbe


def _separable(n: int = 120, d: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    X = rng.standard_normal((n, d)) + (y[:, None] * 2.5 - 1.25)
    return X, y


def test_logreg_separable_and_npz_roundtrip(tmp_path: Path) -> None:
    X_tr, y_tr = _separable(120, 16, seed=0)
    X_dv, y_dv = _separable(80, 16, seed=1)

    probe = L2LogisticProbe(C=1.0, seed=42).fit(X_tr, y_tr)
    p1 = probe.predict_proba(X_dv)
    assert roc_auc_score(y_dv, p1) > 0.95

    npz_p, meta_p = probe.save(tmp_path / "primary_probe", metadata={"layer": 12})
    assert npz_p.exists() and meta_p.exists()
    loaded = L2LogisticProbe.load(tmp_path / "primary_probe")
    p2 = loaded.predict_proba(X_dv)
    np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_saplma_and_se_probes() -> None:
    X_tr, y_tr = _separable(100, 12, seed=2)
    X_dv, y_dv = _separable(60, 12, seed=3)

    sap = SAPLMAProbe(C=1.0, seed=42).fit(X_tr, y_tr)
    assert sap.streaming_valid is False and sap.feature_mode == "post_hoc_last"
    assert roc_auc_score(y_dv, sap.predict_proba(X_dv)) > 0.95

    se_tr = y_tr.astype(float) * 1.5 + 0.1
    reg = SELinearProbe(alpha=1.0).fit(X_tr, se_tr)
    assert roc_auc_score(y_dv, reg.predict_proba(X_dv)) > 0.95

    weak = SEWeakLogisticProbe(C=1.0, seed=42).fit_from_se(X_tr, se_tr)
    assert roc_auc_score(y_dv, weak.predict_proba(X_dv)) > 0.95
