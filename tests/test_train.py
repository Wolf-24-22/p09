"""Tests for probes.train (controls near 0.50 & H5 violation trigger)."""

from __future__ import annotations

import numpy as np
import pytest

from probes.train import ProtocolViolationH5Error, run_controls, train_all_probes


def test_shuffled_label_control_near_half_on_clean_data() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.standard_normal((200, 12))
    y_tr = rng.integers(0, 2, size=200)
    X_dv = rng.standard_normal((200, 12))
    y_dv = rng.integers(0, 2, size=200)
    # Add true signal so non-shuffled probe could learn, while shuffled stays ~0.50.
    X_tr += (y_tr[:, None] * 1.5 - 0.75)
    X_dv += (y_dv[:, None] * 1.5 - 0.75)

    q_tr = [f"question number {i} ?" for i in range(200)]
    q_dv = [f"question number {i} ?" for i in range(200)]
    controls = run_controls(X_tr, y_tr, X_dv, y_dv, q_tr, q_dv, seeds=[42, 43, 44], is_smoke=True)
    assert 0.35 <= controls["shuffled_label"]["mean_auroc"] <= 0.65


def test_h5_guard_raises_when_shuffled_exceeds_limit() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))
    y = rng.integers(0, 2, size=40)
    qs = ["q?"] * 40
    # Force h5_limit=-1.0 to deterministically test the H5 exception path on real mode.
    with pytest.raises(ProtocolViolationH5Error, match="H5"):
        run_controls(X, y, X, y, qs, qs, seeds=[42], is_smoke=False, h5_limit=-1.0)


def test_train_all_probes_bundle() -> None:
    rng = np.random.default_rng(1)
    tr_ids = [f"t{i}" for i in range(50)]
    dv_ids = [f"d{i}" for i in range(30)]
    y_tr = rng.integers(0, 2, size=50)
    y_dv = rng.integers(0, 2, size=30)
    acts = {}
    for ids, ys in ((tr_ids, y_tr), (dv_ids, y_dv)):
        for qid, y in zip(ids, ys):
            pre = rng.standard_normal((2, 8)).astype(np.float32) + (y * 2.5 - 1.25)
            stream = rng.standard_normal((2, 4, 8)).astype(np.float32) + (y * 2.5 - 1.25)
            acts[qid] = {
                "pre_gen": pre,
                "streaming": stream,
                "post_hoc_mean": stream.mean(axis=1),
                "last_token": stream[:, -1, :],
            }
    bundle = train_all_probes(
        activations=acts,
        train_ids=tr_ids,
        y_train=y_tr,
        train_questions=["what is x?"] * 50,
        train_groups=[f"g{i // 2}" for i in range(50)],
        dev_ids=dv_ids,
        y_dev=y_dv,
        dev_questions=["what is y?"] * 30,
        layer_pos=1,
        feature_mode="pre_gen",
        C=1.0,
        seeds=[42, 43],
        mlp_hidden_dim=8,
        mlp_max_epochs=10,
        se_train=y_tr.astype(float) + 0.1,
        is_smoke=True,
    )
    assert set(bundle.dev_preds_by_model.keys()) == {
        "logreg_primary", "massmean", "small_mlp", "saplma_last_token", "se_ridge_probe", "se_weak_logreg"
    }
    assert len(bundle.primary_probes) == 2
    assert len(bundle.calibrated_primary_preds) == 2
