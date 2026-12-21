"""Tests for probes.layer_sweep."""

from __future__ import annotations

import numpy as np

from probes.layer_sweep import run_dev_layer_sweep


def test_layer_sweep_selects_informative_layer() -> None:
    rng = np.random.default_rng(0)
    train_ids = [f"tr_{i}" for i in range(60)]
    dev_ids = [f"dv_{i}" for i in range(40)]
    y_tr = rng.integers(0, 2, size=60)
    y_dv = rng.integers(0, 2, size=40)

    acts = {}
    for split_ids, ys in ((train_ids, y_tr), (dev_ids, y_dv)):
        for qid, y in zip(split_ids, ys):
            # Layer 0 is pure noise; layer 3 carries strong signal.
            pre = rng.standard_normal((2, 8)).astype(np.float32)
            pre[1] += (y * 3.0 - 1.5)
            stream = rng.standard_normal((2, 4, 8)).astype(np.float32)
            stream[1] += (y * 3.0 - 1.5)
            acts[qid] = {
                "pre_gen": pre,
                "streaming": stream,
                "post_hoc_mean": stream.mean(axis=1),
                "last_token": stream[:, -1, :],
            }

    entries, best = run_dev_layer_sweep(
        activations=acts,
        layers=[0, 3],
        train_ids=train_ids,
        y_train=y_tr,
        dev_ids=dev_ids,
        y_dev=y_dv,
        feature_modes=["pre_gen", "post_hoc_mean"],
        c_grid=[0.1, 1.0],
        seeds=[42, 43],
        streaming_only_for_best=True,
    )
    assert len(entries) == 8
    assert best.layer_idx == 3
    assert best.streaming_valid is True
    assert best.mean_auroc > 0.90
