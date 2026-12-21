"""Tests for activations.cache (round-trip, resume skipping, fingerprint guard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from activations.cache import ActivationShardStore, compute_fingerprint
from activations.extract import ExampleActivations


def _fake_act(qid: str, seed: int) -> ExampleActivations:
    rng = np.random.default_rng(seed)
    return ExampleActivations(
        question_id=qid,
        layers=[0, 3],
        pre_gen=rng.standard_normal((2, 8)).astype(np.float16),
        streaming=rng.standard_normal((2, 4, 8)).astype(np.float16),
        post_hoc_mean=rng.standard_normal((2, 8)).astype(np.float16),
        last_token=rng.standard_normal((2, 8)).astype(np.float16),
    )


def test_shard_write_read_roundtrip(tmp_path: Path) -> None:
    fp = compute_fingerprint("tiny_random", [0, 3], "v1", 42, 12)
    store = ActivationShardStore(tmp_path / "cache", fingerprint=fp, shard_size=2)
    items = [_fake_act("q0", 0), _fake_act("q1", 1)]
    store.write_shard(0, items)

    assert store.is_shard_done(0)
    loaded = store.load_example("q1")
    np.testing.assert_array_equal(loaded["pre_gen"], items[1].pre_gen)
    np.testing.assert_array_equal(loaded["streaming"], items[1].streaming)
    assert loaded["pre_gen"].dtype == np.float16


def test_resume_skips_completed_shard_and_matches_full(tmp_path: Path) -> None:
    fp = compute_fingerprint("tiny_random", [0, 3], "v1", 42, 12)
    items0 = [_fake_act("q0", 10), _fake_act("q1", 11)]
    items1 = [_fake_act("q2", 12), _fake_act("q3", 13)]

    store1 = ActivationShardStore(tmp_path / "resume", fingerprint=fp, shard_size=2)
    store1.write_shard(0, items0)
    mtime_before = store1.shard_path(0).stat().st_mtime_ns

    # Reopen store as if resuming after interruption.
    store2 = ActivationShardStore(tmp_path / "resume", fingerprint=fp, shard_size=2)
    assert store2.is_shard_done(0) is True
    assert store2.is_shard_done(1) is False
    if not store2.is_shard_done(1):
        store2.write_shard(1, items1)

    assert store2.shard_path(0).stat().st_mtime_ns == mtime_before
    combined = store2.load_all()
    assert set(combined.keys()) == {"q0", "q1", "q2", "q3"}
    np.testing.assert_array_equal(combined["q2"]["streaming"], items1[0].streaming)


def test_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    fp1 = compute_fingerprint("tiny_random", [0, 3], "v1", 42, 12)
    fp2 = compute_fingerprint("tiny_random", [0, 1, 3], "v1", 42, 12)
    ActivationShardStore(tmp_path / "cache", fingerprint=fp1, shard_size=2)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ActivationShardStore(tmp_path / "cache", fingerprint=fp2, shard_size=2)
