"""Tests for probes.features (streaming-valid enforcement & strict causal prefix math)."""

from __future__ import annotations

import numpy as np
import pytest

from probes.features import (
    FEATURE_SPECS,
    assert_streaming_valid,
    build_question_length_features,
    build_token_features,
)


def test_assert_streaming_valid_blocks_post_hoc() -> None:
    for mode in ("pre_gen", "token_raw", "token_causal_mean", "token_delta_pregen"):
        assert_streaming_valid(mode)
        assert FEATURE_SPECS[mode].streaming_valid is True

    for mode in ("post_hoc_mean", "post_hoc_last"):
        assert FEATURE_SPECS[mode].streaming_valid is False
        with pytest.raises(ValueError, match="FORBIDDEN"):
            assert_streaming_valid(mode)


def test_causal_prefix_invariance_token_features() -> None:
    rng = np.random.default_rng(0)
    pre = rng.standard_normal((2, 8)).astype(np.float32)
    seq_a = rng.standard_normal((2, 5, 8)).astype(np.float32)
    seq_b = seq_a.copy()
    seq_b[:, 3:, :] += 50.0  # mutate future tokens >= 3

    for mode in ("token_raw", "token_causal_mean", "token_delta_pregen"):
        fa = build_token_features(pre, seq_a, layer_pos=1, mode=mode)
        fb = build_token_features(pre, seq_b, layer_pos=1, mode=mode)
        np.testing.assert_allclose(fa[:3], fb[:3], atol=1e-6)
        assert not np.allclose(fa[3:], fb[3:], atol=1e-3)


def test_question_length_features() -> None:
    feats = build_question_length_features(["hi?", "what is the capital of france"])
    assert feats.shape == (2, 2)
    assert feats[1, 0] > feats[0, 0]
    assert feats[1, 1] == 6.0
