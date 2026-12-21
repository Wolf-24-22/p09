"""Tests for activations.extract (shapes, float16, strict causality, dry-run)."""

from __future__ import annotations

import numpy as np

from activations.extract import estimate_extraction_resources, extract_activations_for_example
from eval.repro import DEFAULT_REPO_ROOT, load_yaml_config
from generate.generate import load_model_and_tokenizer, resolve_layers


def _load_tiny():
    mcfg = load_yaml_config(DEFAULT_REPO_ROOT / "config" / "models.yaml")["models"]["tiny"]
    return load_model_and_tokenizer(mcfg, device="cpu", seed=7)


def test_extract_shapes_and_float16_dtype() -> None:
    model, tok = _load_tiny()
    layers = resolve_layers(4, "every_4th_plus_last")
    prompt_ids = tok.encode("Question: capital of france ? Answer:")
    answer_ids = [10, 11, 12, 13, 14]
    act = extract_activations_for_example(model, "q1", prompt_ids, answer_ids, layers, device="cpu")

    assert act.pre_gen.shape == (2, 32)
    assert act.streaming.shape == (2, 5, 32)
    assert act.post_hoc_mean.shape == (2, 32)
    assert act.last_token.shape == (2, 32)
    for arr in (act.pre_gen, act.streaming, act.post_hoc_mean, act.last_token):
        assert arr.dtype == np.float16


def test_strict_causal_invariance_future_tokens() -> None:
    """Changing answer token t+1 and later MUST NOT change pre_gen or streaming[:t+1]."""
    model, tok = _load_tiny()
    layers = [0, 3]
    prompt_ids = tok.encode("Question: symbol of carbon ? Answer:")
    ans_a = [20, 21, 22, 23, 24]
    ans_b = [20, 21, 90, 91, 92]  # diverge at index t=2 (prefix 0,1 identical)

    act_a = extract_activations_for_example(model, "q_a", prompt_ids, ans_a, layers, device="cpu")
    act_b = extract_activations_for_example(model, "q_b", prompt_ids, ans_b, layers, device="cpu")

    # Pre-generation and streaming positions 0..2 (token at pos 2 is fed identically as input!)
    np.testing.assert_allclose(act_a.pre_gen, act_b.pre_gen, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(act_a.streaming[:, :2, :], act_b.streaming[:, :2, :], atol=1e-5, rtol=1e-5)

    # Future tokens DO change post_hoc_mean and last_token (confirming why they are post-hoc).
    assert not np.allclose(act_a.post_hoc_mean, act_b.post_hoc_mean, atol=1e-4)
    assert not np.allclose(act_a.last_token, act_b.last_token, atol=1e-4)


def test_estimate_extraction_resources_dry_run() -> None:
    est = estimate_extraction_resources(
        n_examples=3600,
        num_selected_layers=10,
        hidden_size=2048,
        avg_answer_tokens=16.0,
        model_params_b=3.0,
        load_in_4bit=False,
        shard_size=64,
    )
    assert est["n_shards"] == 57
    assert est["estimated_activation_disk_mb"] > 0
    assert est["estimated_t4_minutes"] > 0
    assert est["fits_free_t4_15gb"] is True
