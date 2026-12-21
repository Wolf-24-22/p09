"""Tests for generate.generate (TinyTokenizer, tiny model, greedy trace, sampling)."""

from __future__ import annotations

import pytest

from eval.repro import DEFAULT_REPO_ROOT, load_yaml_config
from generate.generate import (
    TinyTokenizer,
    generate_greedy_with_trace,
    generate_sampled_answers,
    get_num_hidden_layers,
    load_model_and_tokenizer,
    resolve_layers,
)


def _load_tiny():
    mcfg = load_yaml_config(DEFAULT_REPO_ROOT / "config" / "models.yaml")["models"]["tiny"]
    return load_model_and_tokenizer(mcfg, device="cpu", seed=42)


def test_resolve_layers_specs() -> None:
    assert resolve_layers(36, "every_4th_plus_last") == [0, 4, 8, 12, 16, 20, 24, 28, 32, 35]
    assert resolve_layers(22, "every_4th_plus_last") == [0, 4, 8, 12, 16, 20, 21]
    assert resolve_layers(28, "every_4th_plus_last") == [0, 4, 8, 12, 16, 20, 24, 27]
    assert resolve_layers(4, "every_4th_plus_last") == [0, 3]
    assert resolve_layers(4, "last") == [3]
    assert resolve_layers(4, "explicit:1,3") == [1, 3]
    with pytest.raises(ValueError):
        resolve_layers(4, "explicit:0,4")


def test_tiny_tokenizer_roundtrip() -> None:
    tok = TinyTokenizer()
    assert tok.vocab_size == 128
    ids = tok.encode("What is the capital of France ?")
    decoded = tok.decode(ids)
    assert "capital" in decoded.lower()
    assert "france" in decoded.lower()


def test_tiny_model_greedy_deterministic_and_valid_stats() -> None:
    model, tok = _load_tiny()
    assert get_num_hidden_layers(model) == 4
    prompt = "Question: What is the capital of france ? Answer:"
    t1 = generate_greedy_with_trace(model, tok, prompt, max_new_tokens=6, device="cpu")
    t2 = generate_greedy_with_trace(model, tok, prompt, max_new_tokens=6, device="cpu")
    assert t1.answer_ids == t2.answer_ids
    assert len(t1.answer_ids) == len(t1.token_logprobs) == len(t1.token_entropies)
    assert all(lp <= 0.0 for lp in t1.token_logprobs)
    assert all(e >= 0.0 for e in t1.token_entropies)


def test_sampled_answers_reproducible_with_seed() -> None:
    model, tok = _load_tiny()
    prompt = "Question: What is the symbol of gold ? Answer:"
    s1 = generate_sampled_answers(model, tok, prompt, k=4, max_new_tokens=5, seed=123, device="cpu")
    s2 = generate_sampled_answers(model, tok, prompt, k=4, max_new_tokens=5, seed=123, device="cpu")
    assert len(s1) == 4
    assert [x.answer_ids for x in s1] == [x.answer_ids for x in s2]
    assert all(lp <= 0.0 for x in s1 for lp in x.token_logprobs)
