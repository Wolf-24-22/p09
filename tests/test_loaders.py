"""Tests for data.loaders (PopQA JSON parsing, loud failure, tiny synthetic)."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.loaders import (
    DatasetLoadError,
    _normalize_popqa_row,
    _normalize_sciq_row,
    _normalize_triviaqa_row,
    load_hf_dataset_examples,
    load_tiny_synthetic_datasets,
)


def test_popqa_json_possible_answers_and_popularity() -> None:
    row = {
        "id": 42,
        "subj": "George Rankin",
        "prop": "occupation",
        "obj": "politician",
        "s_pop": "142",
        "question": "What is George Rankin's occupation?",
        "possible_answers": '["politician", "political leader", "pol."]',
    }
    ex = _normalize_popqa_row(row, 0)
    assert ex is not None
    assert ex.dataset == "popqa"
    assert ex.subject_entity == "George Rankin"
    assert ex.popularity == 142.0
    assert "political leader" in ex.gold_answers


def test_triviaqa_and_sciq_normalization() -> None:
    tqa = _normalize_triviaqa_row(
        {
            "question_id": "tc_2",
            "question": "Who was the man behind The Chipmunks?",
            "answer": {"value": "David Seville", "aliases": ["Ross Bagdasarian"]},
            "entity_pages": {"title": ["Alvin and the Chipmunks"]},
        },
        0,
    )
    assert tqa is not None and tqa.subject_entity == "Alvin and the Chipmunks"
    assert "Ross Bagdasarian" in tqa.gold_answers

    sciq = _normalize_sciq_row(
        {
            "question": "What gas do plants absorb during photosynthesis?",
            "correct_answer": "carbon dioxide",
            "distractor1": "oxygen",
            "support": "should be ignored",
        },
        0,
    )
    assert sciq is not None and sciq.gold_answers == ["carbon dioxide"]


def test_missing_dataset_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="allow_download=False"):
        load_hf_dataset_examples("popqa", allow_download=False, local_jsonl_dir=tmp_path)


def test_tiny_synthetic_has_three_domains_and_popularity() -> None:
    examples = load_tiny_synthetic_datasets(seed=0, n_per_dataset=30)
    assert len(examples) == 90
    datasets = {ex.dataset for ex in examples}
    assert datasets == {"triviaqa", "popqa", "sciq"}
    assert all(ex.popularity is not None for ex in examples if ex.dataset == "popqa")
