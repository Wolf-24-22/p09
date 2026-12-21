"""Tests for data.splits (dedup, entity-grouped splits, LODO, leakage guards)."""

from __future__ import annotations

import pytest

from data.loaders import QAExample, load_tiny_synthetic_datasets
from data.splits import (
    LeakageError,
    assert_no_leakage,
    deduplicate_near_duplicates,
    make_entity_grouped_splits,
    make_lodo_splits,
    normalize_entity,
)


def _ex(qid: str, ds: str, q: str, ent: str) -> QAExample:
    return QAExample(qid, ds, q, ["ans"], ent)


def test_near_duplicate_removal_across_datasets() -> None:
    items = [
        _ex("1", "triviaqa", "What is the capital city of France in Europe?", "France"),
        _ex("2", "popqa", "What is the capital city of France in Europe", "France"),
        _ex("3", "sciq", "What is the atomic number of gold metal?", "gold"),
    ]
    kept, removed = deduplicate_near_duplicates(items, threshold=0.85)
    assert len(kept) == 2 and removed == 1


def test_entity_grouped_splits_have_no_leakage() -> None:
    examples = load_tiny_synthetic_datasets(seed=42, n_per_dataset=40)
    splits = make_entity_grouped_splits(examples, 0.6, 0.2, 0.2, seed=42)
    assert_no_leakage(splits.train, splits.dev, splits.test)

    train_ents = {normalize_entity(e.subject_entity) for e in splits.train}
    dev_ents = {normalize_entity(e.subject_entity) for e in splits.dev}
    test_ents = {normalize_entity(e.subject_entity) for e in splits.test}
    assert not (train_ents & dev_ents)
    assert not (train_ents & test_ents)
    assert not (dev_ents & test_ents)


def test_assert_no_leakage_catches_all_leakage_types() -> None:
    a = [_ex("q1", "triviaqa", "What is the boiling point of pure water?", "water")]

    with pytest.raises(LeakageError, match="Question ID"):
        assert_no_leakage(a, [_ex("q1", "popqa", "Different question text?", "mars")], [])

    with pytest.raises(LeakageError, match="Exact normalized question"):
        assert_no_leakage(a, [_ex("q2", "popqa", "what is the boiling point of pure water", "mars")], [])

    with pytest.raises(LeakageError, match="Subject entity"):
        assert_no_leakage(a, [_ex("q2", "popqa", "Who invented the telescope?", "Water!")], [])

    with pytest.raises(LeakageError, match="Near-duplicate"):
        assert_no_leakage(
            a,
            [_ex("q2", "popqa", "What is the boiling point of pure water today?", "steam")],
            [],
            near_dup_threshold=0.70,
        )


def test_make_lodo_splits() -> None:
    examples = load_tiny_synthetic_datasets(seed=1, n_per_dataset=15)
    splits = make_entity_grouped_splits(examples, 0.6, 0.2, 0.2, seed=1)
    lodo = make_lodo_splits(splits.train, splits.dev)
    assert set(lodo.keys()) == {"triviaqa", "popqa", "sciq"}
    for held_out, view in lodo.items():
        assert all(ex.dataset != held_out for ex in view["train"])
        assert all(ex.dataset == held_out for ex in view["dev_target"])
