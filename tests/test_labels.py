"""Tests for data.labels (EM, aliases, Groq cache+budget cap, kappa, blind CSV, difficulty)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from data.labels import (
    BudgetExceededError,
    GroqJudgeClient,
    check_dataset_difficulty,
    cohens_kappa,
    export_blind_audit_csv,
    label_answer,
    score_audit_agreement,
)


def test_label_answer_exact_alias_and_word_boundary() -> None:
    r1 = label_answer("The answer is: Paris.", ["paris", "paris france"])
    assert r1.is_correct == 1 and r1.is_wrong == 0 and r1.em_exact is True

    r2 = label_answer("It is in fact David Seville", ["David Seville"])
    assert r2.is_correct == 1 and r2.em_contains is True and r2.match_type == "word_boundary_contains"

    # Substring collision must NOT match ("in" inside "spain")
    r3 = label_answer("Spain", ["in"])
    assert r3.is_correct == 0 and r3.is_wrong == 1 and r3.match_type == "no_match"

    r4 = label_answer("", ["paris"])
    assert r4.is_correct == 0 and r4.match_type == "empty"


def test_groq_judge_cache_jsonl_and_budget_cap(tmp_path: Path) -> None:
    calls = 0

    def fake_transport(prompt: str) -> tuple[str, int, int]:
        nonlocal calls
        calls += 1
        return "YES", 1000, 10

    judge = GroqJudgeClient(
        cache_db_path=tmp_path / "cache.sqlite",
        log_jsonl_path=tmp_path / "calls.jsonl",
        max_usd=2.0,
        transport=fake_transport,
    )
    res1 = label_answer("Paris, France", ["Paris city"], question="Capital of France?", judge_client=judge)
    res2 = label_answer("Paris, France", ["Paris city"], question="Capital of France?", judge_client=judge)
    assert res1.is_correct == 1 and res1.judge_used is True
    assert res2.is_correct == 1 and calls == 1  # second call served from SQLite cache
    assert (tmp_path / "calls.jsonl").exists()

    # Tiny cap blocks before calling transport.
    capped = GroqJudgeClient(
        cache_db_path=tmp_path / "capped.sqlite",
        log_jsonl_path=tmp_path / "capped.jsonl",
        max_usd=0.000001,
        transport=fake_transport,
    )
    with pytest.raises(BudgetExceededError):
        capped.judge("Q?", "A", ["B"])


def test_cohens_kappa_analytical_values() -> None:
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)


def test_blind_audit_hides_auto_labels_and_scores_agreement(tmp_path: Path) -> None:
    records = [
        {"question_id": f"q{i}", "dataset": "popqa", "question": f"Q{i}?", "model_answer": "a", "gold_answers": ["b"], "is_correct": int(i % 2 == 0), "match_type": "exact" if i % 2 == 0 else "no_match"}
        for i in range(10)
    ]
    blind_csv, key_csv = export_blind_audit_csv(records, tmp_path / "blind.csv", tmp_path / "key.csv", n=10, seed=0)

    # Verify auto label is NOT in blind CSV.
    with blind_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert "auto_is_correct" not in (reader.fieldnames or [])
        assert "is_correct" not in (reader.fieldnames or [])
        rows = list(reader)

    # Simulate two human annotators catching 1 EM false negative and 1 disagreement.
    key_map = {}
    with key_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key_map[r["question_id"]] = int(r["auto_is_correct"])

    annotated = tmp_path / "annotated.csv"
    fn_injected = False
    disagree_injected = False
    with annotated.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            auto_c = key_map[r["question_id"]]
            if auto_c == 0 and not fn_injected:
                r["annotator_1_correct"] = "1"
                r["annotator_2_correct"] = "1"
                fn_injected = True
            elif auto_c == 1 and not disagree_injected:
                r["annotator_1_correct"] = "1"
                r["annotator_2_correct"] = "0"
                disagree_injected = True
            else:
                r["annotator_1_correct"] = str(auto_c)
                r["annotator_2_correct"] = str(auto_c)
            writer.writerow(r)

    summary = score_audit_agreement(annotated, key_csv)
    assert summary["n_dual_annotated"] == 10
    assert summary["annotator_disagreements"] == 1
    assert summary["em_false_negatives"] == 1
    assert summary["empirical_label_noise_rate"] == pytest.approx(1 / 9, abs=1e-3)


def test_difficulty_check_warns_too_easy_and_too_hard() -> None:
    records = (
        [{"dataset": "easy", "is_correct": 1} for _ in range(19)]
        + [{"dataset": "easy", "is_correct": 0}]
        + [{"dataset": "hard", "is_correct": 0} for _ in range(19)]
        + [{"dataset": "hard", "is_correct": 1}]
        + [{"dataset": "ok", "is_correct": i % 2} for i in range(10)]
    )
    rep = check_dataset_difficulty(records)
    assert rep["easy"]["warning"] is not None and "> 90%" in rep["easy"]["warning"]
    assert rep["hard"]["warning"] is not None and "< 15%" in rep["hard"]["warning"]
    assert rep["ok"]["warning"] is None
