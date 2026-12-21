"""Answer correctness labeling, optional Groq judge fallback, difficulty check, and blind audit tool."""

from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


class BudgetExceededError(RuntimeError):
    """Raised before making any optional API judge call that would exceed the USD cap."""


@dataclass
class LabelResult:
    """Outcome of automatic labeling for a model's own greedy answer."""

    is_correct: int          # 1 = correct, 0 = wrong
    is_wrong: int            # 1 = wrong/hallucinated (probe target y), 0 = correct
    em_exact: bool
    em_contains: bool
    judge_used: bool
    match_type: str          # "exact", "word_boundary_contains", "judge", "no_match", "empty"
    extracted_answer: str


def normalize_answer(text: str) -> str:
    """Standard QA normalization: NFKD ASCII, lowercase, strip punct, drop articles."""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_short_answer(raw_generation: str) -> str:
    """Extract the concise answer span from a raw greedy generation."""
    if not raw_generation:
        return ""
    lines = [ln.strip() for ln in raw_generation.splitlines() if ln.strip()]
    if not lines:
        return ""
    first = lines[0]
    first = re.sub(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is)?\s*[:\-]?\s*", "", first, flags=re.IGNORECASE)
    return first.strip()


def _word_boundary_contains(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    pattern = r"(?:^|\s)" + re.escape(needle) + r"(?:\s|$)"
    return re.search(pattern, haystack) is not None


class GroqJudgeClient:
    """Optional cached LLM-judge fallback using Groq with a hard USD spend cap.

    Disabled by default in core experiments. Logs every decision to JSONL and
    persists cache + cumulative spend in SQLite so retries/re-runs never pay twice.
    """

    def __init__(
        self,
        cache_db_path: Path | str = "judge_cache.sqlite",
        log_jsonl_path: Path | str = "judge_logs/calls.jsonl",
        max_usd: float = 2.0,
        model: str = "llama-3.1-8b-instant",
        input_usd_per_1m: float = 0.05,
        output_usd_per_1m: float = 0.08,
        api_key: str | None = None,
        transport: Callable[[str], tuple[str, int, int]] | None = None,
        max_retries: int = 3,
    ) -> None:
        self.cache_db_path = Path(cache_db_path)
        self.log_jsonl_path = Path(log_jsonl_path)
        self.max_usd = float(max_usd)
        self.model = model
        self.input_usd_per_1m = input_usd_per_1m
        self.output_usd_per_1m = output_usd_per_1m
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.transport = transport
        self.max_retries = max_retries
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS judge_cache ("
                "cache_key TEXT PRIMARY KEY, verdict INTEGER, raw_reply TEXT, "
                "input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, created_at TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS spend_ledger ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, cost_usd REAL, created_at TEXT)"
            )
            conn.commit()

    def total_spend_usd(self) -> float:
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM spend_ledger").fetchone()
            return float(row[0] if row else 0.0)

    def _estimate_cost(self, in_tokens: int, out_tokens: int) -> float:
        return (in_tokens / 1_000_000.0) * self.input_usd_per_1m + (out_tokens / 1_000_000.0) * self.output_usd_per_1m

    def _default_transport(self, prompt: str) -> tuple[str, int, int]:
        if not self.api_key:
            raise RuntimeError("[H4] GROQ_API_KEY is missing for optional LLM-judge fallback.")
        from groq import Groq

        client = Groq(api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=8,
        )
        content = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 120))
        out_tok = int(getattr(usage, "completion_tokens", 4))
        return content, in_tok, out_tok

    def judge(self, question: str, model_answer: str, gold_answers: list[str]) -> bool:
        """Judge equivalence between model_answer and gold_answers with caching & budget cap."""
        cache_key = json.dumps(
            {"q": question.strip(), "a": model_answer.strip(), "g": sorted(gold_answers)},
            sort_keys=True,
        )
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute(
                "SELECT verdict FROM judge_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is not None:
                return bool(row[0])

        est_call_cost = self._estimate_cost(200, 10)
        if self.total_spend_usd() + est_call_cost > self.max_usd:
            raise BudgetExceededError(
                f"[H4] Groq judge spend cap ({self.max_usd:.2f} USD) would be exceeded "
                f"(current={self.total_spend_usd():.4f} USD)."
            )

        prompt = (
            "You are grading a factual QA answer. Reply ONLY with YES or NO.\n"
            f"Question: {question}\n"
            f"Accepted gold answers: {gold_answers}\n"
            f"Model answer: {model_answer}\n"
            "Is the model answer factually equivalent to any accepted gold answer?"
        )

        caller = self.transport or self._default_transport
        last_err: Exception | None = None
        raw_reply, in_tok, out_tok = "", 0, 0
        for attempt in range(self.max_retries):
            try:
                raw_reply, in_tok, out_tok = caller(prompt)
                break
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
        else:
            raise RuntimeError(f"Groq judge failed after {self.max_retries} retries: {last_err}")

        cost = self._estimate_cost(in_tok, out_tok)
        if self.total_spend_usd() + cost > self.max_usd:
            raise BudgetExceededError(
                f"[H4] Groq judge spend cap ({self.max_usd:.2f} USD) exceeded after call."
            )

        verdict = raw_reply.strip().upper().startswith("YES")
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO judge_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cache_key, int(verdict), raw_reply, in_tok, out_tok, cost, now),
            )
            conn.execute(
                "INSERT INTO spend_ledger (cost_usd, created_at) VALUES (?, ?)",
                (cost, now),
            )
            conn.commit()

        with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "timestamp": now,
                        "model": self.model,
                        "question": question,
                        "model_answer": model_answer,
                        "verdict": verdict,
                        "raw_reply": raw_reply,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cost_usd": cost,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return verdict


def label_answer(
    model_answer: str,
    gold_answers: list[str],
    question: str = "",
    judge_client: GroqJudgeClient | None = None,
    max_contains_words: int = 12,
) -> LabelResult:
    """Label whether the model's OWN greedy answer matches any gold answer alias.

    Hard rule: gold answers are ONLY used here to construct ground-truth labels
    and are NEVER passed as model or probe features.
    """
    extracted = extract_short_answer(model_answer)
    norm_pred = normalize_answer(extracted)
    if not norm_pred:
        return LabelResult(
            is_correct=0,
            is_wrong=1,
            em_exact=False,
            em_contains=False,
            judge_used=False,
            match_type="empty",
            extracted_answer=extracted,
        )

    norm_golds = [normalize_answer(g) for g in gold_answers if normalize_answer(g)]
    if any(norm_pred == g for g in norm_golds):
        return LabelResult(
            is_correct=1,
            is_wrong=0,
            em_exact=True,
            em_contains=True,
            judge_used=False,
            match_type="exact",
            extracted_answer=extracted,
        )

    if len(norm_pred.split()) <= max_contains_words:
        if any(_word_boundary_contains(norm_pred, g) for g in norm_golds):
            return LabelResult(
                is_correct=1,
                is_wrong=0,
                em_exact=False,
                em_contains=True,
                judge_used=False,
                match_type="word_boundary_contains",
                extracted_answer=extracted,
            )

    if judge_client is not None:
        ok = judge_client.judge(question=question, model_answer=extracted, gold_answers=gold_answers)
        return LabelResult(
            is_correct=int(ok),
            is_wrong=int(not ok),
            em_exact=False,
            em_contains=False,
            judge_used=True,
            match_type="judge",
            extracted_answer=extracted,
        )

    return LabelResult(
        is_correct=0,
        is_wrong=1,
        em_exact=False,
        em_contains=False,
        judge_used=False,
        match_type="no_match",
        extracted_answer=extracted,
    )


def check_dataset_difficulty(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute greedy accuracy per dataset and flag warnings if > 90% or < 15%."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for r in records:
        grouped[str(r["dataset"])].append(int(r["is_correct"]))

    report: dict[str, dict[str, Any]] = {}
    for ds, vals in sorted(grouped.items()):
        acc = float(np.mean(vals)) if vals else 0.0
        warning: str | None = None
        if acc > 0.90:
            warning = f"WARNING: {ds} greedy accuracy {acc:.1%} > 90% (too easy to study hallucinations)."
        elif acc < 0.15:
            warning = f"WARNING: {ds} greedy accuracy {acc:.1%} < 15% (too hard / sparse positives)."
        report[ds] = {"n": len(vals), "accuracy": round(acc, 4), "warning": warning}
    return report


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    """Compute binary Cohen's kappa cleanly without NaN on degenerate constant labels."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must have equal non-zero length")
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    n = float(len(a))
    p_o = float(np.mean(a == b))
    p_e = float(np.mean(a == 1) * np.mean(b == 1) + np.mean(a == 0) * np.mean(b == 0))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def export_blind_audit_csv(
    records: list[dict[str, Any]],
    blind_csv_path: Path | str,
    key_csv_path: Path | str,
    n: int = 100,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Export a blind CSV hiding automatic labels, plus a separate private key CSV."""
    import random

    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    selected = pool[: min(n, len(pool))]

    blind_path = Path(blind_csv_path)
    key_path = Path(key_csv_path)
    blind_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    with blind_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "row_idx", "question_id", "dataset", "question", "model_answer",
            "gold_answers", "annotator_1_correct", "annotator_2_correct", "notes",
        ])
        for i, r in enumerate(selected):
            golds = r["gold_answers"]
            gold_str = " | ".join(golds) if isinstance(golds, list) else str(golds)
            writer.writerow([
                i, r["question_id"], r["dataset"], r["question"],
                r.get("model_answer", ""), gold_str, "", "", "",
            ])

    with key_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row_idx", "question_id", "auto_is_correct", "match_type"])
        for i, r in enumerate(selected):
            writer.writerow([i, r["question_id"], int(r["is_correct"]), r.get("match_type", "")])

    return blind_path, key_path


def score_audit_agreement(
    annotated_csv_path: Path | str,
    key_csv_path: Path | str,
) -> dict[str, Any]:
    """Score inter-annotator kappa, human-vs-auto kappa, noise rate, and error breakdown."""
    key_map: dict[str, dict[str, Any]] = {}
    with Path(key_csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key_map[row["question_id"]] = {
                "auto_is_correct": int(row["auto_is_correct"]),
                "match_type": row.get("match_type", ""),
            }

    ann1: list[int] = []
    ann2: list[int] = []
    cons_human: list[int] = []
    cons_auto: list[int] = []
    disagreements = 0
    em_false_negatives = 0
    em_false_positives = 0

    with Path(annotated_csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            qid = row["question_id"]
            if qid not in key_map:
                continue
            a1_raw = str(row.get("annotator_1_correct", "")).strip()
            a2_raw = str(row.get("annotator_2_correct", "")).strip()
            if a1_raw == "" or a2_raw == "":
                continue
            a1 = int(a1_raw)
            a2 = int(a2_raw)
            auto_c = key_map[qid]["auto_is_correct"]
            ann1.append(a1)
            ann2.append(a2)
            if a1 != a2:
                disagreements += 1
                continue
            cons_human.append(a1)
            cons_auto.append(auto_c)
            if a1 == 1 and auto_c == 0:
                em_false_negatives += 1
            elif a1 == 0 and auto_c == 1:
                em_false_positives += 1

    if not ann1:
        raise ValueError("No completed dual-annotator rows found in annotated CSV.")

    inter_kappa = cohens_kappa(ann1, ann2)
    human_auto_kappa = cohens_kappa(cons_human, cons_auto) if cons_human else 0.0
    noise_rate = (
        float(np.mean(np.asarray(cons_human) != np.asarray(cons_auto)))
        if cons_human
        else 0.0
    )
    return {
        "n_dual_annotated": len(ann1),
        "n_consensus": len(cons_human),
        "annotator_disagreements": disagreements,
        "inter_annotator_kappa": round(inter_kappa, 4),
        "human_vs_auto_kappa": round(human_auto_kappa, 4),
        "empirical_label_noise_rate": round(noise_rate, 4),
        "em_false_negatives": em_false_negatives,
        "em_false_positives": em_false_positives,
    }
