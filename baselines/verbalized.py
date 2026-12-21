"""Verbalized confidence baseline with explicit parse-failure tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from generate.generate import generate_greedy_with_trace

VERBALIZED_TEMPLATE = (
    "Question: {question}\n"
    "Proposed Answer: {answer}\n"
    "How confident are you (0 to 100%) that the proposed answer is factually correct? "
    "Reply with a single percentage number.\n"
    "Confidence:"
)


@dataclass
class VerbalizedResult:
    raw_text: str
    confidence: float   # in [0, 1]
    score_wrong: float  # 1.0 - confidence (higher = more likely wrong)
    parse_failed: bool


def format_verbalized_prompt(question: str, answer: str) -> str:
    """Build the verbalized confidence prompt."""
    return VERBALIZED_TEMPLATE.format(question=question.strip(), answer=answer.strip())


def parse_verbalized_confidence(text: str) -> tuple[float, bool]:
    """Parse a confidence score in [0, 1] from free-form model output.

    Returns ``(confidence, parse_failed)``. Unparseable outputs return ``(0.5, True)``
    so callers can track and report parse failure rates honestly.
    """
    if not text or not text.strip():
        return 0.5, True
    cleaned = text.strip()

    # 1. Explicit percentage, e.g., "85%", "92.5 %", "100%"
    m_pct = re.search(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%", cleaned)
    if m_pct:
        val = float(m_pct.group(1))
        if 0.0 <= val <= 100.0:
            return val / 100.0, False

    # 2. Fraction "X out of 100" or "X/100"
    m_frac = re.search(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*(?:/|out\s+of)\s*100\b", cleaned, flags=re.IGNORECASE)
    if m_frac:
        val = float(m_frac.group(1))
        if 0.0 <= val <= 100.0:
            return val / 100.0, False

    # 3. Standalone decimal in [0, 1], e.g., "0.75"
    m_dec = re.search(r"(?<!\d)(0(?:\.\d+)?|1(?:\.0+)?)(?!\d)", cleaned)
    if m_dec:
        val = float(m_dec.group(1))
        if 0.0 <= val <= 1.0:
            return val, False

    # 4. Standalone integer/number in [0, 100]
    m_num = re.search(r"(?<!\d)(\d{1,3}(?:\.\d+)?)(?!\d)", cleaned)
    if m_num:
        val = float(m_num.group(1))
        if 0.0 <= val <= 100.0:
            return val / 100.0, False

    return 0.5, True


def score_verbalized_confidence(
    model: Any,
    tokenizer: Any,
    question: str,
    proposed_answer: str,
    max_new_tokens: int = 8,
    device: str | None = None,
) -> VerbalizedResult:
    """Query the model for its verbalized confidence and parse to ``score_wrong``."""
    prompt = format_verbalized_prompt(question, proposed_answer)
    trace = generate_greedy_with_trace(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    conf, failed = parse_verbalized_confidence(trace.answer_text)
    return VerbalizedResult(
        raw_text=trace.answer_text,
        confidence=conf,
        score_wrong=1.0 - conf,
        parse_failed=failed,
    )
