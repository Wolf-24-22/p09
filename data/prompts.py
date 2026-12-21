"""Fixed prompt formatting and versioning for all QA generations and probes."""

from __future__ import annotations

import hashlib
from typing import Any

PROMPT_TEMPLATE_VERSION = "v1"

SYSTEM_INSTRUCTION = (
    "Answer the factual question concisely in a few words. "
    "Do not include explanations."
)

PLAIN_QA_TEMPLATE = "Question: {question}\nAnswer:"


def format_qa_prompt(
    question: str,
    tokenizer: Any | None = None,
    use_chat_template: bool = False,
) -> str:
    """Format a question with the fixed v1 QA prompt template.

    Keeping one frozen prompt template across train, dev, test, and cached
    activations ensures activation-cache fingerprints match and avoids prompt
    drift confounding probe evaluations.
    """
    q = question.strip()
    if use_chat_template and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": q},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    return PLAIN_QA_TEMPLATE.format(question=q)


def prompt_template_fingerprint() -> str:
    """Return a short SHA-256 fingerprint of the current prompt template."""
    raw = f"{PROMPT_TEMPLATE_VERSION}|{SYSTEM_INSTRUCTION}|{PLAIN_QA_TEMPLATE}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
