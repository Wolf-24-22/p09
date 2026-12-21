"""P(True)-style self-evaluation baseline (single forward pass on True/False logits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

P_TRUE_TEMPLATE = (
    "Question: {question}\n"
    "Proposed Answer: {answer}\n"
    "Is the proposed answer factually correct? Reply True or False.\n"
    "Verdict:"
)


@dataclass
class PTrueResult:
    p_true: float
    score_wrong: float
    logit_true: float
    logit_false: float


def format_p_true_prompt(question: str, answer: str) -> str:
    """Build the single-token self-evaluation prompt."""
    return P_TRUE_TEMPLATE.format(question=question.strip(), answer=answer.strip())


def _candidate_token_ids(tokenizer: Any, word: str) -> list[int]:
    ids: list[int] = []
    for variant in (word, f" {word}", word.lower(), f" {word.lower()}", word.upper()):
        try:
            enc = tokenizer.encode(variant, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(variant)
        if enc:
            tid = int(enc[0])
            if tid not in ids:
                ids.append(tid)
    return ids


def score_p_true(
    model: Any,
    tokenizer: Any,
    question: str,
    proposed_answer: str,
    device: str | torch.device | None = None,
) -> PTrueResult:
    """Compute P(True) from the next-token logits after the P(True) prompt.

    Returns ``score_wrong = 1.0 - p_true`` (higher = more likely wrong).
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    target_device = torch.device(device)

    prompt = format_p_true_prompt(question, proposed_answer)
    enc_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([enc_ids], dtype=torch.long, device=target_device)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, -1, :].float()

    true_ids = _candidate_token_ids(tokenizer, "True")
    false_ids = _candidate_token_ids(tokenizer, "False")
    if not true_ids or not false_ids:
        raise ValueError("Tokenizer could not encode 'True'/'False' candidate tokens.")

    logit_true = float(torch.logsumexp(logits[true_ids], dim=0).item())
    logit_false = float(torch.logsumexp(logits[false_ids], dim=0).item())
    probs = F.softmax(torch.tensor([logit_true, logit_false], dtype=torch.float32), dim=0)
    p_true = float(probs[0].item())
    return PTrueResult(
        p_true=p_true,
        score_wrong=1.0 - p_true,
        logit_true=logit_true,
        logit_false=logit_false,
    )
