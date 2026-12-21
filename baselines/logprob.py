"""Token log-probability and perplexity uncertainty baselines.

Convention across all baselines: higher score == more likely WRONG / hallucinated.
Streaming helpers strictly use prefix ``0..t`` only (causal, safe for D1 lead time).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def score_mean_logprob(token_logprobs: Sequence[float]) -> float:
    """Negative mean token log-probability (higher = lower confidence / more likely wrong)."""
    if not token_logprobs:
        return 0.0
    return float(-np.mean(np.asarray(token_logprobs, dtype=np.float64)))


def score_min_logprob(token_logprobs: Sequence[float]) -> float:
    """Negative minimum token log-probability (higher = sharper weak link)."""
    if not token_logprobs:
        return 0.0
    return float(-np.min(np.asarray(token_logprobs, dtype=np.float64)))


def score_perplexity(token_logprobs: Sequence[float], max_nll: float = 20.0) -> float:
    """Sequence perplexity ``exp(-mean logprob)`` clipped safely for numerical stability."""
    if not token_logprobs:
        return 1.0
    nll = min(max_nll, max(0.0, score_mean_logprob(token_logprobs)))
    return float(math.exp(nll))


def streaming_mean_logprob(token_logprobs: Sequence[float]) -> list[float]:
    """Causal running negative mean log-prob at each position t (uses only 0..t)."""
    out: list[float] = []
    running = 0.0
    for i, lp in enumerate(token_logprobs):
        running += float(lp)
        out.append(-running / (i + 1))
    return out


def streaming_min_logprob(token_logprobs: Sequence[float]) -> list[float]:
    """Causal running negative min log-prob at each position t (uses only 0..t)."""
    out: list[float] = []
    cur_min = float("inf")
    for lp in token_logprobs:
        val = float(lp)
        if val < cur_min:
            cur_min = val
        out.append(-cur_min)
    return out
