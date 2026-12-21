"""Predictive token-entropy uncertainty baselines (post-hoc & causal streaming)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def score_mean_entropy(token_entropies: Sequence[float]) -> float:
    """Mean next-token predictive entropy over the answer (higher = more uncertain)."""
    if not token_entropies:
        return 0.0
    return float(np.mean(np.asarray(token_entropies, dtype=np.float64)))


def score_max_entropy(token_entropies: Sequence[float]) -> float:
    """Maximum next-token predictive entropy over the answer (higher = more uncertain)."""
    if not token_entropies:
        return 0.0
    return float(np.max(np.asarray(token_entropies, dtype=np.float64)))


def streaming_mean_entropy(token_entropies: Sequence[float]) -> list[float]:
    """Causal running mean entropy at each position t (uses only 0..t)."""
    out: list[float] = []
    running = 0.0
    for i, ent in enumerate(token_entropies):
        running += float(ent)
        out.append(running / (i + 1))
    return out


def streaming_max_entropy(token_entropies: Sequence[float]) -> list[float]:
    """Causal running max entropy at each position t (uses only 0..t)."""
    out: list[float] = []
    cur_max = float("-inf")
    for ent in token_entropies:
        val = float(ent)
        if val > cur_max:
            cur_max = val
        out.append(cur_max)
    return out
