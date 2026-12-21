"""Causal vs post-hoc feature builders for residual-stream probes.

CAUSAL FEATURE RULE (enforced programmatically):
- Streaming-valid modes (``pre_gen``, ``token_raw``, ``token_causal_mean``,
  ``token_delta_pregen``) at answer position ``t`` use ONLY the prompt and
  answer tokens ``0..t``.
- Post-hoc modes (``post_hoc_mean``, ``post_hoc_last``) see future tokens or
  the full completed answer and are FORBIDDEN from D1 lead-time evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    streaming_valid: bool
    category: str  # "pre_gen", "streaming", or "post_hoc"
    description: str


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "pre_gen": FeatureSpec(
        name="pre_gen",
        streaming_valid=True,
        category="pre_gen",
        description="Residual stream at last prompt token P-1 (before token 0).",
    ),
    "token_raw": FeatureSpec(
        name="token_raw",
        streaming_valid=True,
        category="streaming",
        description="Residual stream at generated answer token P+t.",
    ),
    "token_causal_mean": FeatureSpec(
        name="token_causal_mean",
        streaming_valid=True,
        category="streaming",
        description="Causal running mean of residual stream over answer tokens 0..t.",
    ),
    "token_delta_pregen": FeatureSpec(
        name="token_delta_pregen",
        streaming_valid=True,
        category="streaming",
        description="Shift h[P+t] - h[P-1] relative to pre-generation state.",
    ),
    "post_hoc_mean": FeatureSpec(
        name="post_hoc_mean",
        streaming_valid=False,
        category="post_hoc",
        description="POST-HOC: mean over all answer tokens 0..T-1 (excluded from D1 lead time).",
    ),
    "post_hoc_last": FeatureSpec(
        name="post_hoc_last",
        streaming_valid=False,
        category="post_hoc",
        description="POST-HOC: last answer token T-1 (SAPLMA-style; excluded from early lead time).",
    ),
}


def assert_streaming_valid(mode: str) -> None:
    """Raise ValueError if ``mode`` is unknown or uses post-hoc future tokens."""
    if mode not in FEATURE_SPECS:
        raise ValueError(f"Unknown feature mode: {mode!r}. Valid: {sorted(FEATURE_SPECS.keys())}")
    spec = FEATURE_SPECS[mode]
    if not spec.streaming_valid:
        raise ValueError(
            f"Feature mode {mode!r} is tagged '{spec.category}' (streaming_valid=False) "
            "and is FORBIDDEN from causal/D1 lead-time evaluation."
        )


def build_token_features(
    pre_gen: np.ndarray,
    streaming: np.ndarray,
    layer_pos: int,
    mode: str,
) -> np.ndarray:
    """Build per-token causal feature matrix ``(T, H)`` for one example at ``layer_pos``.

    Note: ``layer_pos`` is the index inside the stored ``layers`` axis (0..len(layers)-1).
    Only streaming-valid token modes are allowed here.
    """
    if mode not in ("token_raw", "token_causal_mean", "token_delta_pregen"):
        raise ValueError(
            f"build_token_features expects a token-level streaming mode, got {mode!r}."
        )
    pre = np.asarray(pre_gen[layer_pos], dtype=np.float32)       # (H,)
    seq = np.asarray(streaming[layer_pos], dtype=np.float32)     # (T, H)
    if mode == "token_raw":
        return seq
    if mode == "token_causal_mean":
        # Strictly causal prefix average: row t averages rows 0..t only.
        cumsum = np.cumsum(seq, axis=0)
        counts = np.arange(1, seq.shape[0] + 1, dtype=np.float32)[:, None]
        return cumsum / counts
    # token_delta_pregen
    return seq - pre[None, :]


def build_question_vector(
    act: dict[str, Any],
    layer_pos: int,
    mode: str,
) -> np.ndarray:
    """Build one ``(H,)`` feature vector for a single question.

    For streaming token modes used in question-level classification (e.g. dev
    layer sweep), takes the earliest valid representative summary available at
    the token trajectory level:
      - ``pre_gen``            -> ``pre_gen[layer_pos]``
      - ``token_raw``          -> first answer token ``streaming[layer_pos, 0]``
      - ``token_causal_mean``  -> causal mean up to midpoint (``T // 2``)
      - ``token_delta_pregen`` -> first answer token shift ``streaming[l, 0] - pre_gen[l]``
      - ``post_hoc_mean``      -> ``post_hoc_mean[layer_pos]`` (POST-HOC)
      - ``post_hoc_last``      -> ``last_token[layer_pos]`` (POST-HOC / SAPLMA)
    """
    if mode not in FEATURE_SPECS:
        raise ValueError(f"Unknown feature mode: {mode!r}")
    if mode == "pre_gen":
        return np.asarray(act["pre_gen"][layer_pos], dtype=np.float32)
    if mode == "post_hoc_mean":
        return np.asarray(act["post_hoc_mean"][layer_pos], dtype=np.float32)
    if mode == "post_hoc_last":
        return np.asarray(act["last_token"][layer_pos], dtype=np.float32)

    tok_mat = build_token_features(act["pre_gen"], act["streaming"], layer_pos, mode)
    if mode == "token_causal_mean":
        mid = max(0, (tok_mat.shape[0] - 1) // 2)
        return tok_mat[mid]
    return tok_mat[0]


def build_feature_matrix(
    activations: dict[str, dict[str, Any]],
    question_ids: list[str],
    layer_pos: int,
    mode: str,
) -> np.ndarray:
    """Stack question-level feature vectors ``(N, H)`` aligned to ``question_ids``."""
    vecs = [build_question_vector(activations[qid], layer_pos, mode) for qid in question_ids]
    return np.stack(vecs, axis=0).astype(np.float32)


def build_question_length_features(questions: list[str]) -> np.ndarray:
    """Build control feature matrix ``[char_len, word_len]`` (question-length baseline)."""
    rows = [[float(len(q)), float(len(q.split()))] for q in questions]
    return np.asarray(rows, dtype=np.float32)
