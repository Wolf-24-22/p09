"""Pure helper logic for the Streamlit epistemic-uncertainty probe demo.

Separating data loading, token-by-token tiny-model inference, and risk-label
formatting keeps `demo/app.py` readable and independently unit-testable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from data.prompts import format_qa_prompt
from generate.generate import generate_greedy_with_trace, load_model_and_tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEV_DIR = REPO_ROOT / "results" / "dev"
DEFAULT_TEST_DIR = REPO_ROOT / "results" / "test"
MODELS_YAML = REPO_ROOT / "config" / "models.yaml"


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_offline_metadata(
    dev_dir: Path = DEFAULT_DEV_DIR,
    test_dir: Path = DEFAULT_TEST_DIR,
) -> dict[str, Any]:
    """Load frozen DEV thresholds and headline Stage A/B verification metadata."""
    stage_a = load_json(dev_dir / "stageA_summary.json")
    audit = load_json(dev_dir / "audit_summary.json")
    test_meta: dict[str, Any] | None = None
    stage_b_path = test_dir / "stageB_summary.json"
    if stage_b_path.exists():
        test_meta = load_json(stage_b_path)

    primary_thr = (
        float(test_meta["frozen_primary_threshold"])
        if test_meta is not None
        else 0.897434
    )
    streaming_thr = (
        float(test_meta["frozen_leadtime_threshold"])
        if test_meta is not None
        else 0.9492364168066252
    )
    return {
        "model_id": stage_a.get("model_id", "Qwen/Qwen2.5-3B-Instruct"),
        "frozen_layer_idx": int(stage_a["best_sweep"]["layer_idx"]),
        "frozen_feature_mode": str(stage_a["best_sweep"]["feature_mode"]),
        "frozen_primary_threshold": primary_thr,
        "frozen_leadtime_threshold": streaming_thr,
        "audit_noise_rate": float(audit["empirical_label_noise_rate"]),
        "inter_annotator_kappa": float(audit["inter_annotator_kappa"]),
        "test_meta": test_meta,
    }


def load_offline_examples(
    dev_dir: Path = DEFAULT_DEV_DIR,
    max_per_category: int = 8,
) -> list[dict[str, Any]]:
    """Load curated real Qwen2.5-3B DEV examples joined with calibrated probe scores.

    Only real values stored in `results/dev/` are returned. Per-token probe
    scores are NOT fabricated; `token_strings`, `streaming_min_logprob`, and
    `streaming_max_entropy` come verbatim from `records_qwen25_3b.jsonl`, while
    `logreg_raw` / `logreg_cal` come verbatim from `dev_predictions_qwen25_3b.json`.
    """
    preds_raw = load_json(dev_dir / "dev_predictions_qwen25_3b.json")
    preds_by_id = {row["question_id"]: row for row in preds_raw}

    buckets: dict[str, list[dict[str, Any]]] = {
        "caught_wrong": [],
        "correct_low_risk": [],
        "false_alarm": [],
        "missed_wrong": [],
    }

    records_path = dev_dir / "records_qwen25_3b.jsonl"
    thr = 0.897434
    with records_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = rec["question_id"]
            pred = preds_by_id.get(qid)
            if pred is None:
                continue
            p_wrong = float(pred["logreg_cal"])
            is_wrong = int(rec["is_wrong"])
            row = {
                "question_id": qid,
                "dataset": str(rec["dataset"]),
                "question": str(rec["question"]),
                "model_answer": str(rec["model_answer"]),
                "gold_answers": list(rec.get("gold_answers", [])),
                "is_correct": int(rec["is_correct"]),
                "is_wrong": is_wrong,
                "match_type": str(rec.get("match_type", "")),
                "logreg_raw": float(pred["logreg_raw"]),
                "logreg_cal": p_wrong,
                "mean_logprob_score": float(rec.get("mean_logprob_score", 0.0)),
                "min_logprob_score": float(rec.get("min_logprob_score", 0.0)),
                "mean_entropy": float(rec.get("mean_entropy", 0.0)),
                "max_entropy": float(rec.get("max_entropy", 0.0)),
                "semantic_entropy": rec.get("semantic_entropy"),
                "token_strings": list(rec.get("token_strings", [])),
                "streaming_min_logprob": [float(v) for v in rec.get("streaming_min_logprob", [])],
                "streaming_max_entropy": [float(v) for v in rec.get("streaming_max_entropy", [])],
                "popularity": rec.get("popularity"),
            }
            if is_wrong == 1 and p_wrong >= thr:
                cat = "caught_wrong"
            elif is_wrong == 0 and p_wrong < 0.35:
                cat = "correct_low_risk"
            elif is_wrong == 0 and p_wrong >= thr:
                cat = "false_alarm"
            elif is_wrong == 1 and p_wrong < 0.30:
                cat = "missed_wrong"
            else:
                continue
            if len(buckets[cat]) < max_per_category:
                row["category"] = cat
                buckets[cat].append(row)
            if all(len(v) >= max_per_category for v in buckets.values()):
                break

    ordered: list[dict[str, Any]] = []
    for cat in ("caught_wrong", "correct_low_risk", "false_alarm", "missed_wrong"):
        ordered.extend(buckets[cat])
    return ordered


def risk_level(score: float, threshold: float) -> tuple[str, str]:
    """Return a non-color text label and Streamlit markdown background tag."""
    if score >= threshold:
        return "ALARM", "red"
    if score >= max(0.0, threshold * 0.65):
        return "Caution", "orange"
    return "Low", "green"


def format_token_markdown(
    tokens: list[str],
    scores: list[float],
    threshold: float,
) -> str:
    """Format tokens as Streamlit colored markdown badges paired with text labels.

    Avoids raw HTML (`unsafe_allow_html=True`) and never relies on color alone.
    """
    if not tokens:
        return "_No generated tokens._"
    parts: list[str] = []
    for tok, sc in zip(tokens, scores):
        clean = tok.replace("Ġ", " ").replace("▁", " ").replace("[", "(").replace("]", ")")
        clean = clean.replace("$", "\\$").strip() or repr(tok)
        label, color = risk_level(float(sc), threshold)
        parts.append(f":{color}-background[`{clean}` ({label} {sc:.2f})]")
    return "  ".join(parts)


def load_tiny_cpu_model(seed: int = 42) -> tuple[Any, Any, np.ndarray, float]:
    """Load the offline randomly initialized tiny GPT-2 model on CPU.

    Returns `(model, tokenizer, probe_weights, probe_bias)` for a deterministic
    demonstration of strictly causal token-by-token streaming probe scoring.
    The probe is intentionally labeled as uncalibrated random-model output.
    """
    cfg = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))["models"]["tiny"]
    model, tokenizer = load_model_and_tokenizer(cfg, device="cpu", seed=seed)
    model.eval()
    hidden = int(cfg["hidden_size"])
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=hidden).astype(np.float32)
    bias = 0.0
    return model, tokenizer, weights, bias


def run_tiny_streaming_demo(
    question: str,
    model: Any,
    tokenizer: Any,
    probe_weights: np.ndarray,
    probe_bias: float,
    max_new_tokens: int = 12,
    layer_idx: int = -1,
) -> dict[str, Any]:
    """Generate tokens greedily on CPU and score each step strictly causally.

    At generated answer token `t`, the feature is the running causal mean of
    hidden states from `0..t` (no future tokens ever enter step `t`).
    """
    prompt = format_qa_prompt(question)
    trace = generate_greedy_with_trace(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        device="cpu",
    )

    if not trace.answer_ids:
        return {
            "prompt": prompt,
            "answer_text": trace.answer_text,
            "tokens": [],
            "probe_scores": [],
            "neg_logprob_scores": [],
            "entropies": [],
            "stop_reason": trace.stop_reason,
        }

    # Single forward pass over prompt + generated answer to capture residual stream.
    full_ids = list(trace.prompt_ids) + list(trace.answer_ids)
    input_tensor = torch.tensor([full_ids], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=input_tensor, output_hidden_states=True)
    # hidden_states[0] is embeddings; hidden_states[layer_idx] is chosen layer.
    hs = out.hidden_states[layer_idx][0].detach().cpu().numpy().astype(np.float32)
    prompt_len = len(trace.prompt_ids)

    # Strictly causal cumulative mean across generated tokens 0..t.
    ans_hs = hs[prompt_len - 1 : prompt_len - 1 + len(trace.answer_ids)]
    probe_scores: list[float] = []
    running = np.zeros(ans_hs.shape[1], dtype=np.float32)
    for t in range(len(trace.answer_ids)):
        running = running + ans_hs[t]
        causal_mean = running / float(t + 1)
        logit = float(np.dot(causal_mean, probe_weights) + probe_bias)
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        probe_scores.append(prob)

    neg_logprobs = [float(-lp) for lp in trace.token_logprobs]
    entropies = [float(ent) for ent in trace.token_entropies]

    return {
        "prompt": prompt,
        "answer_text": trace.answer_text,
        "tokens": list(trace.token_strings),
        "probe_scores": probe_scores,
        "neg_logprob_scores": neg_logprobs,
        "entropies": entropies,
        "stop_reason": trace.stop_reason,
    }
