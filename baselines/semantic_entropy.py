"""Semantic entropy baseline (lexical & bidirectional NLI clustering) + cost estimator."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from data.labels import normalize_answer
from eval.repro import load_yaml_config


@dataclass
class SemanticEntropyResult:
    discrete_entropy: float
    weighted_entropy: float
    n_clusters: int
    cluster_ids: list[int]
    cluster_method: str


def _token_jaccard(a: str, b: str) -> float:
    ta = set(normalize_answer(a).split())
    tb = set(normalize_answer(b).split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def cluster_answers_lexical(answers: list[str], jaccard_threshold: float = 0.70) -> list[int]:
    """LLM-free lexical equivalence clustering (normalized exact or token Jaccard)."""
    clusters: list[list[str]] = []
    assignments: list[int] = []
    for ans in answers:
        norm = normalize_answer(ans)
        placed = -1
        for cid, members in enumerate(clusters):
            rep = members[0]
            if norm == normalize_answer(rep) or _token_jaccard(ans, rep) >= jaccard_threshold:
                placed = cid
                members.append(ans)
                break
        if placed == -1:
            placed = len(clusters)
            clusters.append([ans])
        assignments.append(placed)
    return assignments


def cluster_answers_nli(
    question: str,
    answers: list[str],
    nli_scorer: Callable[[str, str], float],
    entailment_threshold: float = 0.50,
) -> list[int]:
    """Cluster sampled answers via bidirectional entailment (Kuhn et al. style)."""
    clusters: list[str] = []
    assignments: list[int] = []
    for ans in answers:
        prem_new = f"{question.strip()} {ans.strip()}".strip()
        placed = -1
        for cid, rep in enumerate(clusters):
            if normalize_answer(ans) == normalize_answer(rep):
                placed = cid
                break
            prem_rep = f"{question.strip()} {rep.strip()}".strip()
            p_ab = float(nli_scorer(prem_new, prem_rep))
            p_ba = float(nli_scorer(prem_rep, prem_new))
            if p_ab >= entailment_threshold and p_ba >= entailment_threshold:
                placed = cid
                break
        if placed == -1:
            placed = len(clusters)
            clusters.append(ans)
        assignments.append(placed)
    return assignments


class DebertaNLIScorer:
    """Lazy wrapper around ``cross-encoder/nli-deberta-v3-small``.

    Reads the ``entailment`` class index dynamically from ``model.config.id2label``
    so label-order differences across NLI checkpoints never silently break clustering.
    """

    def __init__(self, model_id: str = "cross-encoder/nli-deberta-v3-small", device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.entailment_idx = self._find_entailment_index(self.model.config.id2label)

    @staticmethod
    def _find_entailment_index(id2label: dict[int | str, str]) -> int:
        for k, v in id2label.items():
            if "entail" in str(v).lower():
                return int(k)
        raise ValueError(f"Could not locate entailment label in id2label={id2label}")

    def __call__(self, premise: str, hypothesis: str) -> float:
        import torch
        import torch.nn.functional as F

        inputs = self.tokenizer(
            premise, hypothesis, return_tensors="pt", truncation=True, max_length=256
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0].float()
            probs = F.softmax(logits, dim=-1)
        return float(probs[self.entailment_idx].item())


def compute_semantic_entropy(
    answers: list[str],
    seq_logprobs: list[float] | None = None,
    question: str = "",
    cluster_method: str = "lexical",
    nli_scorer: Callable[[str, str], float] | None = None,
    jaccard_threshold: float = 0.70,
    entailment_threshold: float = 0.50,
) -> SemanticEntropyResult:
    """Compute discrete and likelihood-weighted semantic entropy over sampled answers."""
    if not answers:
        return SemanticEntropyResult(0.0, 0.0, 0, [], cluster_method)

    if cluster_method == "nli":
        if nli_scorer is None:
            raise ValueError("nli_scorer must be provided when cluster_method='nli'")
        cids = cluster_answers_nli(question, answers, nli_scorer, entailment_threshold)
    elif cluster_method == "lexical":
        cids = cluster_answers_lexical(answers, jaccard_threshold)
    else:
        raise ValueError(f"Unknown cluster_method: {cluster_method!r}")

    unique_cids = sorted(set(cids))
    n = float(len(answers))
    discrete_counts = np.array([sum(1 for c in cids if c == u) for u in unique_cids], dtype=np.float64)
    p_disc = discrete_counts / n
    disc_ent = float(-np.sum(p_disc * np.log(np.clip(p_disc, 1e-12, 1.0))))

    if seq_logprobs is not None and len(seq_logprobs) == len(answers):
        lps = np.asarray(seq_logprobs, dtype=np.float64)
        lps = lps - np.max(lps)
        weights = np.exp(lps)
        weights /= np.sum(weights)
        p_weighted = np.array(
            [sum(weights[i] for i, c in enumerate(cids) if c == u) for u in unique_cids],
            dtype=np.float64,
        )
        weighted_ent = float(-np.sum(p_weighted * np.log(np.clip(p_weighted, 1e-12, 1.0))))
    else:
        weighted_ent = disc_ent

    return SemanticEntropyResult(
        discrete_entropy=disc_ent,
        weighted_entropy=weighted_ent,
        n_clusters=len(unique_cids),
        cluster_ids=cids,
        cluster_method=cluster_method,
    )


def estimate_se_cost(
    n_questions: int,
    k: int = 8,
    avg_tokens: float = 16.0,
    model_params_b: float = 3.0,
    use_nli: bool = True,
) -> dict[str, Any]:
    """Estimate compute FLOPs, GPU time, and extra generation overhead for SE vs a probe."""
    params = model_params_b * 1e9
    flops_per_token_lm = 2.0 * params  # standard 2N forward-pass FLOPs approximation
    gen_flops_per_q = k * avg_tokens * flops_per_token_lm
    nli_pairs_per_q = k * (k - 1) if use_nli else 0
    # DeBERTa-v3-small ~ 140M params, ~64 tokens per pair
    nli_flops_per_q = nli_pairs_per_q * 64.0 * (2.0 * 1.4e8) if use_nli else 0.0

    total_flops = n_questions * (gen_flops_per_q + nli_flops_per_q)
    # Conservative T4 effective decode rate for 3B fp16 (batched k=8 sampling)
    sec_per_q = (0.32 * k * (avg_tokens / 16.0) * (model_params_b / 3.0)) + (0.04 * nli_pairs_per_q / 56.0 if use_nli else 0.0)
    est_minutes = (n_questions * sec_per_q) / 60.0

    # Linear probe overhead per token (d=2048 -> 1 dot product)
    probe_flops_per_token = 2.0 * 2048.0
    overhead_ratio = (gen_flops_per_q + nli_flops_per_q) / max(avg_tokens * probe_flops_per_token, 1.0)

    return {
        "n_questions": n_questions,
        "k_samples": k,
        "avg_tokens": avg_tokens,
        "model_params_b": model_params_b,
        "use_nli": use_nli,
        "nli_pairs_per_question": nli_pairs_per_q,
        "estimated_total_tflops": round(total_flops / 1e12, 3),
        "estimated_t4_minutes": round(est_minutes, 2),
        "extra_forward_passes_multiplier": k,
        "flops_ratio_vs_linear_probe": round(overhead_ratio, 1),
        "api_cost_usd": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Semantic entropy cost dry-run estimator.")
    parser.add_argument("--config", required=True, help="YAML run config.")
    parser.add_argument("--dry-run", action="store_true", help="Print cost estimate JSON.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    se_cfg = cfg.get("semantic_entropy", {})
    n_q = int(se_cfg.get("max_subset_per_dataset", 200)) * 3
    k = int(se_cfg.get("k_samples", 8))
    use_nli = str(se_cfg.get("cluster_method", "lexical")) == "nli"
    est = estimate_se_cost(
        n_questions=n_q,
        k=k,
        avg_tokens=float(cfg.get("max_new_tokens", 24)) * 0.65,
        model_params_b=3.0 if "tiny" not in str(cfg.get("primary_model", "")) else 0.001,
        use_nli=use_nli,
    )
    text = json.dumps(est, indent=2)
    print(text)
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
