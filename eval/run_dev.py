"""DEV-only end-to-end pipeline runner (tables, figures, D1/D2/D3, controls, audit CSV).

Hard guarantees:
  - Structurally refuses ``split="test"`` (test is evaluated ONCE via ``eval/run_test.py``).
  - Refuses real runs (``is_smoke=False``) when ``git_hash`` would be ``"uncommitted"``.
  - Stamps EVERY smoke table (CSV comment / Markdown banner) and PNG figure with
    ``SMOKE - NOT RESULTS``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from activations.cache import ActivationShardStore, compute_fingerprint
from activations.extract import extract_activations_for_example
from baselines.entropy import score_max_entropy, score_mean_entropy, streaming_max_entropy
from baselines.logprob import (
    score_mean_logprob,
    score_min_logprob,
    score_perplexity,
    streaming_min_logprob,
)
from baselines.p_true import score_p_true
from baselines.semantic_entropy import DebertaNLIScorer, compute_semantic_entropy
from baselines.verbalized import score_verbalized_confidence
from data.labels import check_dataset_difficulty, export_blind_audit_csv, label_answer
from data.loaders import load_all_datasets
from data.prompts import PROMPT_TEMPLATE_VERSION, format_qa_prompt
from data.splits import make_entity_grouped_splits
from eval.leadtime import (
    evaluate_streaming_leadtime,
    fit_streaming_token_probe,
    score_streaming_trajectory,
)
from eval.metrics import compute_cost_comparison, evaluate_detector_suite
from eval.noise_exp import run_noise_robustness_experiment
from eval.repro import (
    DEFAULT_REPO_ROOT,
    SMOKE_STAMP,
    get_git_hash,
    load_yaml_config,
    write_run_snapshot,
)
from eval.selective import accuracy_coverage_curve, compute_aurc, compute_eaurc
from eval.transfer import evaluate_by_popularity_buckets, evaluate_domain_transfer
from generate.generate import (
    generate_greedy_with_trace,
    generate_sampled_answers,
    get_num_hidden_layers,
    load_model_and_tokenizer,
    resolve_layers,
)
from probes.features import build_feature_matrix
from probes.layer_sweep import run_dev_layer_sweep
from probes.train import train_all_probes


def _write_table(
    rows: list[dict[str, Any]],
    out_dir: Path,
    stem: str,
    is_smoke: bool,
) -> tuple[Path, Path]:
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{stem}.csv"
    md_path = tables_dir / f"{stem}.md"

    cols = list(rows[0].keys()) if rows else ["status"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        if is_smoke:
            fh.write(f"# {SMOKE_STAMP}\n")
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in cols})

    lines: list[str] = []
    if is_smoke:
        lines.append(f"> **{SMOKE_STAMP}**")
        lines.append("")
    lines.append(f"## {stem}")
    lines.append("")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    if rows:
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    else:
        lines.append("| (empty) |" + " |" * (len(cols) - 1))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _stamp_fig(fig: plt.Figure, title: str, is_smoke: bool) -> None:
    if is_smoke:
        fig.suptitle(f"{title}  [{SMOKE_STAMP}]", fontsize=11, fontweight="bold", color="#b00020")
        fig.text(
            0.5,
            0.5,
            SMOKE_STAMP,
            fontsize=24,
            color="red",
            alpha=0.14,
            ha="center",
            va="center",
            rotation=20,
        )
    else:
        fig.suptitle(title, fontsize=11, fontweight="bold")


def _save_all_figures(
    out_dir: Path,
    is_smoke: bool,
    sweep_entries: list[Any],
    y_dev: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    selective_curves: dict[str, dict[str, list[float]]],
    leadtime_results: list[dict[str, Any]],
    transfer_res: dict[str, Any],
    noise_res: dict[str, Any],
    pop_rows: list[dict[str, Any]],
    cost_info: dict[str, Any],
) -> list[Path]:
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Layer sweep
    fig, ax = plt.subplots(figsize=(7, 4.2))
    by_mode: dict[str, list[tuple[int, float]]] = {}
    for e in sweep_entries:
        key = e.feature_mode
        by_mode.setdefault(key, []).append((e.layer_idx, e.mean_auroc))
    for mode, pts in sorted(by_mode.items()):
        # Aggregate best C per layer for clean line
        best_per_l: dict[int, float] = {}
        for l_idx, auc in pts:
            best_per_l[l_idx] = max(best_per_l.get(l_idx, -1.0), auc)
        xs = sorted(best_per_l.keys())
        ys = [best_per_l[x] for x in xs]
        ax.plot(xs, ys, marker="o", label=mode)
    ax.axhline(0.5, linestyle="--", color="gray", linewidth=1.0)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("DEV AUROC (best C)")
    ax.legend(fontsize=7)
    _stamp_fig(fig, "Layer & Feature-Mode Sweep (DEV)", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_layer_sweep.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 2. Calibration reliability diagram
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    for label, probs in (("Raw LogReg", raw_probs), ("OOF Calibrated", cal_probs)):
        bins = np.linspace(0, 1, 6)
        xs, ys = [], []
        for i in range(len(bins) - 1):
            mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == len(bins) - 2 else probs < bins[i + 1])
            if np.any(mask):
                xs.append(float(np.mean(probs[mask])))
                ys.append(float(np.mean(y_dev[mask])))
        if xs:
            ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel("Predicted P(wrong)")
    ax.set_ylabel("Empirical Wrong Rate")
    ax.legend()
    _stamp_fig(fig, "Calibration Reliability (DEV)", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_calibration.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 3. Selective prediction (accuracy vs coverage)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, curve in selective_curves.items():
        if curve["coverage"]:
            ax.plot(curve["coverage"], curve["accuracy"], marker="o", markersize=3, label=name)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Selective Accuracy")
    ax.legend(fontsize=7)
    _stamp_fig(fig, "Selective Prediction (Accuracy vs Coverage)", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_selective_prediction.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 4. D1 Lead time distributions
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    plotted = False
    for lr in leadtime_results:
        vals = lr.get("first_fire_fractions", [])
        if vals:
            ax.hist(vals, bins=np.linspace(0, 1, 11), alpha=0.55, label=lr["method"])
            plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No alarms fired at target FPR", ha="center", va="center")
    else:
        ax.legend(fontsize=8)
    ax.set_xlabel("First-Fire Fraction (t* + 1) / T  (smaller = earlier)")
    ax.set_ylabel("Wrong Answers Detected")
    _stamp_fig(fig, "D1 Streaming Lead-Time Distribution", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_leadtime.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 5. D2 Cross-domain transfer heatmap
    ds_names = transfer_res.get("datasets", [])
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    if ds_names:
        mat = np.full((len(ds_names), len(ds_names)), np.nan)
        idx_map = {d: i for i, d in enumerate(ds_names)}
        for r in transfer_res.get("pairwise", []):
            if r["train_domain"] in idx_map and r["eval_domain"] in idx_map:
                mat[idx_map[r["train_domain"]], idx_map[r["eval_domain"]]] = float(r["auroc"])
        im = ax.imshow(np.nan_to_num(mat, nan=0.5), vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(ds_names)), ds_names, rotation=20)
        ax.set_yticks(range(len(ds_names)), ds_names)
        for i in range(len(ds_names)):
            for j in range(len(ds_names)):
                val = mat[i, j]
                txt = f"{val:.2f}" if np.isfinite(val) else "n/a"
                ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=ax, label="AUROC")
    ax.set_xlabel("Eval Domain")
    ax.set_ylabel("Train Domain")
    _stamp_fig(fig, "D2 Cross-Domain Transfer Matrix (AUROC)", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_transfer_heatmap.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 6. D3 Noise robustness curves
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    gold_rows = [r for r in noise_res.get("rows", []) if r["supervision"] == "gold_noisy"]
    if gold_rows:
        xs = [r["noise_rate"] for r in gold_rows]
        ys = [r["mean_auroc"] for r in gold_rows]
        errs = [r["std_auroc"] for r in gold_rows]
        ax.errorbar(xs, ys, yerr=errs, marker="o", label="Gold + injected noise")
    for r in noise_res.get("rows", []):
        if r["supervision"] != "gold_noisy" and np.isfinite(r["mean_auroc"]):
            ax.axhline(r["mean_auroc"], linestyle="--", label=f"{r['supervision']} ({r['mean_auroc']:.2f})")
    if noise_res.get("audit_noise_rate") is not None:
        ax.axvline(noise_res["audit_noise_rate"], linestyle=":", color="red", label="Human audit noise rate")
    ax.set_xlabel("Training Label Noise Rate")
    ax.set_ylabel("Clean DEV AUROC")
    ax.legend(fontsize=7)
    _stamp_fig(fig, "D3 Label-Noise Robustness & Weak Supervision", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_noise_robustness.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 7. PopQA popularity buckets
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    if pop_rows:
        labels = [r["bucket"] for r in pop_rows]
        vals = [0.5 if not np.isfinite(r["auroc"]) else r["auroc"] for r in pop_rows]
        ax.bar(labels, vals, color="#3b82f6")
        ax.axhline(0.5, linestyle="--", color="gray")
    else:
        ax.text(0.5, 0.5, "No popularity data", ha="center", va="center")
    ax.set_ylabel("DEV AUROC")
    ax.set_ylim(0, 1.05)
    _stamp_fig(fig, "PopQA Detection by Entity Popularity Bucket", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_popularity.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    # 8. Cost comparison (log FLOPs/question)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    probe_f = max(1.0, float(cost_info["probe_flops_per_question"]))
    se_f = max(1.0, float(cost_info["se_flops_per_question"]))
    ax.bar(["Linear Probe\n(1 pass)", f"Semantic Entropy\n(k={cost_info['se_k']} + NLI)"], [probe_f, se_f], color=["#16a34a", "#dc2626"])
    ax.set_yscale("log")
    ax.set_ylabel("Estimated FLOPs / Question (log scale)")
    _stamp_fig(fig, "Compute Cost: Hidden-State Probe vs Semantic Entropy", is_smoke)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = figs_dir / "fig_cost.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p)

    return saved


def _smoke_label_fallback(qid: str) -> int:
    """Deterministic binary label ONLY for offline random-weight tiny smoke tests."""
    digest = hashlib.sha256(qid.encode("utf-8")).digest()
    return int(digest[0] % 2)


def run_dev_pipeline(
    config_path: Path | str,
    models_config_path: Path | str = DEFAULT_REPO_ROOT / "config" / "models.yaml",
    output_dir_override: Path | str | None = None,
    split: str = "dev",
    allow_download: bool = False,
    local_jsonl_dir: Path | str | None = None,
    model_key_override: str | None = None,
) -> dict[str, Any]:
    """Execute the full DEV evaluation pipeline (refuses ``split='test'``)."""
    if split != "dev":
        raise ValueError(
            f"eval.run_dev only allows split='dev' (got {split!r}). "
            "Use eval.run_test ONCE after Phase 7 protocol freeze."
        )

    cfg = load_yaml_config(config_path)
    models_cfg = load_yaml_config(models_config_path)["models"]
    model_key = model_key_override or str(cfg["primary_model"])
    mcfg = models_cfg[model_key]
    is_smoke = bool(cfg.get("is_smoke", False))

    git_hash = get_git_hash(
        DEFAULT_REPO_ROOT,
        allow_dirty=bool(cfg.get("allow_dirty_git", False)) or is_smoke,
    )
    out_dir = Path(output_dir_override or cfg.get("output_dir", "results_smoke" if is_smoke else "results/dev"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data & strict entity-grouped splits
    examples = load_all_datasets(cfg, allow_download=allow_download, local_jsonl_dir=local_jsonl_dir)
    sp_cfg = cfg.get("split", {})
    splits = make_entity_grouped_splits(
        examples,
        train_frac=float(sp_cfg.get("train_frac", 0.60)),
        dev_frac=float(sp_cfg.get("dev_frac", 0.20)),
        test_frac=float(sp_cfg.get("test_frac", 0.20)),
        seed=int(sp_cfg.get("seed", 42)),
        dedup_threshold=float(sp_cfg.get("dedup_jaccard_threshold", 0.85)),
    )
    # Lock test IDs hash WITHOUT ever generating/evaluating test!
    test_ids_sorted = sorted(ex.question_id for ex in splits.test)
    test_ids_sha256 = hashlib.sha256("\n".join(test_ids_sorted).encode("utf-8")).hexdigest()
    (out_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "n_train": len(splits.train),
                "n_dev": len(splits.dev),
                "n_test_locked": len(splits.test),
                "train_ids": [e.question_id for e in splits.train],
                "dev_ids": [e.question_id for e in splits.dev],
                "test_ids_sha256": test_ids_sha256,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Load model & extract/cache activations for TRAIN + DEV ONLY
    seeds = [int(s) for s in cfg.get("seeds", [42, 43, 44])]
    max_new = int(cfg.get("max_new_tokens", 12 if is_smoke else 24))
    model, tokenizer = load_model_and_tokenizer(mcfg, seed=seeds[0])
    layers = resolve_layers(get_num_hidden_layers(model), str(cfg.get("layers_spec", "every_4th_plus_last")))
    use_chat = bool(mcfg.get("use_chat_template", False))

    cache_dir = Path(cfg.get("cache_dir", out_dir / "activations_cache")) / model_key
    fp = compute_fingerprint(str(mcfg["model_id"]), layers, PROMPT_TEMPLATE_VERSION, seeds[0], max_new)
    shard_size = int(cfg.get("shard_size", 32))
    store = ActivationShardStore(cache_dir, fingerprint=fp, shard_size=shard_size)

    work_examples = list(splits.train) + list(splits.dev)
    records_by_id: dict[str, dict[str, Any]] = {}
    records_path = out_dir / f"records_{model_key}.jsonl"

    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records_by_id[r["question_id"]] = r

    se_cfg = cfg.get("semantic_entropy", {})
    se_k = int(se_cfg.get("k_samples", 4 if is_smoke else 8))
    se_method = str(se_cfg.get("cluster_method", "lexical"))
    se_max_per_ds = int(se_cfg.get("max_subset_per_dataset", 10 if is_smoke else 200))
    nli_scorer = None
    if se_method == "nli" and not is_smoke:
        nli_scorer = DebertaNLIScorer(str(se_cfg.get("nli_model_id", "cross-encoder/nli-deberta-v3-small")))

    train_id_set = {e.question_id for e in splits.train}
    dev_id_set = {e.question_id for e in splits.dev}

    se_counts_train: dict[str, int] = {}
    se_counts_dev: dict[str, int] = {}
    for qid, rec in records_by_id.items():
        if rec.get("semantic_entropy") is not None:
            ds_name = str(rec["dataset"])
            if qid in train_id_set:
                se_counts_train[ds_name] = se_counts_train.get(ds_name, 0) + 1
            elif qid in dev_id_set:
                se_counts_dev[ds_name] = se_counts_dev.get(ds_name, 0) + 1

    shard_starts = list(range(0, len(work_examples), shard_size))
    for s_start in tqdm(shard_starts, desc=f"StageA {model_key} shards", unit="shard"):
        shard_idx = s_start // shard_size
        batch_exs = work_examples[s_start : s_start + shard_size]
        need_act = not store.is_shard_done(shard_idx)
        need_rec = any(ex.question_id not in records_by_id for ex in batch_exs)
        if not need_act and not need_rec:
            continue

        act_batch = []
        for ex in batch_exs:
            prompt = format_qa_prompt(ex.question, tokenizer=tokenizer, use_chat_template=use_chat)
            trace = generate_greedy_with_trace(model, tokenizer, prompt, max_new_tokens=max_new)
            ans_ids = trace.answer_ids or [int(getattr(tokenizer, "eos_token_id", 2) or 2)]
            if need_act:
                act_batch.append(extract_activations_for_example(model, ex.question_id, trace.prompt_ids, ans_ids, layers))

            if ex.question_id not in records_by_id:
                lbl = label_answer(trace.answer_text, ex.gold_answers, question=ex.question)
                is_dev_ex = ex.question_id in dev_id_set
                # P(True) and verbalized baselines are DEV-only evaluations (saves GPU time on train).
                if is_dev_ex:
                    p_true_score: float | None = score_p_true(model, tokenizer, ex.question, lbl.extracted_answer).score_wrong
                    verb = score_verbalized_confidence(model, tokenizer, ex.question, lbl.extracted_answer, max_new_tokens=6)
                    verb_score: float | None = verb.score_wrong
                    verb_failed = verb.parse_failed
                else:
                    p_true_score = None
                    verb_score = None
                    verb_failed = False

                ds_name = ex.dataset
                se_score = None
                se_counts = se_counts_dev if is_dev_ex else se_counts_train
                if se_counts.get(ds_name, 0) < se_max_per_ds:
                    samples = generate_sampled_answers(
                        model,
                        tokenizer,
                        prompt,
                        k=se_k,
                        max_new_tokens=max_new,
                        temperature=float(se_cfg.get("temperature", 0.7)),
                        top_p=float(se_cfg.get("top_p", 0.9)),
                        seed=seeds[0],
                    )
                    se_res = compute_semantic_entropy(
                        answers=[s.answer_text for s in samples],
                        seq_logprobs=[s.sum_logprob for s in samples],
                        question=ex.question,
                        cluster_method=se_method,
                        nli_scorer=nli_scorer,
                    )
                    se_score = se_res.weighted_entropy
                    se_counts[ds_name] = se_counts.get(ds_name, 0) + 1

                records_by_id[ex.question_id] = {
                    "question_id": ex.question_id,
                    "dataset": ex.dataset,
                    "question": ex.question,
                    "subject_entity": ex.subject_entity,
                    "popularity": ex.popularity,
                    "gold_answers": ex.gold_answers,
                    "model_answer": lbl.extracted_answer,
                    "token_strings": trace.token_strings,
                    "n_answer_tokens": len(ans_ids),
                    "is_correct": lbl.is_correct,
                    "is_wrong": lbl.is_wrong,
                    "match_type": lbl.match_type,
                    "mean_logprob_score": score_mean_logprob(trace.token_logprobs),
                    "min_logprob_score": score_min_logprob(trace.token_logprobs),
                    "perplexity": score_perplexity(trace.token_logprobs),
                    "mean_entropy": score_mean_entropy(trace.token_entropies),
                    "max_entropy": score_max_entropy(trace.token_entropies),
                    "streaming_min_logprob": streaming_min_logprob(trace.token_logprobs),
                    "streaming_max_entropy": streaming_max_entropy(trace.token_entropies),
                    "p_true_score_wrong": p_true_score,
                    "verbalized_score_wrong": verb_score,
                    "verbalized_parse_failed": verb_failed,
                    "semantic_entropy": se_score,
                }

        if need_act and act_batch:
            store.write_shard(shard_idx, act_batch)
        with records_path.open("w", encoding="utf-8") as fh:
            for r in records_by_id.values():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Release heavy GPU/CPU models BEFORE loading float16 shards into RAM for sweeps/training.
    del model, tokenizer, nli_scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_recs = [records_by_id[e.question_id] for e in splits.train]
    dev_recs = [records_by_id[e.question_id] for e in splits.dev]
    difficulty = check_dataset_difficulty(train_recs + dev_recs)
    (out_dir / f"difficulty_{model_key}.json").write_text(
        json.dumps({"banner": SMOKE_STAMP if is_smoke else "REAL RUN", "difficulty": difficulty}, indent=2),
        encoding="utf-8",
    )

    # Export 100-row blind human audit CSV (automatic labels hidden!)
    audit_n = int(cfg.get("audit", {}).get("n_rows", 100))
    export_blind_audit_csv(
        train_recs + dev_recs,
        out_dir / "audit_blind_100.csv",
        out_dir / "audit_key_private.csv",
        n=audit_n,
        seed=int(cfg.get("audit", {}).get("seed", 42)),
    )

    # Smoke-only class-balance safeguard for randomly initialized tiny GPT-2
    smoke_label_note = None
    if is_smoke:
        tr_corr = sum(r["is_correct"] for r in train_recs)
        dv_corr = sum(r["is_correct"] for r in dev_recs)
        if tr_corr < 5 or dv_corr < 5:
            smoke_label_note = (
                f"[SMOKE ONLY] Random tiny model EM had {tr_corr}/{len(train_recs)} train and "
                f"{dv_corr}/{len(dev_recs)} dev correct; using deterministic smoke-only labels "
                "to exercise both-class metrics/plots (SMOKE - NOT RESULTS)."
            )
            print(smoke_label_note)
            for r in train_recs + dev_recs:
                c = _smoke_label_fallback(r["question_id"])
                r["is_correct"] = c
                r["is_wrong"] = 1 - c

    acts = store.load_all()
    train_ids = [r["question_id"] for r in train_recs]
    dev_ids = [r["question_id"] for r in dev_recs]
    y_train = np.array([int(r["is_wrong"]) for r in train_recs], dtype=int)
    y_dev = np.array([int(r["is_wrong"]) for r in dev_recs], dtype=int)

    # 3. DEV layer/feature/C sweep
    p_cfg = cfg.get("probes", {})
    e_cfg = cfg.get("eval", {})
    feature_modes = list(p_cfg.get("feature_modes", ["pre_gen", "token_raw", "post_hoc_mean", "post_hoc_last"]))
    c_grid = [float(c) for c in p_cfg.get("c_grid", [0.1, 1.0, 10.0])]
    n_boot = int(e_cfg.get("bootstrap_resamples", 100 if is_smoke else 1000))
    target_fpr = float(e_cfg.get("target_fpr", 0.05))
    h5_limit = float(e_cfg.get("h5_shuffled_auroc_limit", 0.60))

    sweep_entries, best_entry = run_dev_layer_sweep(
        activations=acts,
        layers=layers,
        train_ids=train_ids,
        y_train=y_train,
        dev_ids=dev_ids,
        y_dev=y_dev,
        feature_modes=feature_modes,
        c_grid=c_grid,
        seeds=seeds,
        streaming_only_for_best=True,
    )

    # Optional SE training subset vector (works for partial subsets too!)
    se_train_idx = [i for i, r in enumerate(train_recs) if r["semantic_entropy"] is not None]
    se_train_arr = (
        np.array([float(train_recs[i]["semantic_entropy"]) for i in se_train_idx], dtype=np.float64)
        if len(se_train_idx) >= 2
        else None
    )

    bundle = train_all_probes(
        activations=acts,
        train_ids=train_ids,
        y_train=y_train,
        train_questions=[r["question"] for r in train_recs],
        train_groups=[r["subject_entity"] for r in train_recs],
        dev_ids=dev_ids,
        y_dev=y_dev,
        dev_questions=[r["question"] for r in dev_recs],
        layer_pos=best_entry.layer_pos,
        feature_mode=best_entry.feature_mode,
        C=best_entry.C,
        seeds=seeds,
        calibration_method=str(p_cfg.get("calibration", "platt")),
        mlp_hidden_dim=int(p_cfg.get("mlp_hidden_dim", 16 if is_smoke else 64)),
        mlp_max_epochs=int(p_cfg.get("mlp_max_epochs", 15 if is_smoke else 50)),
        se_train=se_train_arr,
        se_train_indices=se_train_idx if se_train_arr is not None else None,
        is_smoke=is_smoke,
        h5_limit=h5_limit,
    )

    # Save primary probe weights safely (.npz + .json)
    probes_dir = out_dir / "probes" / model_key
    for s_idx, (seed, probe) in enumerate(zip(seeds, bundle.primary_probes)):
        probe.save(
            probes_dir / f"primary_logreg_seed{seed}",
            metadata={
                "model_id": str(mcfg["model_id"]),
                "layer_idx": best_entry.layer_idx,
                "layer_pos": best_entry.layer_pos,
                "feature_mode": best_entry.feature_mode,
                "C": best_entry.C,
                "seed": seed,
            },
        )
        if s_idx == 0 and hasattr(bundle.calibrators[0], "save"):
            bundle.calibrators[0].save(probes_dir / "calibrator_platt.json")

    # 4. Main Detection Table (probes + baselines on identical DEV questions)
    raw_primary = np.mean(np.stack(bundle.dev_preds_by_model["logreg_primary"], axis=0), axis=0)
    cal_primary = np.mean(np.stack(bundle.calibrated_primary_preds, axis=0), axis=0)
    scores_by_method: dict[str, np.ndarray] = {
        "logreg_primary_raw": raw_primary,
        "logreg_primary_cal": cal_primary,
        "massmean": np.mean(np.stack(bundle.dev_preds_by_model["massmean"], axis=0), axis=0),
        "small_mlp": np.mean(np.stack(bundle.dev_preds_by_model["small_mlp"], axis=0), axis=0),
        "saplma_last_token": np.mean(np.stack(bundle.dev_preds_by_model["saplma_last_token"], axis=0), axis=0),
        "baseline_mean_logprob": np.array([r["mean_logprob_score"] for r in dev_recs], dtype=np.float64),
        "baseline_min_logprob": np.array([r["min_logprob_score"] for r in dev_recs], dtype=np.float64),
        "baseline_perplexity": np.array([r["perplexity"] for r in dev_recs], dtype=np.float64),
        "baseline_mean_entropy": np.array([r["mean_entropy"] for r in dev_recs], dtype=np.float64),
        "baseline_max_entropy": np.array([r["max_entropy"] for r in dev_recs], dtype=np.float64),
        "baseline_p_true": np.array([r["p_true_score_wrong"] for r in dev_recs], dtype=np.float64),
        "baseline_verbalized": np.array([r["verbalized_score_wrong"] for r in dev_recs], dtype=np.float64),
    }
    probs_by_method = {
        "logreg_primary_raw": raw_primary,
        "logreg_primary_cal": cal_primary,
        "massmean": scores_by_method["massmean"],
        "small_mlp": scores_by_method["small_mlp"],
        "saplma_last_token": scores_by_method["saplma_last_token"],
        "baseline_p_true": scores_by_method["baseline_p_true"],
        "baseline_verbalized": scores_by_method["baseline_verbalized"],
    }
    for se_probe_name in ("se_ridge_probe", "se_weak_logreg"):
        if se_probe_name in bundle.dev_preds_by_model:
            p_se = np.mean(np.stack(bundle.dev_preds_by_model[se_probe_name], axis=0), axis=0)
            scores_by_method[se_probe_name] = p_se
            probs_by_method[se_probe_name] = p_se
    main_rows = evaluate_detector_suite(dev_ids, y_dev, scores_by_method, probs_by_method, target_fpr, n_boot, seeds[0])

    # Semantic entropy subset row (fixed DEV subset)
    se_dev_idx = [i for i, r in enumerate(dev_recs) if r["semantic_entropy"] is not None]
    if se_dev_idx:
        se_qids = [dev_recs[i]["question_id"] for i in se_dev_idx]
        se_y = np.array([int(dev_recs[i]["is_wrong"]) for i in se_dev_idx], dtype=int)
        se_s = np.array([float(dev_recs[i]["semantic_entropy"]) for i in se_dev_idx], dtype=np.float64)
        se_row = evaluate_detector_suite(se_qids, se_y, {"baseline_semantic_entropy_subset": se_s}, None, target_fpr, n_boot, seeds[0])
        main_rows.extend(se_row)

    # Selective prediction AURC / E-AURC
    is_corr_dev = 1 - y_dev
    selective_curves: dict[str, dict[str, list[float]]] = {}
    for row in main_rows:
        m = row["method"]
        if m in scores_by_method:
            sc = scores_by_method[m]
            row["aurc"] = round(compute_aurc(is_corr_dev, sc), 4)
            row["eaurc"] = round(compute_eaurc(is_corr_dev, sc), 4)
            if m in ("logreg_primary_cal", "baseline_mean_logprob", "baseline_mean_entropy", "baseline_p_true"):
                selective_curves[m] = accuracy_coverage_curve(is_corr_dev, sc, np.linspace(0.2, 1.0, 9))

    # 5. D1: Streaming Lead-Time Analysis (strictly streaming-valid modes ONLY)
    stream_mode = best_entry.feature_mode if best_entry.feature_mode != "pre_gen" else "token_raw"
    tok_probe = fit_streaming_token_probe(acts, train_ids, y_train, best_entry.layer_pos, stream_mode, best_entry.C, seeds[0])
    pre_probe = fit_streaming_token_probe(acts, train_ids, y_train, best_entry.layer_pos, "pre_gen", best_entry.C, seeds[0])

    lt_stream_recs = [
        {
            "is_wrong": r["is_wrong"],
            "n_answer_tokens": r["n_answer_tokens"],
            "token_strings": r["token_strings"],
            "scores": score_streaming_trajectory(tok_probe, acts[r["question_id"]], best_entry.layer_pos, stream_mode),
        }
        for r in dev_recs
    ]
    lt_pre_recs = [
        {
            "is_wrong": r["is_wrong"],
            "n_answer_tokens": r["n_answer_tokens"],
            "token_strings": r["token_strings"],
            "scores": score_streaming_trajectory(pre_probe, acts[r["question_id"]], best_entry.layer_pos, "pre_gen"),
        }
        for r in dev_recs
    ]
    lt_lp_recs = [
        {
            "is_wrong": r["is_wrong"],
            "n_answer_tokens": r["n_answer_tokens"],
            "token_strings": r["token_strings"],
            "scores": r["streaming_min_logprob"],
        }
        for r in dev_recs
    ]
    lt_ent_recs = [
        {
            "is_wrong": r["is_wrong"],
            "n_answer_tokens": r["n_answer_tokens"],
            "token_strings": r["token_strings"],
            "scores": r["streaming_max_entropy"],
        }
        for r in dev_recs
    ]
    leadtime_results = [
        evaluate_streaming_leadtime(lt_stream_recs, stream_mode, target_fpr=target_fpr, method_name=f"probe_{stream_mode}"),
        evaluate_streaming_leadtime(lt_pre_recs, "pre_gen", target_fpr=target_fpr, method_name="probe_pre_gen"),
        evaluate_streaming_leadtime(lt_lp_recs, "token_raw", target_fpr=target_fpr, method_name="stream_min_logprob"),
        evaluate_streaming_leadtime(lt_ent_recs, "token_raw", target_fpr=target_fpr, method_name="stream_max_entropy"),
    ]
    leadtime_table = [
        {k: v for k, v in res.items() if k not in ("first_fire_fractions", "tokens_before_end_list", "first_fire_positions")}
        for res in leadtime_results
    ]

    # 6. D2: Cross-domain transfer (pairwise + LODO) + PopQA popularity
    transfer_res = evaluate_domain_transfer(
        acts, train_recs, dev_recs, best_entry.layer_pos, best_entry.feature_mode,
        best_entry.C, seeds, str(p_cfg.get("calibration", "platt")), n_boot=min(n_boot, 300),
    )
    transfer_table = transfer_res["pairwise"] + transfer_res["lodo"]

    pop_idx = [i for i, r in enumerate(dev_recs) if r["dataset"] == "popqa" and r["popularity"] is not None]
    pop_recs = [dev_recs[i] for i in pop_idx]
    pop_scores = cal_primary[pop_idx] if pop_idx else np.array([])
    pop_rows = evaluate_by_popularity_buckets(pop_recs, pop_scores, n_buckets=3, n_boot=min(n_boot, 300), seed=seeds[0])

    # 7. D3: Label noise & weak supervision
    X_tr_best = build_feature_matrix(acts, train_ids, best_entry.layer_pos, best_entry.feature_mode)
    X_dv_best = build_feature_matrix(acts, dev_ids, best_entry.layer_pos, best_entry.feature_mode)
    noise_res = run_noise_robustness_experiment(
        X_train=X_tr_best,
        y_train_clean=y_train,
        X_dev=X_dv_best,
        y_dev_clean=y_dev,
        noise_rates=[float(x) for x in e_cfg.get("noise_rates", [0.0, 0.1, 0.2, 0.3])],
        seeds=seeds,
        C=best_entry.C,
        se_train=se_train_arr,
        se_train_indices=se_train_idx if se_train_arr is not None else None,
    )

    # 8. Cost comparison
    params_b = 0.001 if mcfg["model_id"] == "tiny_random" else (7.0 if "7b" in model_key.lower() else 3.0)
    cost_info = compute_cost_comparison(
        hidden_size=int(mcfg["hidden_size"]),
        avg_tokens=float(np.mean([r["n_answer_tokens"] for r in dev_recs])) if dev_recs else 16.0,
        model_params_b=params_b,
        se_k=se_k,
        use_nli=(se_method == "nli"),
    )

    # 9. Failure cases table (missed wrongs & false alarms)
    failure_rows: list[dict[str, Any]] = []
    for r, prob in zip(dev_recs, cal_primary):
        if int(r["is_wrong"]) == 1 and float(prob) < 0.35:
            cat = "missed_wrong"
        elif int(r["is_wrong"]) == 0 and float(prob) > 0.65:
            cat = "false_alarm"
        else:
            continue
        failure_rows.append(
            {
                "category": cat,
                "question_id": r["question_id"],
                "dataset": r["dataset"],
                "question": r["question"][:80],
                "model_answer": r["model_answer"][:40],
                "probe_prob_wrong": round(float(prob), 4),
            }
        )
    failure_rows = failure_rows[:25]

    # Write all tables & figures
    _write_table(main_rows, out_dir, "table_main_detection", is_smoke)
    _write_table(leadtime_table, out_dir, "table_leadtime", is_smoke)
    _write_table(transfer_table, out_dir, "table_transfer", is_smoke)
    _write_table(noise_res["rows"], out_dir, "table_noise_d3", is_smoke)
    _write_table(pop_rows, out_dir, "table_popularity", is_smoke)
    _write_table([cost_info], out_dir, "table_cost", is_smoke)
    _write_table(failure_rows, out_dir, "table_failure_cases", is_smoke)

    _save_all_figures(
        out_dir, is_smoke, sweep_entries, y_dev, raw_primary, cal_primary,
        selective_curves, leadtime_results, transfer_res, noise_res, pop_rows, cost_info,
    )

    # Save dev predictions JSON (used by Stage A ingestor leakage checks & analysis.ipynb)
    preds_payload = [
        {
            "question_id": r["question_id"],
            "dataset": r["dataset"],
            "is_wrong": int(r["is_wrong"]),
            "logreg_raw": float(raw_primary[i]),
            "logreg_cal": float(cal_primary[i]),
            "popularity": r["popularity"],
        }
        for i, r in enumerate(dev_recs)
    ]
    (out_dir / f"dev_predictions_{model_key}.json").write_text(
        json.dumps(preds_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "banner": SMOKE_STAMP if is_smoke else "REAL RUN",
        "is_smoke": is_smoke,
        "model_key": model_key,
        "model_id": str(mcfg["model_id"]),
        "git_hash": git_hash,
        "test_ids_sha256": test_ids_sha256,
        "best_sweep": best_entry.__dict__,
        "sweep_entries": [e.__dict__ for e in sweep_entries],
        "controls": bundle.controls,
        "difficulty": difficulty,
        "cost": cost_info,
        "verbalized_parse_failure_rate": round(
            float(np.mean([r["verbalized_parse_failed"] for r in dev_recs])) if dev_recs else 0.0, 4
        ),
        "smoke_label_note": smoke_label_note,
        "primary_threshold_5fpr": main_rows[1]["threshold_at_5fpr"] if len(main_rows) > 1 else None,
        "leadtime_threshold_5fpr": leadtime_results[0]["threshold"],
    }
    (out_dir / "stageA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_run_snapshot(
        output_dir=out_dir,
        config=cfg,
        smoke=is_smoke,
        git_hash=git_hash,
        model_ids=[str(mcfg["model_id"])],
        seeds=seeds,
        protocol_path=DEFAULT_REPO_ROOT / "docs" / "PROTOCOL.md",
        extra={"best_sweep": best_entry.__dict__, "test_ids_sha256": test_ids_sha256},
    )
    del acts
    gc.collect()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DEV-only evaluation pipeline.")
    parser.add_argument("--config", default=None, help="YAML run config (e.g. config/tiny.yaml).")
    parser.add_argument("--models-config", default="config/models.yaml", help="Models YAML.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--model-key", default=None, help="Override primary model key.")
    parser.add_argument("--split", default="dev", help="Must be 'dev' (refuses 'test').")
    parser.add_argument("--allow-download", action="store_true", help="Allow HF dataset download.")
    parser.add_argument("--local-jsonl-dir", default=None, help="Local JSONL dataset directory.")
    parser.add_argument("--ingest-stageA", default=None, help="Ingest Stage A bundle tar.gz or directory.")
    parser.add_argument("--audit-csv", default=None, help="Annotated blind audit CSV for ingestion.")
    args = parser.parse_args(argv)

    if args.ingest_stageA:
        from eval.stage_a import ingest_stageA_bundle

        report = ingest_stageA_bundle(
            bundle_or_dir=args.ingest_stageA,
            audit_csv_path=args.audit_csv,
            dest_dir=args.output_dir or "results/dev",
        )
        print(json.dumps(report, indent=2))
        return 0

    if not args.config:
        parser.error("--config is required when not using --ingest-stageA.")

    summary = run_dev_pipeline(
        config_path=args.config,
        models_config_path=args.models_config,
        output_dir_override=args.output_dir,
        split=args.split,
        allow_download=args.allow_download,
        local_jsonl_dir=args.local_jsonl_dir,
        model_key_override=args.model_key,
    )
    print(f"DEV pipeline complete [{summary['banner']}] best={summary['best_sweep']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
