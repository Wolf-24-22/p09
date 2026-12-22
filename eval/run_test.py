"""One-shot held-out TEST evaluation pipeline, bundle packager, and strict ingestor.

Enforces ALL five safety guards before touching the held-out test split:
  1. Clean ``git_hash`` (refuses ``"uncommitted"``).
  2. ``docs/PROTOCOL.md`` explicitly declares ``FROZEN: true``.
  3. ``--expected-protocol-hash`` matches the exact SHA-256 of ``docs/PROTOCOL.md``.
  4. Explicit ``--confirm-one-shot-test`` confirmation flag.
  5. ``output_dir / "run_snapshot.json"`` does NOT already exist (prevents reruns).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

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
from data.labels import check_dataset_difficulty, label_answer
from data.loaders import load_all_datasets
from data.prompts import format_qa_prompt
from data.splits import assert_no_leakage, make_entity_grouped_splits
from eval.leadtime import (
    evaluate_streaming_leadtime,
    fit_streaming_token_probe,
    score_streaming_trajectory,
)
from eval.metrics import compute_cost_comparison, evaluate_detector_suite
from eval.noise_exp import run_noise_robustness_experiment
from eval.repro import (
    DEFAULT_REPO_ROOT,
    compute_file_sha256,
    get_git_hash,
    load_yaml_config,
    read_protocol_info,
    write_run_snapshot,
)
from eval.run_dev import _save_all_figures, _write_table
from eval.selective import accuracy_coverage_curve, compute_aurc, compute_eaurc
from eval.stage_a import EXCLUDED_DIR_NAMES, EXCLUDED_SUFFIXES
from eval.transfer import evaluate_by_popularity_buckets, evaluate_domain_transfer
from generate.generate import (
    generate_greedy_with_trace,
    generate_sampled_answers,
    load_model_and_tokenizer,
)
from probes.calibrate import PlattCalibrator
from probes.features import build_feature_matrix
from probes.layer_sweep import SweepEntry
from probes.logreg import L2LogisticProbe, SAPLMAProbe, SELinearProbe, SEWeakLogisticProbe
from probes.massmean import MassMeanProbe
from probes.mlp import SmallMLPProbe
from probes.train import ProtocolViolationH5Error, run_controls


class OneShotTestGuardError(RuntimeError):
    """Raised whenever any precondition for the one-shot TEST evaluation fails."""


def verify_one_shot_test_guards(
    output_dir: Path | str,
    protocol_path: Path | str,
    expected_protocol_hash: str | None,
    confirm_one_shot_test: bool,
    repo_root: Path | str = DEFAULT_REPO_ROOT,
) -> dict[str, str]:
    """Validate all 5 one-shot TEST guards and return verified provenance hashes."""
    if not confirm_one_shot_test:
        raise OneShotTestGuardError(
            "Refusing TEST run: missing explicit --confirm-one-shot-test flag."
        )

    out_dir = Path(output_dir)
    prior_snapshot = out_dir / "run_snapshot.json"
    if prior_snapshot.exists():
        raise OneShotTestGuardError(
            f"Refusing TEST rerun: {prior_snapshot} already exists. "
            "The held-out test split may only be evaluated ONCE."
        )

    proto = read_protocol_info(protocol_path)
    if not proto["exists"]:
        raise OneShotTestGuardError(f"Refusing TEST run: protocol file missing at {protocol_path}.")
    if not proto["frozen"]:
        raise OneShotTestGuardError(
            "Refusing TEST run: docs/PROTOCOL.md is not frozen (requires 'FROZEN: true')."
        )
    if not expected_protocol_hash or expected_protocol_hash.strip() != proto["sha256"]:
        raise OneShotTestGuardError(
            "Refusing TEST run: expected_protocol_hash does not match SHA-256 of docs/PROTOCOL.md "
            f"(actual={proto['sha256']})."
        )

    try:
        git_hash = get_git_hash(repo_root=repo_root, allow_dirty=False)
    except RuntimeError as exc:
        raise OneShotTestGuardError(f"Refusing TEST run: {exc}") from exc

    return {"git_hash": git_hash, "protocol_hash": str(proto["sha256"])}


def run_test_once(
    config: dict[str, Any],
    output_dir: Path | str,
    protocol_path: Path | str,
    expected_protocol_hash: str,
    confirm_one_shot_test: bool,
    model_ids: list[str],
    seeds: list[int],
    repo_root: Path | str = DEFAULT_REPO_ROOT,
) -> Path:
    """Verify all guards and record the immutable one-shot TEST snapshot."""
    verified = verify_one_shot_test_guards(
        output_dir=output_dir,
        protocol_path=protocol_path,
        expected_protocol_hash=expected_protocol_hash,
        confirm_one_shot_test=confirm_one_shot_test,
        repo_root=repo_root,
    )
    return write_run_snapshot(
        output_dir=output_dir,
        config=config,
        smoke=False,
        git_hash=verified["git_hash"],
        model_ids=model_ids,
        seeds=seeds,
        protocol_path=protocol_path,
        extra={"one_shot_test": True},
    )


def _compute_test_ids_sha256(test_examples: list[Any]) -> str:
    return hashlib.sha256(
        "\n".join(sorted(ex.question_id for ex in test_examples)).encode("utf-8")
    ).hexdigest()


def run_stageB_test_pipeline(
    config_path: Path | str,
    model_key: str,
    frozen_layer_idx: int,
    frozen_feature_mode: str,
    frozen_C: float,
    frozen_primary_threshold: float,
    frozen_leadtime_threshold: float,
    output_dir: Path | str,
    protocol_path: Path | str = DEFAULT_REPO_ROOT / "docs" / "PROTOCOL.md",
    expected_protocol_hash: str = "",
    confirm_one_shot_test: bool = False,
    models_config_path: Path | str = DEFAULT_REPO_ROOT / "config" / "models.yaml",
    stageA_probes_dir: Path | str | None = None,
    stageA_records_jsonl: Path | str | None = None,
    dev_split_manifest_path: Path | str = DEFAULT_REPO_ROOT / "results" / "dev" / "split_manifest.json",
    dev_audit_summary_path: Path | str = DEFAULT_REPO_ROOT / "results" / "dev" / "audit_summary.json",
    local_jsonl_dir: Path | str | None = None,
    allow_download: bool = False,
    repo_root: Path | str = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """Run the ONE-SHOT held-out TEST evaluation using frozen Stage A settings.

    Extracts ONLY the single frozen layer ``[frozen_layer_idx]`` to minimize GPU
    time. Reuses saved Stage A primary probes + Platt calibrator when supplied.
    """
    verified = verify_one_shot_test_guards(
        output_dir=output_dir,
        protocol_path=protocol_path,
        expected_protocol_hash=expected_protocol_hash,
        confirm_one_shot_test=confirm_one_shot_test,
        repo_root=repo_root,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml_config(config_path)
    mcfg = load_yaml_config(models_config_path)["models"][model_key]
    seeds = [int(s) for s in cfg.get("seeds", [42, 43, 44])]
    max_new = int(cfg.get("max_new_tokens", 24))
    use_chat = bool(mcfg.get("use_chat_template", False))

    # 1. Reconstruct exact splits and verify locked test_ids_sha256 matches Stage A!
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
    assert_no_leakage(splits.train, splits.dev, splits.test)
    actual_test_sha = _compute_test_ids_sha256(splits.test)
    split_manifest_p = Path(dev_split_manifest_path)
    if split_manifest_p.exists():
        expected_test_sha = json.loads(split_manifest_p.read_text(encoding="utf-8")).get("test_ids_sha256")
        if expected_test_sha and actual_test_sha != expected_test_sha:
            raise OneShotTestGuardError(
                f"test_ids_sha256 mismatch vs Stage A split_manifest.json: "
                f"expected={expected_test_sha} actual={actual_test_sha}"
            )

    audit_noise_rate: float | None = None
    audit_p = Path(dev_audit_summary_path)
    if audit_p.exists():
        audit_noise_rate = float(json.loads(audit_p.read_text(encoding="utf-8")).get("empirical_label_noise_rate", 0.0))

    # Load optional Stage A train records to avoid re-running greedy decode / SE on train.
    cached_train_recs: dict[str, dict[str, Any]] = {}
    if stageA_records_jsonl and Path(stageA_records_jsonl).exists():
        for line in Path(stageA_records_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached_train_recs[r["question_id"]] = r

    # 2. Load model and extract SINGLE frozen layer on TRAIN (for frozen fits) and TEST (once!)
    model, tokenizer = load_model_and_tokenizer(mcfg, seed=seeds[0])
    layers = [int(frozen_layer_idx)]
    acts: dict[str, dict[str, Any]] = {}
    train_recs: list[dict[str, Any]] = []
    test_recs: list[dict[str, Any]] = []

    se_cfg = cfg.get("semantic_entropy", {})
    se_k = int(se_cfg.get("k_samples", 8))
    se_method = str(se_cfg.get("cluster_method", "nli"))
    se_max_per_ds = int(se_cfg.get("max_subset_per_dataset", 200))
    nli_scorer = DebertaNLIScorer(str(se_cfg.get("nli_model_id", "cross-encoder/nli-deberta-v3-small"))) if se_method == "nli" else None

    for ex in tqdm(splits.train, desc=f"StageB {model_key} train (L{frozen_layer_idx})", unit="ex"):
        prompt = format_qa_prompt(ex.question, tokenizer=tokenizer, use_chat_template=use_chat)
        prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
        cached = cached_train_recs.get(ex.question_id)
        if cached is not None and cached.get("model_answer") is not None:
            ans_text = str(cached["model_answer"])
            ans_ids = list(tokenizer.encode(ans_text, add_special_tokens=False)) or [int(getattr(tokenizer, "eos_token_id", 2) or 2)]
            rec = dict(cached)
        else:
            trace = generate_greedy_with_trace(model, tokenizer, prompt, max_new_tokens=max_new)
            ans_ids = trace.answer_ids or [int(getattr(tokenizer, "eos_token_id", 2) or 2)]
            lbl = label_answer(trace.answer_text, ex.gold_answers, question=ex.question)
            rec = {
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
                "semantic_entropy": None,
            }
        a = extract_activations_for_example(model, ex.question_id, prompt_ids, ans_ids, layers)
        acts[ex.question_id] = {
            "pre_gen": a.pre_gen,
            "streaming": a.streaming,
            "post_hoc_mean": a.post_hoc_mean,
            "last_token": a.last_token,
        }
        train_recs.append(rec)

    se_counts_test: dict[str, int] = {}
    for ex in tqdm(splits.test, desc=f"StageB {model_key} TEST (L{frozen_layer_idx})", unit="ex"):
        prompt = format_qa_prompt(ex.question, tokenizer=tokenizer, use_chat_template=use_chat)
        trace = generate_greedy_with_trace(model, tokenizer, prompt, max_new_tokens=max_new)
        ans_ids = trace.answer_ids or [int(getattr(tokenizer, "eos_token_id", 2) or 2)]
        a = extract_activations_for_example(model, ex.question_id, trace.prompt_ids, ans_ids, layers)
        acts[ex.question_id] = {
            "pre_gen": a.pre_gen,
            "streaming": a.streaming,
            "post_hoc_mean": a.post_hoc_mean,
            "last_token": a.last_token,
        }
        lbl = label_answer(trace.answer_text, ex.gold_answers, question=ex.question)
        p_true = score_p_true(model, tokenizer, ex.question, lbl.extracted_answer)
        verb = score_verbalized_confidence(model, tokenizer, ex.question, lbl.extracted_answer, max_new_tokens=6)

        se_score = None
        if se_counts_test.get(ex.dataset, 0) < se_max_per_ds:
            samples = generate_sampled_answers(
                model, tokenizer, prompt, k=se_k, max_new_tokens=max_new,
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
            se_counts_test[ex.dataset] = se_counts_test.get(ex.dataset, 0) + 1

        test_recs.append({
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
            "p_true_score_wrong": p_true.score_wrong,
            "verbalized_score_wrong": verb.score_wrong,
            "verbalized_parse_failed": verb.parse_failed,
            "semantic_entropy": se_score,
        })

    del model, tokenizer, nli_scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_ids = [r["question_id"] for r in train_recs]
    test_ids = [r["question_id"] for r in test_recs]
    y_train = np.array([int(r["is_wrong"]) for r in train_recs], dtype=int)
    y_test = np.array([int(r["is_wrong"]) for r in test_recs], dtype=int)
    layer_pos = 0  # single extracted frozen layer

    X_tr = build_feature_matrix(acts, train_ids, layer_pos, frozen_feature_mode)
    X_te = build_feature_matrix(acts, test_ids, layer_pos, frozen_feature_mode)
    X_tr_last = build_feature_matrix(acts, train_ids, layer_pos, "post_hoc_last")
    X_te_last = build_feature_matrix(acts, test_ids, layer_pos, "post_hoc_last")

    # 3. Primary probe: load frozen Stage A weights + calibrator when supplied!
    probes_dir = Path(stageA_probes_dir) if stageA_probes_dir else None
    raw_seed_preds: list[np.ndarray] = []
    cal_seed_preds: list[np.ndarray] = []
    loaded_frozen_weights = False
    calibrator = None
    if probes_dir and (probes_dir / "calibrator_platt.json").exists():
        calibrator = PlattCalibrator.load(probes_dir / "calibrator_platt.json")

    for seed in seeds:
        probe_prefix = probes_dir / f"primary_logreg_seed{seed}" if probes_dir else None
        if probe_prefix and probe_prefix.with_suffix(".npz").exists():
            lr = L2LogisticProbe.load(probe_prefix)
            loaded_frozen_weights = True
        else:
            lr = L2LogisticProbe(C=frozen_C, seed=seed).fit(X_tr, y_train)
        p_raw = lr.predict_proba(X_te)
        raw_seed_preds.append(p_raw)
        cal_seed_preds.append(calibrator.transform(p_raw) if calibrator is not None else p_raw)

    raw_primary = np.mean(np.stack(raw_seed_preds, axis=0), axis=0)
    cal_primary = np.mean(np.stack(cal_seed_preds, axis=0), axis=0)

    # Comparison probes trained with frozen hyperparameters on TRAIN only (zero TEST peeking!)
    mm_preds = [MassMeanProbe(seed=s).fit(X_tr, y_train).predict_proba(X_te) for s in seeds]
    p_cfg = cfg.get("probes", {})
    mlp_preds = [
        SmallMLPProbe(
            hidden_dim=int(p_cfg.get("mlp_hidden_dim", 64)),
            max_epochs=int(p_cfg.get("mlp_max_epochs", 50)),
            seed=s,
        ).fit(X_tr, y_train, groups=[r["subject_entity"] for r in train_recs]).predict_proba(X_te)
        for s in seeds
    ]
    sap_preds = [SAPLMAProbe(C=frozen_C, seed=s).fit(X_tr_last, y_train).predict_proba(X_te_last) for s in seeds]

    scores_by_method: dict[str, np.ndarray] = {
        "logreg_primary_raw": raw_primary,
        "logreg_primary_cal": cal_primary,
        "massmean": np.mean(np.stack(mm_preds, axis=0), axis=0),
        "small_mlp": np.mean(np.stack(mlp_preds, axis=0), axis=0),
        "saplma_last_token": np.mean(np.stack(sap_preds, axis=0), axis=0),
        "baseline_mean_logprob": np.array([r["mean_logprob_score"] for r in test_recs], dtype=np.float64),
        "baseline_min_logprob": np.array([r["min_logprob_score"] for r in test_recs], dtype=np.float64),
        "baseline_perplexity": np.array([r["perplexity"] for r in test_recs], dtype=np.float64),
        "baseline_mean_entropy": np.array([r["mean_entropy"] for r in test_recs], dtype=np.float64),
        "baseline_max_entropy": np.array([r["max_entropy"] for r in test_recs], dtype=np.float64),
        "baseline_p_true": np.array([r["p_true_score_wrong"] for r in test_recs], dtype=np.float64),
        "baseline_verbalized": np.array([r["verbalized_score_wrong"] for r in test_recs], dtype=np.float64),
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

    se_train_idx = [i for i, r in enumerate(train_recs) if r.get("semantic_entropy") is not None]
    se_train_arr = (
        np.array([float(train_recs[i]["semantic_entropy"]) for i in se_train_idx], dtype=np.float64)
        if len(se_train_idx) >= 2
        else None
    )
    if se_train_arr is not None:
        X_tr_se = X_tr[np.asarray(se_train_idx, dtype=int)]
        se_reg_p = SELinearProbe(alpha=10.0).fit(X_tr_se, se_train_arr).predict_proba(X_te)
        se_weak_p = np.mean(
            np.stack([SEWeakLogisticProbe(C=frozen_C, seed=s).fit_from_se(X_tr_se, se_train_arr).predict_proba(X_te) for s in seeds], axis=0),
            axis=0,
        )
        scores_by_method["se_ridge_probe"] = se_reg_p
        probs_by_method["se_ridge_probe"] = se_reg_p
        scores_by_method["se_weak_logreg"] = se_weak_p
        probs_by_method["se_weak_logreg"] = se_weak_p

    e_cfg = cfg.get("eval", {})
    n_boot = int(e_cfg.get("bootstrap_resamples", 1000))
    target_fpr = float(e_cfg.get("target_fpr", 0.05))
    h5_limit = float(e_cfg.get("h5_shuffled_auroc_limit", 0.60))

    controls = run_controls(
        X_train=X_tr,
        y_train=y_train,
        X_dev=X_te,
        y_dev=y_test,
        questions_train=[r["question"] for r in train_recs],
        questions_dev=[r["question"] for r in test_recs],
        seeds=seeds,
        is_smoke=False,
        h5_limit=h5_limit,
    )

    main_rows = evaluate_detector_suite(test_ids, y_test, scores_by_method, probs_by_method, target_fpr, n_boot, seeds[0])
    # Also record frozen-threshold TPR / achieved FPR on TEST explicitly for primary calibrated probe!
    frozen_tpr = float(np.mean(cal_primary[y_test == 1] >= frozen_primary_threshold)) if np.any(y_test == 1) else float("nan")
    frozen_fpr = float(np.mean(cal_primary[y_test == 0] >= frozen_primary_threshold)) if np.any(y_test == 0) else float("nan")

    se_test_idx = [i for i, r in enumerate(test_recs) if r["semantic_entropy"] is not None]
    if se_test_idx:
        se_qids = [test_recs[i]["question_id"] for i in se_test_idx]
        se_y = np.array([int(test_recs[i]["is_wrong"]) for i in se_test_idx], dtype=int)
        se_s = np.array([float(test_recs[i]["semantic_entropy"]) for i in se_test_idx], dtype=np.float64)
        main_rows.extend(evaluate_detector_suite(se_qids, se_y, {"baseline_semantic_entropy_subset": se_s}, None, target_fpr, n_boot, seeds[0]))

    is_corr_test = 1 - y_test
    selective_curves: dict[str, dict[str, list[float]]] = {}
    for row in main_rows:
        m = row["method"]
        if m in scores_by_method:
            sc = scores_by_method[m]
            row["aurc"] = round(compute_aurc(is_corr_test, sc), 4)
            row["eaurc"] = round(compute_eaurc(is_corr_test, sc), 4)
            if m in ("logreg_primary_cal", "baseline_mean_logprob", "baseline_mean_entropy", "baseline_p_true"):
                selective_curves[m] = accuracy_coverage_curve(is_corr_test, sc, np.linspace(0.2, 1.0, 9))

    # 4. D1 Lead time evaluated strictly with FROZEN DEV trajectory threshold tau!
    tok_probe = fit_streaming_token_probe(acts, train_ids, y_train, layer_pos, frozen_feature_mode, frozen_C, seeds[0])
    pre_probe = fit_streaming_token_probe(acts, train_ids, y_train, layer_pos, "pre_gen", frozen_C, seeds[0])
    lt_stream_recs = [
        {"is_wrong": r["is_wrong"], "n_answer_tokens": r["n_answer_tokens"], "token_strings": r["token_strings"],
         "scores": score_streaming_trajectory(tok_probe, acts[r["question_id"]], layer_pos, frozen_feature_mode)}
        for r in test_recs
    ]
    lt_pre_recs = [
        {"is_wrong": r["is_wrong"], "n_answer_tokens": r["n_answer_tokens"], "token_strings": r["token_strings"],
         "scores": score_streaming_trajectory(pre_probe, acts[r["question_id"]], layer_pos, "pre_gen")}
        for r in test_recs
    ]
    lt_lp_recs = [{"is_wrong": r["is_wrong"], "n_answer_tokens": r["n_answer_tokens"], "token_strings": r["token_strings"], "scores": r["streaming_min_logprob"]} for r in test_recs]
    lt_ent_recs = [{"is_wrong": r["is_wrong"], "n_answer_tokens": r["n_answer_tokens"], "token_strings": r["token_strings"], "scores": r["streaming_max_entropy"]} for r in test_recs]
    leadtime_results = [
        evaluate_streaming_leadtime(lt_stream_recs, frozen_feature_mode, tau=frozen_leadtime_threshold, target_fpr=target_fpr, method_name=f"probe_{frozen_feature_mode}_frozen_tau"),
        evaluate_streaming_leadtime(lt_pre_recs, "pre_gen", target_fpr=target_fpr, method_name="probe_pre_gen"),
        evaluate_streaming_leadtime(lt_lp_recs, "token_raw", target_fpr=target_fpr, method_name="stream_min_logprob"),
        evaluate_streaming_leadtime(lt_ent_recs, "token_raw", target_fpr=target_fpr, method_name="stream_max_entropy"),
    ]
    leadtime_table = [{k: v for k, v in res.items() if k not in ("first_fire_fractions", "tokens_before_end_list", "first_fire_positions")} for res in leadtime_results]

    # 5. D2 transfer + PopQA popularity on TEST
    transfer_res = evaluate_domain_transfer(
        acts, train_recs, test_recs, layer_pos, frozen_feature_mode, frozen_C, seeds, "platt", n_boot=min(n_boot, 300),
    )
    transfer_table = transfer_res["pairwise"] + transfer_res["lodo"]
    pop_idx = [i for i, r in enumerate(test_recs) if r["dataset"] == "popqa" and r["popularity"] is not None]
    pop_rows = evaluate_by_popularity_buckets(
        [test_recs[i] for i in pop_idx],
        cal_primary[pop_idx] if pop_idx else np.array([]),
        n_buckets=3, n_boot=min(n_boot, 300), seed=seeds[0],
    )

    # 6. D3 noise robustness evaluated on clean TEST
    noise_res = run_noise_robustness_experiment(
        X_train=X_tr, y_train_clean=y_train, X_dev=X_te, y_dev_clean=y_test,
        noise_rates=[float(x) for x in e_cfg.get("noise_rates", [0.0, 0.1, 0.2, 0.3])],
        seeds=seeds, C=frozen_C, se_train=se_train_arr,
        se_train_indices=se_train_idx if se_train_arr is not None else None,
        audit_noise_rate=audit_noise_rate,
    )

    params_b = 0.001 if mcfg["model_id"] == "tiny_random" else (7.0 if "7b" in model_key.lower() else 3.0)
    cost_info = compute_cost_comparison(
        hidden_size=int(mcfg["hidden_size"]),
        avg_tokens=float(np.mean([r["n_answer_tokens"] for r in test_recs])) if test_recs else 16.0,
        model_params_b=params_b, se_k=se_k, use_nli=(se_method == "nli"),
    )

    failure_rows = []
    for r, prob in zip(test_recs, cal_primary):
        if int(r["is_wrong"]) == 1 and float(prob) < 0.35:
            cat = "missed_wrong"
        elif int(r["is_wrong"]) == 0 and float(prob) > 0.65:
            cat = "false_alarm"
        else:
            continue
        failure_rows.append({
            "category": cat, "question_id": r["question_id"], "dataset": r["dataset"],
            "question": r["question"][:80], "model_answer": r["model_answer"][:40], "probe_prob_wrong": round(float(prob), 4),
        })
    failure_rows = failure_rows[:25]

    _write_table(main_rows, out_dir, "table_main_detection", False)
    _write_table(leadtime_table, out_dir, "table_leadtime", False)
    _write_table(transfer_table, out_dir, "table_transfer", False)
    _write_table(noise_res["rows"], out_dir, "table_noise_d3", False)
    _write_table(pop_rows, out_dir, "table_popularity", False)
    _write_table([cost_info], out_dir, "table_cost", False)
    _write_table(failure_rows, out_dir, "table_failure_cases", False)

    primary_auc = main_rows[0]["auroc"] if main_rows else 0.5
    fake_sweep = [SweepEntry(frozen_layer_idx, 0, frozen_feature_mode, True, frozen_C, float(primary_auc), 0.0, 0.0)]
    _save_all_figures(
        out_dir, False, fake_sweep, y_test, raw_primary, cal_primary,
        selective_curves, leadtime_results, transfer_res, noise_res, pop_rows, cost_info,
    )

    preds_payload = [
        {"question_id": r["question_id"], "dataset": r["dataset"], "is_wrong": int(r["is_wrong"]),
         "logreg_raw": float(raw_primary[i]), "logreg_cal": float(cal_primary[i]), "popularity": r["popularity"]}
        for i, r in enumerate(test_recs)
    ]
    (out_dir / f"test_predictions_{model_key}.json").write_text(json.dumps(preds_payload, indent=2), encoding="utf-8")

    difficulty = check_dataset_difficulty(test_recs)
    summary = {
        "banner": "ONE-SHOT TEST RUN",
        "split": "test",
        "model_key": model_key,
        "model_id": str(mcfg["model_id"]),
        "git_hash": verified["git_hash"],
        "protocol_hash": verified["protocol_hash"],
        "test_ids_sha256": actual_test_sha,
        "loaded_frozen_stageA_probes": loaded_frozen_weights,
        "frozen_layer_idx": frozen_layer_idx,
        "frozen_feature_mode": frozen_feature_mode,
        "frozen_C": frozen_C,
        "frozen_primary_threshold": frozen_primary_threshold,
        "frozen_leadtime_threshold": frozen_leadtime_threshold,
        "test_tpr_at_frozen_dev_threshold": round(frozen_tpr, 4),
        "test_fpr_at_frozen_dev_threshold": round(frozen_fpr, 4),
        "audit_noise_rate_from_stageA": audit_noise_rate,
        "controls": controls,
        "difficulty": difficulty,
        "cost": cost_info,
        "verbalized_parse_failure_rate": round(float(np.mean([r["verbalized_parse_failed"] for r in test_recs])) if test_recs else 0.0, 4),
    }
    (out_dir / "stageB_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_run_snapshot(
        output_dir=out_dir,
        config=cfg,
        smoke=False,
        git_hash=verified["git_hash"],
        model_ids=[str(mcfg["model_id"])],
        seeds=seeds,
        protocol_path=protocol_path,
        extra={"one_shot_test": True, "test_ids_sha256": actual_test_sha, "protocol_hash": verified["protocol_hash"]},
    )
    del acts
    gc.collect()
    return summary


def package_stageB_bundle(
    stageB_dir: Path | str,
    bundle_tar_path: Path | str,
    git_hash: str,
    protocol_hash: str,
    max_bundle_mb: float = 25.0,
) -> tuple[Path, dict[str, Any]]:
    """Package compact Stage B one-shot TEST artifacts with git_hash + protocol_hash + SHA-256."""
    if not git_hash or git_hash == "uncommitted":
        raise OneShotTestGuardError("Refusing to package Stage B bundle with git_hash='uncommitted'.")
    if not protocol_hash:
        raise OneShotTestGuardError("Refusing to package Stage B bundle without protocol_hash.")

    src = Path(stageB_dir)
    if not src.exists():
        raise OneShotTestGuardError(f"Stage B directory not found: {src}")

    files_sha: dict[str, str] = {}
    included: list[Path] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if any(part in EXCLUDED_DIR_NAMES for part in rel.parts) or p.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        if p.name == "stageB_manifest.json":
            continue
        files_sha[rel.as_posix()] = compute_file_sha256(p)
        included.append(p)

    manifest = {
        "schema_version": "stageB-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "protocol_hash": protocol_hash,
        "n_files": len(files_sha),
        "files_sha256": files_sha,
    }
    manifest_p = src / "stageB_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    out_tar = Path(bundle_tar_path)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(manifest_p, arcname="stageB_manifest.json")
        for p in included:
            tf.add(p, arcname=p.relative_to(src).as_posix())

    size_mb = out_tar.stat().st_size / (1024 * 1024)
    if size_mb > max_bundle_mb:
        raise OneShotTestGuardError(f"Stage B bundle exceeds {max_bundle_mb:.1f} MB ({size_mb:.2f} MB).")
    return out_tar, manifest


def ingest_stageB_bundle(
    bundle_or_dir: Path | str,
    expected_protocol_hash: str,
    dest_dir: Path | str = "results/test",
    h5_limit: float = 0.60,
    split_manifest_path: Path | str | None = "results/dev/split_manifest.json",
) -> dict[str, Any]:
    """Verify and ingest a one-shot Stage B TEST bundle (refuses overwrite / hash mismatch)."""
    out = Path(dest_dir)
    if (out / "ingest_verification.json").exists():
        raise OneShotTestGuardError(
            f"Refusing Stage B re-ingest: {out / 'ingest_verification.json'} already exists "
            "(one-shot TEST rule)."
        )

    source = Path(bundle_or_dir)
    if not source.exists():
        raise OneShotTestGuardError(f"Stage B source not found: {source}")

    tmp_ctx = tempfile.TemporaryDirectory() if source.is_file() else None
    try:
        if tmp_ctx is not None:
            work_dir = Path(tmp_ctx.name)
            dest_resolved = work_dir.resolve()
            with tarfile.open(source, "r:gz") as tf:
                for member in tf.getmembers():
                    if not str((work_dir / member.name).resolve()).startswith(str(dest_resolved)):
                        raise OneShotTestGuardError(f"Unsafe archive member: {member.name}")
                tf.extractall(work_dir)
        else:
            work_dir = source

        manifest_p = work_dir / "stageB_manifest.json"
        if not manifest_p.exists():
            raise OneShotTestGuardError(f"Missing stageB_manifest.json in {source}")
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

        git_hash = str(manifest.get("git_hash", ""))
        if not git_hash or git_hash == "uncommitted":
            raise OneShotTestGuardError(f"Refusing Stage B ingest: invalid git_hash={git_hash!r}.")
        proto_hash = str(manifest.get("protocol_hash", ""))
        if proto_hash != expected_protocol_hash.strip():
            raise OneShotTestGuardError(
                f"Stage B protocol_hash mismatch: expected={expected_protocol_hash} actual={proto_hash}"
            )

        files_sha = manifest.get("files_sha256", {})
        if not files_sha:
            raise OneShotTestGuardError("stageB_manifest.json has no files_sha256 entries.")
        for rel, exp in files_sha.items():
            fp = work_dir / rel
            if not fp.exists():
                raise OneShotTestGuardError(f"Missing file declared in manifest: {rel}")
            act = compute_file_sha256(fp)
            if act != exp:
                raise OneShotTestGuardError(f"SHA-256 mismatch for {rel}: expected={exp} actual={act}")

        # Verify prediction IDs contain zero train/dev leakage
        n_test_preds = 0
        if split_manifest_path and Path(split_manifest_path).exists():
            sp = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
            non_test = set(sp.get("train_ids", [])) | set(sp.get("dev_ids", []))
            for pf in sorted(work_dir.glob("test_predictions_*.json")):
                for r in json.loads(pf.read_text(encoding="utf-8")):
                    n_test_preds += 1
                    qid = str(r.get("question_id", ""))
                    if qid in non_test:
                        raise OneShotTestGuardError(f"Non-test question_id '{qid}' found in {pf.name}!")

        # H5 shuffled-label control verification
        h5_checked: dict[str, float] = {}
        for sf in sorted(work_dir.glob("stageB_summary*.json")):
            data = json.loads(sf.read_text(encoding="utf-8"))
            shuf = data.get("controls", {}).get("shuffled_label", {})
            if "mean_auroc" in shuf:
                auc = float(shuf["mean_auroc"])
                h5_checked[sf.name] = auc
                if auc > h5_limit:
                    raise ProtocolViolationH5Error(
                        f"[H5] Stage B {sf.name} shuffled-label AUROC={auc:.4f} > {h5_limit:.2f}."
                    )

        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_p, out / "stageB_manifest.json")
        for rel in files_sha.keys():
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work_dir / rel, dst)

        report = {
            "status": "VERIFIED",
            "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_hash": git_hash,
            "protocol_hash": proto_hash,
            "n_files_verified": len(files_sha),
            "n_test_predictions_checked": n_test_preds,
            "h5_shuffled_controls_checked": h5_checked,
        }
        (out / "ingest_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot held-out TEST evaluator / ingestor (guarded).")
    parser.add_argument("--config", default=None, help="YAML run config.")
    parser.add_argument("--protocol", default="docs/PROTOCOL.md", help="Frozen PROTOCOL.md path.")
    parser.add_argument("--expected-protocol-hash", required=True, help="Expected SHA-256 of PROTOCOL.md.")
    parser.add_argument("--output-dir", default="results/test", help="TEST output directory.")
    parser.add_argument("--confirm-one-shot-test", action="store_true", help="Confirm single test evaluation.")
    parser.add_argument("--ingest-stageB", default=None, help="Ingest Stage B bundle tar.gz or dir.")
    args = parser.parse_args(argv)

    if args.ingest_stageB:
        report = ingest_stageB_bundle(
            bundle_or_dir=args.ingest_stageB,
            expected_protocol_hash=args.expected_protocol_hash,
            dest_dir=args.output_dir,
        )
        print(json.dumps(report, indent=2))
        return 0

    verified = verify_one_shot_test_guards(
        output_dir=args.output_dir,
        protocol_path=args.protocol,
        expected_protocol_hash=args.expected_protocol_hash,
        confirm_one_shot_test=args.confirm_one_shot_test,
    )
    print(f"All 5 one-shot TEST guards verified: {verified}")
    print("Actual GPU Stage B test inference runs via notebooks/stageB_colab.ipynb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
