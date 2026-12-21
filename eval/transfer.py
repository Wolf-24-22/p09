"""D2: Cross-domain transfer (pairwise + LODO, raw vs recalibrated), cross-model depth alignment, & PopQA popularity."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from eval.metrics import compute_auroc, compute_brier, compute_ece
from eval.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from probes.calibrate import oof_calibrate_predictions
from probes.features import build_feature_matrix
from probes.logreg import L2LogisticProbe


def evaluate_domain_transfer(
    activations: dict[str, dict[str, Any]],
    records_train: Sequence[dict[str, Any]],
    records_dev: Sequence[dict[str, Any]],
    layer_pos: int,
    feature_mode: str,
    C: float = 1.0,
    seeds: Sequence[int] = (42, 43, 44),
    calibration_method: str = "platt",
    n_boot: int = 300,
) -> dict[str, Any]:
    """Compute pairwise Train(A)->Eval(B) matrix and LODO transfer with recalibration."""
    datasets = sorted(
        {str(r["dataset"]) for r in records_train} | {str(r["dataset"]) for r in records_dev}
    )
    pairwise_rows: list[dict[str, Any]] = []
    lodo_rows: list[dict[str, Any]] = []

    def _eval_split(
        tr_recs: list[dict[str, Any]],
        ev_recs: list[dict[str, Any]],
        train_label: str,
        eval_label: str,
        in_domain_auroc: float | None = None,
    ) -> dict[str, Any]:
        tr_ids = [r["question_id"] for r in tr_recs]
        y_tr = np.array([int(r["is_wrong"]) for r in tr_recs], dtype=int)
        ev_ids = [r["question_id"] for r in ev_recs]
        y_ev = np.array([int(r["is_wrong"]) for r in ev_recs], dtype=int)
        X_tr = build_feature_matrix(activations, tr_ids, layer_pos, feature_mode)
        X_ev = build_feature_matrix(activations, ev_ids, layer_pos, feature_mode)

        seed_probs = [L2LogisticProbe(C=C, seed=int(s)).fit(X_tr, y_tr).predict_proba(X_ev) for s in seeds]
        raw_mean = np.mean(np.stack(seed_probs, axis=0), axis=0)
        recal_oof, _ = oof_calibrate_predictions(
            calibration_method, raw_mean, y_ev, groups=ev_ids, seed=int(seeds[0])
        )

        auroc_ci = cluster_bootstrap_ci(ev_ids, y_ev, raw_mean, compute_auroc, n_boot=n_boot, seed=int(seeds[0]))
        raw_ece = compute_ece(y_ev, raw_mean)
        raw_brier = compute_brier(y_ev, raw_mean)
        cal_ece = compute_ece(y_ev, recal_oof)
        cal_brier = compute_brier(y_ev, recal_oof)

        gap = (in_domain_auroc - auroc_ci["point"]) if (in_domain_auroc is not None and np.isfinite(auroc_ci["point"])) else 0.0
        return {
            "train_domain": train_label,
            "eval_domain": eval_label,
            "n_train": len(tr_recs),
            "n_eval": len(ev_recs),
            "auroc": round(auroc_ci["point"], 4),
            "auroc_ci_low": round(auroc_ci["ci_low"], 4),
            "auroc_ci_high": round(auroc_ci["ci_high"], 4),
            "raw_ece": round(raw_ece, 4),
            "recal_ece": round(cal_ece, 4),
            "raw_brier": round(raw_brier, 4),
            "recal_brier": round(cal_brier, 4),
            "generalization_gap": round(float(gap), 4),
            "_raw_probs": raw_mean,
            "_ev_ids": ev_ids,
            "_y_ev": y_ev,
        }

    in_domain_map: dict[str, dict[str, Any]] = {}
    for ds_a in datasets:
        tr_a = [r for r in records_train if str(r["dataset"]) == ds_a]
        ev_a = [r for r in records_dev if str(r["dataset"]) == ds_a]
        if not tr_a or not ev_a:
            continue
        diag = _eval_split(tr_a, ev_a, ds_a, ds_a, in_domain_auroc=None)
        in_domain_map[ds_a] = diag

    for ds_a in datasets:
        tr_a = [r for r in records_train if str(r["dataset"]) == ds_a]
        if not tr_a:
            continue
        for ds_b in datasets:
            ev_b = [r for r in records_dev if str(r["dataset"]) == ds_b]
            if not ev_b:
                continue
            in_auc = in_domain_map[ds_b]["auroc"] if ds_b in in_domain_map else None
            row = _eval_split(tr_a, ev_b, ds_a, ds_b, in_domain_auroc=in_auc)
            row.pop("_raw_probs", None)
            row.pop("_ev_ids", None)
            row.pop("_y_ev", None)
            pairwise_rows.append(row)

    # Leave-One-Dataset-Out (LODO)
    for held_out in datasets:
        tr_lodo = [r for r in records_train if str(r["dataset"]) != held_out]
        ev_target = [r for r in records_dev if str(r["dataset"]) == held_out]
        if not tr_lodo or not ev_target:
            continue
        in_info = in_domain_map.get(held_out)
        in_auc = in_info["auroc"] if in_info else None
        row = _eval_split(tr_lodo, ev_target, f"LODO(not {held_out})", held_out, in_domain_auroc=in_auc)
        if in_info is not None:
            diff = paired_cluster_bootstrap_diff(
                row["_ev_ids"], row["_y_ev"], in_info["_raw_probs"], row["_raw_probs"],
                compute_auroc, n_boot=n_boot, seed=int(seeds[0]),
            )
            row["gap_ci_low"] = round(diff["ci_low"], 4)
            row["gap_ci_high"] = round(diff["ci_high"], 4)
            row["gap_p_value"] = round(diff["p_value"], 4)
        row.pop("_raw_probs", None)
        row.pop("_ev_ids", None)
        row.pop("_y_ev", None)
        lodo_rows.append(row)

    return {"datasets": datasets, "pairwise": pairwise_rows, "lodo": lodo_rows}


def compare_models_by_normalized_depth(
    model_sweeps: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align layer-wise performance across model families using ``layer / (num_layers - 1)``.

    Because different model families have incompatible hidden dimensions, direct
    probe weight transfer is impossible; comparing normalized-depth curves shows
    whether hallucination signal peaks at comparable relative depths.
    """
    rows: list[dict[str, Any]] = []
    for model_name, info in model_sweeps.items():
        num_layers = max(2, int(info["num_layers"]))
        for entry in info["entries"]:
            layer_idx = int(entry["layer_idx"])
            rows.append(
                {
                    "model": model_name,
                    "layer_idx": layer_idx,
                    "normalized_depth": round(layer_idx / (num_layers - 1), 4),
                    "feature_mode": entry["feature_mode"],
                    "auroc": round(float(entry["mean_auroc"]), 4),
                    "brier": round(float(entry["mean_brier"]), 4),
                }
            )
    return rows


def evaluate_by_popularity_buckets(
    popqa_records: Sequence[dict[str, Any]],
    scores: np.ndarray,
    n_buckets: int = 3,
    n_boot: int = 300,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stratify PopQA detection AUROC and greedy accuracy by entity popularity ``s_pop``."""
    valid_idx = [i for i, r in enumerate(popqa_records) if r.get("popularity") is not None]
    if not valid_idx:
        return []
    pops = np.array([float(popqa_records[i]["popularity"]) for i in valid_idx], dtype=np.float64)
    y_wrong = np.array([int(popqa_records[i]["is_wrong"]) for i in valid_idx], dtype=int)
    s_arr = np.asarray([float(scores[i]) for i in valid_idx], dtype=np.float64)
    qids = [str(popqa_records[i]["question_id"]) for i in valid_idx]

    quantiles = np.linspace(0.0, 1.0, n_buckets + 1)
    edges = np.quantile(pops, quantiles)
    labels = ["Low", "Medium", "High"] if n_buckets == 3 else [f"Q{k+1}" for k in range(n_buckets)]

    rows: list[dict[str, Any]] = []
    for k in range(n_buckets):
        lo, hi = edges[k], edges[k + 1]
        if k == n_buckets - 1:
            mask = (pops >= lo) & (pops <= hi)
        else:
            mask = (pops >= lo) & (pops < hi)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        sub_qids = [qids[j] for j in idx]
        sub_y = y_wrong[idx]
        sub_s = s_arr[idx]
        ci = cluster_bootstrap_ci(sub_qids, sub_y, sub_s, compute_auroc, n_boot=n_boot, seed=seed + k)
        rows.append(
            {
                "bucket": labels[k],
                "pop_min": round(float(lo), 1),
                "pop_max": round(float(hi), 1),
                "n": int(len(idx)),
                "greedy_accuracy": round(float(np.mean(sub_y == 0)), 4),
                "auroc": round(ci["point"], 4),
                "auroc_ci_low": round(ci["ci_low"], 4),
                "auroc_ci_high": round(ci["ci_high"], 4),
            }
        )
    return rows
