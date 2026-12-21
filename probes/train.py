"""Training orchestration for probes and mandatory leakage/sanity controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from probes.calibrate import IsotonicCalibrator, PlattCalibrator, oof_calibrate_predictions
from probes.features import build_feature_matrix, build_question_length_features
from probes.logreg import L2LogisticProbe, SAPLMAProbe, SELinearProbe, SEWeakLogisticProbe
from probes.massmean import MassMeanProbe
from probes.mlp import SmallMLPProbe


class ProtocolViolationH5Error(RuntimeError):
    """Raised under trigger H5 when a shuffled-label control exceeds 0.60 AUROC."""


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def run_controls(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    questions_train: list[str],
    questions_dev: list[str],
    seeds: list[int],
    is_smoke: bool = False,
    h5_limit: float = 0.60,
) -> dict[str, Any]:
    """Run all three mandatory scientific controls on every training run.

    1. **Shuffled-label control**: permutes ``y_train`` per seed and fits LogReg.
       Must stay near 0.50 AUROC. On real runs (``is_smoke=False``), mean AUROC
       exceeding ``h5_limit`` (default 0.60) raises ``ProtocolViolationH5Error``.
    2. **Random-direction control**: projects standardized features onto a random
       unit direction and fits a 1D logistic probe.
    3. **Question-length-only control**: logistic probe on ``[char_len, word_len]``.
    """
    shuffled_aurocs: list[float] = []
    rand_dir_aurocs: list[float] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(y_train)
        shuf_probe = L2LogisticProbe(C=1.0, seed=seed).fit(X_train, y_shuf)
        shuffled_aurocs.append(_safe_auroc(y_dev, shuf_probe.predict_proba(X_dev)))

        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_train)
        Xs_dv = scaler.transform(X_dev)
        vec = rng.standard_normal(Xs_tr.shape[1])
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        p_tr = (Xs_tr @ vec).reshape(-1, 1)
        p_dv = (Xs_dv @ vec).reshape(-1, 1)
        if len(np.unique(y_train)) >= 2:
            lr = LogisticRegression(class_weight="balanced", random_state=seed).fit(p_tr, y_train)
            rand_probs = lr.predict_proba(p_dv)[:, 1]
        else:
            rand_probs = np.full(len(y_dev), 0.5)
        rand_dir_aurocs.append(_safe_auroc(y_dev, rand_probs))

    ql_tr = build_question_length_features(questions_train)
    ql_dv = build_question_length_features(questions_dev)
    ql_probe = L2LogisticProbe(C=1.0, seed=seeds[0]).fit(ql_tr, y_train)
    ql_auroc = _safe_auroc(y_dev, ql_probe.predict_proba(ql_dv))

    shuf_mean = float(np.mean(shuffled_aurocs))
    flagged_h5 = shuf_mean > h5_limit
    if flagged_h5 and not is_smoke:
        raise ProtocolViolationH5Error(
            f"[H5] Shuffled-label control mean AUROC={shuf_mean:.4f} > {h5_limit:.2f} "
            "(probable data leakage or severe instability). Stop and investigate."
        )

    return {
        "shuffled_label": {
            "seed_aurocs": shuffled_aurocs,
            "mean_auroc": round(shuf_mean, 4),
            "std_auroc": round(float(np.std(shuffled_aurocs)), 4),
            "h5_limit": h5_limit,
            "flagged_h5": flagged_h5,
        },
        "random_direction": {
            "seed_aurocs": rand_dir_aurocs,
            "mean_auroc": round(float(np.mean(rand_dir_aurocs)), 4),
            "std_auroc": round(float(np.std(rand_dir_aurocs)), 4),
        },
        "question_length_only": {
            "auroc": round(ql_auroc, 4),
        },
    }


@dataclass
class TrainedProbeBundle:
    """Predictions and artifacts from training all probes + controls across 3 seeds."""

    primary_probes: list[L2LogisticProbe]
    dev_preds_by_model: dict[str, list[np.ndarray]]  # model_name -> list[probs] over seeds
    calibrated_primary_preds: list[np.ndarray]
    calibrators: list[PlattCalibrator | IsotonicCalibrator]
    controls: dict[str, Any]
    selected_layer_pos: int
    selected_mode: str
    selected_C: float


def train_all_probes(
    activations: dict[str, dict[str, Any]],
    train_ids: list[str],
    y_train: np.ndarray,
    train_questions: list[str],
    train_groups: list[str],
    dev_ids: list[str],
    y_dev: np.ndarray,
    dev_questions: list[str],
    layer_pos: int,
    feature_mode: str,
    C: float,
    seeds: list[int],
    calibration_method: str = "platt",
    mlp_hidden_dim: int = 64,
    mlp_max_epochs: int = 50,
    se_train: np.ndarray | None = None,
    se_train_indices: list[int] | None = None,
    is_smoke: bool = False,
    h5_limit: float = 0.60,
) -> TrainedProbeBundle:
    """Train LogReg, MassMean, SmallMLP, SAPLMA (last-token), SE probes, and controls."""
    X_tr = build_feature_matrix(activations, train_ids, layer_pos, feature_mode)
    X_dv = build_feature_matrix(activations, dev_ids, layer_pos, feature_mode)
    X_tr_last = build_feature_matrix(activations, train_ids, layer_pos, "post_hoc_last")
    X_dv_last = build_feature_matrix(activations, dev_ids, layer_pos, "post_hoc_last")

    has_se = False
    X_tr_se: np.ndarray | None = None
    se_arr: np.ndarray | None = None
    if se_train is not None and len(se_train) > 0:
        if se_train_indices is not None and len(se_train_indices) == len(se_train):
            X_tr_se = X_tr[np.asarray(se_train_indices, dtype=int)]
            se_arr = np.asarray(se_train, dtype=np.float64)
            has_se = len(se_arr) >= 2
        elif len(se_train) == len(train_ids):
            X_tr_se = X_tr
            se_arr = np.asarray(se_train, dtype=np.float64)
            has_se = len(se_arr) >= 2

    primary_probes: list[L2LogisticProbe] = []
    dev_preds: dict[str, list[np.ndarray]] = {
        "logreg_primary": [],
        "massmean": [],
        "small_mlp": [],
        "saplma_last_token": [],
    }
    cal_preds: list[np.ndarray] = []
    calibrators: list[PlattCalibrator | IsotonicCalibrator] = []

    if has_se:
        dev_preds["se_ridge_probe"] = []
        dev_preds["se_weak_logreg"] = []

    for seed in seeds:
        lr = L2LogisticProbe(C=C, seed=seed).fit(X_tr, y_train)
        p_lr = lr.predict_proba(X_dv)
        primary_probes.append(lr)
        dev_preds["logreg_primary"].append(p_lr)

        p_cal_oof, full_cal = oof_calibrate_predictions(
            calibration_method, p_lr, y_dev, groups=dev_ids, seed=seed
        )
        cal_preds.append(p_cal_oof)
        calibrators.append(full_cal)

        mm = MassMeanProbe(seed=seed).fit(X_tr, y_train)
        dev_preds["massmean"].append(mm.predict_proba(X_dv))

        mlp = SmallMLPProbe(
            hidden_dim=mlp_hidden_dim,
            max_epochs=mlp_max_epochs,
            seed=seed,
        ).fit(X_tr, y_train, groups=train_groups)
        dev_preds["small_mlp"].append(mlp.predict_proba(X_dv))

        sap = SAPLMAProbe(C=C, seed=seed).fit(X_tr_last, y_train)
        dev_preds["saplma_last_token"].append(sap.predict_proba(X_dv_last))

        if has_se and X_tr_se is not None and se_arr is not None:
            se_reg = SELinearProbe(alpha=10.0).fit(X_tr_se, se_arr)
            dev_preds["se_ridge_probe"].append(se_reg.predict_proba(X_dv))
            se_weak = SEWeakLogisticProbe(C=C, seed=seed).fit_from_se(X_tr_se, se_arr)
            dev_preds["se_weak_logreg"].append(se_weak.predict_proba(X_dv))

    controls = run_controls(
        X_train=X_tr,
        y_train=y_train,
        X_dev=X_dv,
        y_dev=y_dev,
        questions_train=train_questions,
        questions_dev=dev_questions,
        seeds=seeds,
        is_smoke=is_smoke,
        h5_limit=h5_limit,
    )

    return TrainedProbeBundle(
        primary_probes=primary_probes,
        dev_preds_by_model=dev_preds,
        calibrated_primary_preds=cal_preds,
        calibrators=calibrators,
        controls=controls,
        selected_layer_pos=layer_pos,
        selected_mode=feature_mode,
        selected_C=C,
    )
