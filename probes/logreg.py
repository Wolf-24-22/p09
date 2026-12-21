"""Primary L2-regularized logistic regression probe, SAPLMA wrapper, and SE-supervised probes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class L2LogisticProbe:
    """Primary probe: StandardScaler (fit on train ONLY) + L2 logistic regression.

    Uses safe ``.npz`` + ``.json`` serialization (never pickle) so artifacts
    returned from Colab/Kaggle T4 can be loaded safely on local Windows.
    """

    def __init__(self, C: float = 1.0, seed: int = 42, max_iter: int = 1000) -> None:
        self.C = float(C)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self._constant_prob: float | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "L2LogisticProbe":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_arr)
        self.mean_ = scaler.mean_.astype(np.float64)
        self.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)

        classes = np.unique(y_arr)
        if len(classes) < 2:
            self._constant_prob = float(classes[0]) if len(classes) == 1 else 0.5
            self.coef_ = np.zeros(X_arr.shape[1], dtype=np.float64)
            self.intercept_ = 0.0
            return self

        self._constant_prob = None
        clf = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=self.max_iter,
            class_weight="balanced",
            random_state=self.seed,
        )
        clf.fit(Xs, y_arr, sample_weight=sample_weight)
        self.coef_ = clf.coef_[0].astype(np.float64)
        self.intercept_ = float(clf.intercept_[0])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("Probe must be fitted before prediction.")
        X_arr = np.asarray(X, dtype=np.float64)
        Xs = (X_arr - self.mean_) / self.scale_
        return Xs @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class 1 (is_wrong / hallucinated)."""
        if self._constant_prob is not None:
            return np.full(len(X), self._constant_prob, dtype=np.float64)
        return _sigmoid(self.decision_function(X))

    def save(self, path_prefix: Path | str, metadata: dict[str, Any] | None = None) -> tuple[Path, Path]:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("Cannot save unfitted probe.")
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")
        np.savez(
            npz_path,
            mean=self.mean_,
            scale=self.scale_,
            coef=self.coef_,
            intercept=np.array([self.intercept_], dtype=np.float64),
            constant_prob=np.array([-1.0 if self._constant_prob is None else self._constant_prob], dtype=np.float64),
        )
        meta = {
            "probe_type": type(self).__name__,
            "C": self.C,
            "seed": self.seed,
            "max_iter": self.max_iter,
        }
        if metadata:
            meta.update(metadata)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return npz_path, meta_path

    @classmethod
    def load(cls, path_prefix: Path | str) -> "L2LogisticProbe":
        prefix = Path(path_prefix)
        npz_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        obj = cls(
            C=float(meta.get("C", 1.0)),
            seed=int(meta.get("seed", 42)),
            max_iter=int(meta.get("max_iter", 1000)),
        )
        arr = np.load(npz_path)
        obj.mean_ = arr["mean"].astype(np.float64)
        obj.scale_ = arr["scale"].astype(np.float64)
        obj.coef_ = arr["coef"].astype(np.float64)
        obj.intercept_ = float(arr["intercept"][0])
        cp = float(arr["constant_prob"][0])
        obj._constant_prob = None if cp < 0.0 else cp
        return obj


class SAPLMAProbe(L2LogisticProbe):
    """SAPLMA-style baseline probe strictly evaluated on ``post_hoc_last`` token."""

    feature_mode: str = "post_hoc_last"
    streaming_valid: bool = False


class SELinearProbe:
    """Semantic-entropy-supervised linear probe (Ridge regression on hidden states)."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, se_targets: np.ndarray) -> "SELinearProbe":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(se_targets, dtype=np.float64)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_arr)
        self.mean_ = scaler.mean_.astype(np.float64)
        self.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)
        reg = Ridge(alpha=self.alpha)
        reg.fit(Xs, y_arr)
        self.coef_ = reg.coef_.astype(np.float64)
        self.intercept_ = float(reg.intercept_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous semantic entropy (higher = more uncertain / likely wrong)."""
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("SELinearProbe must be fitted before prediction.")
        X_arr = np.asarray(X, dtype=np.float64)
        Xs = (X_arr - self.mean_) / self.scale_
        return Xs @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Map predicted SE to (0, 1) via sigmoid for compatibility with binary evaluators."""
        raw = self.predict(X)
        return _sigmoid(raw)


class SEWeakLogisticProbe(L2LogisticProbe):
    """Weakly supervised logistic probe trained on binarized semantic entropy labels (D3)."""

    def fit_from_se(self, X: np.ndarray, se_train: np.ndarray, threshold: float | None = None) -> "SEWeakLogisticProbe":
        se = np.asarray(se_train, dtype=np.float64)
        if threshold is not None:
            y_weak = (se > float(threshold)).astype(int)
        else:
            thr = float(np.median(se))
            y_weak = (se > thr).astype(int)
            # Handle discrete SE ties (e.g. >=50% at 0 or max entropy).
            if len(np.unique(y_weak)) < 2:
                y_weak = (se >= thr).astype(int)
            if len(np.unique(y_weak)) < 2:
                y_weak = (se > float(np.mean(se))).astype(int)
        self.fit(X, y_weak)
        return self
