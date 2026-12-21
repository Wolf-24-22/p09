"""Mass-mean (difference of class means) probe with 1D logistic calibration."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class MassMeanProbe:
    """Projects standardized hidden states onto unit vector ``mu_wrong - mu_correct``."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.direction_: np.ndarray | None = None
        self.coef_1d_: float = 1.0
        self.intercept_1d_: float = 0.0
        self._constant_prob: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MassMeanProbe":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_arr)
        self.mean_ = scaler.mean_.astype(np.float64)
        self.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)

        pos = Xs[y_arr == 1]
        neg = Xs[y_arr == 0]
        if len(pos) == 0 or len(neg) == 0:
            self._constant_prob = float(y_arr[0]) if len(y_arr) else 0.5
            self.direction_ = np.zeros(X_arr.shape[1], dtype=np.float64)
            return self

        self._constant_prob = None
        diff = pos.mean(axis=0) - neg.mean(axis=0)
        norm = float(np.linalg.norm(diff))
        self.direction_ = diff / norm if norm > 1e-12 else np.zeros_like(diff)

        proj = (Xs @ self.direction_).reshape(-1, 1)
        lr = LogisticRegression(class_weight="balanced", random_state=self.seed)
        lr.fit(proj, y_arr)
        self.coef_1d_ = float(lr.coef_[0, 0])
        self.intercept_1d_ = float(lr.intercept_[0])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.direction_ is None:
            raise RuntimeError("MassMeanProbe must be fitted before prediction.")
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return (Xs @ self.direction_) * self.coef_1d_ + self.intercept_1d_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._constant_prob is not None:
            return np.full(len(X), self._constant_prob, dtype=np.float64)
        return _sigmoid(self.decision_function(X))
