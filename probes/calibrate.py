"""Post-hoc probability calibration (Platt scaling & isotonic regression) fitted on DEV only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


class PlattCalibrator:
    """1D logistic calibration fitted on DEV log-odds predictions."""

    def __init__(self) -> None:
        self.a_: float = 1.0
        self.b_: float = 0.0
        self._identity: bool = False

    def fit(self, probs_dev: np.ndarray, y_dev: np.ndarray) -> "PlattCalibrator":
        p = np.asarray(probs_dev, dtype=np.float64)
        y = np.asarray(y_dev, dtype=int)
        if len(np.unique(y)) < 2 or len(p) < 4:
            self._identity = True
            return self
        self._identity = False
        logits = _safe_logit(p).reshape(-1, 1)
        lr = LogisticRegression(C=1e4, solver="lbfgs")
        lr.fit(logits, y)
        self.a_ = float(lr.coef_[0, 0])
        self.b_ = float(lr.intercept_[0])
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if self._identity:
            return np.clip(p, 0.0, 1.0)
        z = np.clip(self.a_ * _safe_logit(p) + self.b_, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"type": "platt", "a": self.a_, "b": self.b_, "identity": self._identity}, indent=2),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: Path | str) -> "PlattCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls()
        obj.a_ = float(data["a"])
        obj.b_ = float(data["b"])
        obj._identity = bool(data.get("identity", False))
        return obj


class IsotonicCalibrator:
    """Non-parametric monotonic calibration fitted on DEV probabilities."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._identity: bool = False

    def fit(self, probs_dev: np.ndarray, y_dev: np.ndarray) -> "IsotonicCalibrator":
        p = np.asarray(probs_dev, dtype=np.float64)
        y = np.asarray(y_dev, dtype=int)
        if len(np.unique(y)) < 2 or len(p) < 4:
            self._identity = True
            return self
        self._identity = False
        self._iso.fit(p, y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if self._identity:
            return np.clip(p, 0.0, 1.0)
        return np.asarray(self._iso.transform(p), dtype=np.float64)


def fit_calibrator(method: str, probs_dev: np.ndarray, y_dev: np.ndarray) -> PlattCalibrator | IsotonicCalibrator:
    if method == "platt":
        return PlattCalibrator().fit(probs_dev, y_dev)
    if method == "isotonic":
        return IsotonicCalibrator().fit(probs_dev, y_dev)
    raise ValueError(f"Unknown calibration method: {method!r}")


def oof_calibrate_predictions(
    method: str,
    probs_dev: np.ndarray,
    y_dev: np.ndarray,
    groups: list[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, PlattCalibrator | IsotonicCalibrator]:
    """Compute honest out-of-fold calibrated DEV probabilities + full-DEV calibrator.

    Avoids optimistically evaluating calibration (ECE/Brier) in-sample on the same
    DEV predictions used to fit the calibrator, while still returning a full-DEV
    calibrator for downstream TEST / transfer evaluation.
    """
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    p = np.asarray(probs_dev, dtype=np.float64)
    y = np.asarray(y_dev, dtype=int)
    oof = np.clip(p.copy(), 0.0, 1.0)
    full_cal = fit_calibrator(method, p, y)

    if len(p) < 6 or len(np.unique(y)) < 2:
        return oof, full_cal

    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    if groups is not None and len(groups) == len(p):
        n_groups = len(set(groups))
        k = min(n_splits, n_groups)
        if k >= 2:
            splitter = GroupKFold(n_splits=k)
            for tr_idx, va_idx in splitter.split(p, y, groups=groups):
                cal = fit_calibrator(method, p[tr_idx], y[tr_idx])
                oof[va_idx] = cal.transform(p[va_idx])
            return oof, full_cal

    k = min(n_splits, min_class)
    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(p.reshape(-1, 1), y):
            cal = fit_calibrator(method, p[tr_idx], y[tr_idx])
            oof[va_idx] = cal.transform(p[va_idx])
    return oof, full_cal
