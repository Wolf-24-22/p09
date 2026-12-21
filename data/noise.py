"""Controlled training-only label noise injection for D3 robustness experiments."""

from __future__ import annotations

import numpy as np


def inject_label_noise(
    y_train: np.ndarray,
    noise_rate: float,
    seed: int = 42,
    mode: str = "symmetric",
) -> np.ndarray:
    """Flip a fraction ``noise_rate`` of training labels WITHOUT mutating the input.

    Always apply this to TRAIN labels ONLY; dev and test evaluations must use
    clean ground-truth labels.
    """
    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError(f"noise_rate must be in [0, 1], got {noise_rate}")
    y = np.asarray(y_train, dtype=int).copy()
    if noise_rate == 0.0 or len(y) == 0:
        return y

    rng = np.random.default_rng(seed)
    n = len(y)
    if mode == "symmetric":
        n_flip = int(round(noise_rate * n))
        if n_flip > 0:
            idx = rng.choice(n, size=n_flip, replace=False)
            y[idx] = 1 - y[idx]
        return y
    if mode == "fn_only":
        # Simulates EM false negatives (true correct marked wrong -> y=1).
        pos_mask = np.where(y == 0)[0]
        n_flip = int(round(noise_rate * len(pos_mask)))
        if n_flip > 0:
            idx = rng.choice(pos_mask, size=n_flip, replace=False)
            y[idx] = 1
        return y
    if mode == "fp_only":
        neg_mask = np.where(y == 1)[0]
        n_flip = int(round(noise_rate * len(neg_mask)))
        if n_flip > 0:
            idx = rng.choice(neg_mask, size=n_flip, replace=False)
            y[idx] = 0
        return y
    raise ValueError(f"Unknown noise mode: {mode!r}")
