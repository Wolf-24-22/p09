"""Small capacity-limited PyTorch MLP probe with internal entity-grouped early stopping."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class SmallMLPProbe:
    """1-hidden-layer MLP comparison probe (never peeks at DEV for early stopping)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        weight_decay: float = 1e-2,
        lr: float = 1e-3,
        max_epochs: int = 50,
        patience: int = 8,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.lr = float(lr)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.net_: nn.Module | None = None
        self._constant_prob: float | None = None

    def _split_internal_val(
        self,
        n: int,
        groups: list[str] | None,
        val_frac: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        if groups is not None and len(groups) == n:
            uniq = sorted(set(groups))
            if len(uniq) >= 3:
                rng.shuffle(uniq)
                n_val = max(1, int(round(len(uniq) * val_frac)))
                val_groups = set(uniq[:n_val])
                val_idx = np.array([i for i, g in enumerate(groups) if g in val_groups], dtype=int)
                tr_idx = np.array([i for i, g in enumerate(groups) if g not in val_groups], dtype=int)
                if len(val_idx) > 0 and len(tr_idx) > 0:
                    return tr_idx, val_idx
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_frac)))
        if n <= 4:
            return perm, perm
        return perm[n_val:], perm[:n_val]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: list[str] | None = None,
    ) -> "SmallMLPProbe":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_arr).astype(np.float32)
        self.mean_ = scaler.mean_.astype(np.float32)
        self.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float32)

        classes = np.unique(y_arr)
        if len(classes) < 2:
            self._constant_prob = float(classes[0]) if len(classes) == 1 else 0.5
            self.net_ = None
            return self
        self._constant_prob = None

        torch.manual_seed(self.seed)
        tr_idx, val_idx = self._split_internal_val(len(y_arr), groups)
        # Ensure training slice has both classes; otherwise use full set.
        if len(np.unique(y_arr[tr_idx])) < 2:
            tr_idx = np.arange(len(y_arr))
            val_idx = tr_idx

        x_tr = torch.tensor(Xs[tr_idx], dtype=torch.float32)
        y_tr = torch.tensor(y_arr[tr_idx], dtype=torch.float32).unsqueeze(1)
        x_val = torch.tensor(Xs[val_idx], dtype=torch.float32)
        y_val = torch.tensor(y_arr[val_idx], dtype=torch.float32).unsqueeze(1)

        in_dim = Xs.shape[1]
        net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )
        n_pos = max(1.0, float((y_arr[tr_idx] == 1).sum()))
        n_neg = max(1.0, float((y_arr[tr_idx] == 0).sum()))
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_loss = float("inf")
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        stale = 0

        for _ in range(self.max_epochs):
            net.train()
            opt.zero_grad()
            loss = loss_fn(net(x_tr), y_tr)
            loss.backward()
            opt.step()

            net.eval()
            with torch.no_grad():
                v_loss = float(loss_fn(net(x_val), y_val).item())
            if v_loss < best_loss - 1e-5:
                best_loss = v_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._constant_prob is not None:
            return np.full(len(X), self._constant_prob, dtype=np.float64)
        if self.net_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("SmallMLPProbe must be fitted before prediction.")
        Xs = ((np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_).astype(np.float32)
        with torch.no_grad():
            logits = self.net_(torch.tensor(Xs, dtype=torch.float32)).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs.astype(np.float64)
