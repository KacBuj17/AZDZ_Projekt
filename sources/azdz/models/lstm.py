"""LSTM one-step-ahead forecaster in PyTorch (GPU if available), recursive over the horizon.

Input for day ``t``:
- sequence of the last ``window`` days: log1p(sales) relative to the window's own mean level,
  plus day of week (sin/cos),
- calendar features of day ``t`` itself (day of week, month, holidays and retail events),
  concatenated to the last LSTM hidden state before the output head.
The target is log1p(sales_t) relative to the same window level.

Window-level normalisation makes the network independent of the absolute sales level.
With a global scaler the recursive forecast drifted towards the training mean (which includes
the low 2017 ramp-up) and collapsed after a few days. The spread scale is fitted on the
training data only. Early stopping uses the last
``val_days`` of the training data as a validation block (chronological, no shuffling
across the train/validation boundary).
"""

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from azdz.features import EVENT_COLS, calendar_features


def _calendar_matrix(dates: pd.DatetimeIndex) -> np.ndarray:
    cal = calendar_features(dates)
    dow = 2 * np.pi * cal["dow"] / 7
    month = 2 * np.pi * (cal["month"] - 1) / 12
    # first two columns (day of week) are also used in the input sequence
    return np.column_stack(
        [np.sin(dow), np.cos(dow), np.sin(month), np.cos(month)] + [cal[c] for c in EVENT_COLS]
    ).astype(np.float32)


class _Net(nn.Module):
    def __init__(self, n_seq: int, n_exog: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_exog, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, seq: torch.Tensor, exog: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)
        return self.head(torch.cat([out[:, -1], exog], dim=1)).squeeze(1)


class LSTMForecaster:
    def __init__(
        self,
        window: int = 28,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 32,
        max_epochs: int = 400,
        patience: int = 40,
        val_days: int = 56,
        seed: int = 42,
        device: str | None = None,
    ):
        self.params = dict(
            window=window, hidden=hidden, layers=layers, dropout=dropout, lr=lr, weight_decay=weight_decay,
            batch_size=batch_size, max_epochs=max_epochs, patience=patience, val_days=val_days, seed=seed,
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _seed(self) -> None:
        seed = self.params["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _window(self, log_y: np.ndarray, cal: np.ndarray, t: int):
        """Sequence input and level for predicting day ``t`` from days ``t-window .. t-1``."""
        w = self.params["window"]
        level = log_y[t - w : t].mean()
        rel = (log_y[t - w : t] - level) / self.scale_
        return np.column_stack([rel, cal[t - w : t, :2]]).astype(np.float32), level

    def _samples(self, log_y: np.ndarray, cal: np.ndarray):
        seqs, targets = [], []
        for t in range(self.params["window"], len(log_y)):
            seq, level = self._window(log_y, cal, t)
            seqs.append(seq)
            targets.append((log_y[t] - level) / self.scale_)
        idx = np.arange(self.params["window"], len(log_y))
        return np.stack(seqs), cal[idx], np.asarray(targets, np.float32)

    def fit(self, train: pd.Series) -> "LSTMForecaster":
        p = self.params
        self._seed()
        log_y = np.log1p(train.to_numpy(float))
        w = p["window"]
        rel = [log_y[t] - log_y[t - w : t].mean() for t in range(w, len(log_y))]
        self.scale_ = float(np.std(rel)) or 1.0

        seq, exog, target = self._samples(log_y, _calendar_matrix(train.index))
        n_val = min(p["val_days"], len(target) // 4)
        tensors = [torch.tensor(a, device=self.device) for a in (seq, exog, target)]
        train_t = [t[:-n_val] for t in tensors]
        val_t = [t[-n_val:] for t in tensors]

        self.net_ = _Net(seq.shape[2], exog.shape[1], p["hidden"], p["layers"], p["dropout"]).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        loss_fn = nn.MSELoss()
        gen = torch.Generator(device="cpu").manual_seed(p["seed"])

        best, best_state, bad_epochs, self.history_ = np.inf, None, 0, []
        start = time.perf_counter()
        for epoch in range(p["max_epochs"]):
            self.net_.train()
            perm = torch.randperm(len(train_t[2]), generator=gen).to(self.device)
            for i in range(0, len(perm), p["batch_size"]):
                b = perm[i : i + p["batch_size"]]
                opt.zero_grad()
                loss = loss_fn(self.net_(train_t[0][b], train_t[1][b]), train_t[2][b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()

            self.net_.eval()
            with torch.no_grad():
                train_loss = loss_fn(self.net_(train_t[0], train_t[1]), train_t[2]).item()
                val_loss = loss_fn(self.net_(val_t[0], val_t[1]), val_t[2]).item()
            self.history_.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            if val_loss < best - 1e-6:
                best, best_state, bad_epochs, self.best_epoch_ = val_loss, copy.deepcopy(self.net_.state_dict()), 0, epoch
            else:
                bad_epochs += 1
                if bad_epochs >= p["patience"]:
                    break

        self.net_.load_state_dict(best_state)
        self.train_seconds_ = time.perf_counter() - start
        self.history_ = pd.DataFrame(self.history_)
        return self

    @torch.no_grad()
    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        w = self.params["window"]
        self.net_.eval()
        future = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        dates = history.index[-w:].append(future)
        cal = _calendar_matrix(dates)
        log_y = np.log1p(history.iloc[-w:].to_numpy(float))

        for step in range(horizon):
            t = w + step
            seq, level = self._window(log_y, cal, t)
            rel = self.net_(
                torch.tensor(seq[None], device=self.device), torch.tensor(cal[t][None], device=self.device)
            ).item()
            log_y = np.append(log_y, level + rel * self.scale_)

        return pd.Series(np.expm1(log_y[w:]), index=future).clip(lower=0)
