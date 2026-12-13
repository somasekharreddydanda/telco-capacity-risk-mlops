"""Multi-horizon capacity forecasting: PyTorch LSTM vs. Ridge Lag vs. Seasonal-Naive rolling-origin backtesting."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class CapacityLSTM(nn.Module):
    """Sequence-to-multi-step PyTorch LSTM forecaster for link utilization."""

    def __init__(self, input_dim: int = 3, hidden_dim: int = 32, horizon: int = 6) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 16), nn.ReLU(), nn.Linear(16, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def _forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(np.mean(2.0 * np.abs(err) / np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-4)) * 100.0)
    p90_abs_err = float(np.percentile(np.abs(err), 90))
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "smape_pct": round(smape, 2),
        "p90_abs_err": round(p90_abs_err, 3),
    }


def build_sequence_windows(
    df: pd.DataFrame,
    lookback: int = 24,
    horizon: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal sliding windows (X_seq, y_future, origin_ts) per link."""
    xs, ys, ts_origins = [], [], []
    feat_cols = ["utilization_pct", "error_roll_sum_12h", "temperature_c"]

    for _, grp in df.groupby("link_id"):
        grp = grp.sort_values("ts_hour").reset_index(drop=True)
        vals = grp[feat_cols].to_numpy(dtype=np.float32)
        target = grp["utilization_pct"].to_numpy(dtype=np.float32)
        ts_arr = grp["ts_hour"].to_numpy(dtype=np.int64)

        for t in range(lookback, len(grp) - horizon):
            xs.append(vals[t - lookback : t])
            ys.append(target[t : t + horizon])
            ts_origins.append(ts_arr[t - 1])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(ts_origins, dtype=np.int64)


class CapacityForecastBenchmark:
    """Evaluates PyTorch LSTM vs. Ridge Lag vs. Seasonal-Naive using rolling-origin backtesting."""

    def __init__(self, lookback: int = 24, horizon: int = 6, seed: int = 42) -> None:
        self.lookback = lookback
        self.horizon = horizon
        self.seed = seed
        self.last_model: CapacityLSTM | None = None
        self.scaler_mean: np.ndarray | None = None
        self.scaler_std: np.ndarray | None = None

    def run_rolling_origin_backtest(self, df: pd.DataFrame, n_folds: int = 3) -> dict[str, Any]:
        x_seq, y_fut, origins = build_sequence_windows(df, lookback=self.lookback, horizon=self.horizon)
        unique_ts = np.sort(np.unique(origins))
        fold_boundaries = np.quantile(unique_ts, np.linspace(0.55, 0.90, n_folds + 1))

        fold_results: list[dict[str, Any]] = []
        agg: dict[str, list[dict[str, float]]] = {"seasonal_naive": [], "ridge_lag": [], "pytorch_lstm": []}

        for f_idx in range(n_folds):
            tr_end = int(fold_boundaries[f_idx])
            te_end = int(fold_boundaries[f_idx + 1])
            tr_mask = origins <= tr_end
            te_mask = (origins > tr_end) & (origins <= te_end)

            x_tr, y_tr = x_seq[tr_mask], y_fut[tr_mask]
            x_te, y_te = x_seq[te_mask], y_fut[te_mask]

            # 1. Seasonal-Naive baseline: repeat 24h-ago values across the 6h forecast horizon
            naive_preds = x_te[:, -self.lookback : -self.lookback + self.horizon, 0]
            if naive_preds.shape[1] < self.horizon:
                naive_preds = np.repeat(x_te[:, -1:, 0], self.horizon, axis=1)
            m_naive = _forecast_metrics(y_te, naive_preds)

            # 2. Ridge Regression over flattened utilization lags
            u_tr = x_tr[:, :, 0]
            u_te = x_te[:, :, 0]
            u_tr_aug = np.hstack([u_tr, np.ones((len(u_tr), 1), dtype=np.float32)])
            u_te_aug = np.hstack([u_te, np.ones((len(u_te), 1), dtype=np.float32)])
            reg = 5.0 * np.eye(u_tr_aug.shape[1], dtype=np.float64)
            reg[-1, -1] = 0.0
            w_ridge = np.linalg.solve(u_tr_aug.T @ u_tr_aug + reg, u_tr_aug.T @ y_tr)
            ridge_preds = (u_te_aug @ w_ridge).astype(np.float32)
            m_ridge = _forecast_metrics(y_te, ridge_preds)

            # 3. PyTorch LSTM
            lstm_preds, model, mu, sd = self._train_and_predict_lstm(x_tr, y_tr, x_te)
            m_lstm = _forecast_metrics(y_te, lstm_preds)

            self.last_model = model
            self.scaler_mean = mu
            self.scaler_std = sd

            agg["seasonal_naive"].append(m_naive)
            agg["ridge_lag"].append(m_ridge)
            agg["pytorch_lstm"].append(m_lstm)
            fold_results.append(
                {"fold": f_idx + 1, "train_windows": int(len(x_tr)), "test_windows": int(len(x_te)), "lstm": m_lstm, "seasonal_naive": m_naive, "ridge_lag": m_ridge}
            )

        summary = {
            model_name: {
                metric: round(float(np.mean([f[metric] for f in folds])), 3)
                for metric in ("mae", "rmse", "smape_pct", "p90_abs_err")
            }
            for model_name, folds in agg.items()
        }
        return {"n_folds": n_folds, "horizon_hours": self.horizon, "mean_metrics": summary, "folds": fold_results}

    def _train_and_predict_lstm(
        self, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray
    ) -> tuple[np.ndarray, CapacityLSTM, np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        mu = x_tr.mean(axis=(0, 1), keepdims=True)
        sd = np.maximum(x_tr.std(axis=(0, 1), keepdims=True), 1e-4)
        y_mu = float(mu[0, 0, 0])
        y_sd = float(sd[0, 0, 0])

        x_tr_s = torch.tensor((x_tr - mu) / sd, dtype=torch.float32)
        y_tr_s = torch.tensor((y_tr - y_mu) / y_sd, dtype=torch.float32)
        x_te_s = torch.tensor((x_te - mu) / sd, dtype=torch.float32)

        model = CapacityLSTM(input_dim=x_tr.shape[2], hidden_dim=32, horizon=self.horizon)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        model.train()
        batch_size = min(128, max(32, len(x_tr_s) // 16))
        for _ in range(30):
            perm = torch.randperm(len(x_tr_s))
            for i in range(0, len(x_tr_s), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                pred = model(x_tr_s[idx])
                loss = loss_fn(pred, y_tr_s[idx])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(x_te_s).cpu().numpy() * y_sd + y_mu
        return preds, model, mu, sd

    def save(self, out_dir: Path) -> None:
        assert self.last_model is not None and self.scaler_mean is not None and self.scaler_std is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.last_model.state_dict(), out_dir / "capacity_lstm.pt")
        np.savez(out_dir / "lstm_scaler.npz", mean=self.scaler_mean, std=self.scaler_std)
