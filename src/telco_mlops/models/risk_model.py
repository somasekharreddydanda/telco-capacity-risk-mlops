"""Failure-risk scoring: Optuna-tuned XGBoost + Platt probability calibration + PR-AUC & Lead-Time evaluation."""

import json
from pathlib import Path
from typing import Any
import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize
import xgboost as xgb


RISK_FEATURE_COLS = [
    "utilization_pct",
    "error_count",
    "crc_errors",
    "optical_rx_dbm",
    "temperature_c",
    "util_lag_1h",
    "util_lag_6h",
    "util_lag_24h",
    "util_roll_mean_12h",
    "util_roll_std_24h",
    "util_trend_6h",
    "error_roll_sum_12h",
    "crc_roll_sum_24h",
    "temp_delta_6h",
    "optical_delta_12h",
]


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Average Precision (PR-AUC) via step-wise precision-recall integration."""
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    precisions = tp / ranks
    return float(np.sum(precisions * y_sorted) / n_pos)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC via Mann-Whitney U rank statistic."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_brier_and_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    brier = float(np.mean((probs - y_true) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs > bins[i]) & (probs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return round(brier, 5), round(float(ece), 5)


def compute_actionable_lead_time_hours(df_test: pd.DataFrame, probs: np.ndarray, threshold: float = 0.45) -> dict[str, Any]:
    """Measure how many hours ahead of failure_event the calibrated risk crosses alert threshold."""
    work = df_test[["link_id", "ts_hour", "failure_event", "failure_within_24h"]].copy()
    work["prob"] = probs
    lead_hours: list[float] = []
    caught_episodes = 0
    total_episodes = 0

    for _, grp in work.groupby("link_id"):
        grp = grp.sort_values("ts_hour").reset_index(drop=True)
        failure_rows = grp[grp["failure_event"] == 1]
        for idx in failure_rows.index:
            total_episodes += 1
            fail_ts = int(grp.loc[idx, "ts_hour"])
            lookback = grp[(grp["ts_hour"] >= fail_ts - 24 * 3600) & (grp["ts_hour"] < fail_ts)]
            alerts = lookback[lookback["prob"] >= threshold]
            if not alerts.empty:
                caught_episodes += 1
                first_alert_ts = int(alerts["ts_hour"].min())
                lead_hours.append((fail_ts - first_alert_ts) / 3600.0)

    return {
        "total_failure_episodes": total_episodes,
        "episodes_warned_in_advance": caught_episodes,
        "advance_warning_recall": round(caught_episodes / max(1, total_episodes), 4),
        "mean_actionable_lead_time_hours": round(float(np.mean(lead_hours)), 2) if lead_hours else 0.0,
        "median_actionable_lead_time_hours": round(float(np.median(lead_hours)), 2) if lead_hours else 0.0,
    }


class FailureRiskPipeline:
    """Native XGBoost Booster failure-risk scorer with Optuna HPO and Platt probability calibration."""

    def __init__(self) -> None:
        self.model: xgb.Booster | None = None
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self.feature_cols = list(RISK_FEATURE_COLS)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def _fit_platt(self, raw_probs: np.ndarray, y_val: np.ndarray) -> None:
        clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))

        def loss(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            p = np.clip(self._sigmoid(a * logits + b), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

        res = minimize(loss, x0=np.array([1.0, 0.0]), method="BFGS")
        self.platt_a = float(res.x[0])
        self.platt_b = float(res.x[1])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        x = df[self.feature_cols].to_numpy(dtype=np.float32)
        dmat = xgb.DMatrix(x, feature_names=self.feature_cols)
        raw = np.clip(self.model.predict(dmat), 1e-6, 1.0 - 1e-6)
        logits = np.log(raw / (1.0 - raw))
        return self._sigmoid(self.platt_a * logits + self.platt_b)

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        n_trials: int = 10,
        alert_threshold: float = 0.40,
    ) -> dict[str, Any]:
        x_tr = train_df[self.feature_cols].to_numpy(dtype=np.float32)
        y_tr = train_df["failure_within_24h"].to_numpy(dtype=int)
        x_va = val_df[self.feature_cols].to_numpy(dtype=np.float32)
        y_va = val_df["failure_within_24h"].to_numpy(dtype=int)
        x_te = test_df[self.feature_cols].to_numpy(dtype=np.float32)
        y_te = test_df["failure_within_24h"].to_numpy(dtype=int)

        pos = max(1, int(np.sum(y_tr == 1)))
        neg = max(1, int(np.sum(y_tr == 0)))
        spw = neg / pos

        dtrain = xgb.DMatrix(x_tr, label=y_tr, feature_names=self.feature_cols)
        dval = xgb.DMatrix(x_va, label=y_va, feature_names=self.feature_cols)
        dtest = xgb.DMatrix(x_te, label=y_te, feature_names=self.feature_cols)

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: optuna.Trial) -> float:
            rounds = trial.suggest_int("n_estimators", 50, 140)
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "scale_pos_weight": spw,
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "seed": 42,
                "nthread": 2,
            }
            bst = xgb.train(params, dtrain, num_boost_round=rounds, verbose_eval=False)
            va_probs = bst.predict(dval)
            return compute_pr_auc(y_va, va_probs)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        best_params = dict(study.best_params)
        best_rounds = int(best_params.pop("n_estimators"))
        train_params = {
            **best_params,
            "scale_pos_weight": spw,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "seed": 42,
            "nthread": 2,
        }
        self.model = xgb.train(train_params, dtrain, num_boost_round=best_rounds, verbose_eval=False)

        va_raw = self.model.predict(dval)
        self._fit_platt(va_raw, y_va)

        te_raw = self.model.predict(dtest)
        te_cal = self.predict_proba(test_df)

        raw_brier, raw_ece = compute_brier_and_ece(y_te, te_raw)
        cal_brier, cal_ece = compute_brier_and_ece(y_te, te_cal)
        lead_stats = compute_actionable_lead_time_hours(test_df, te_cal, threshold=alert_threshold)

        return {
            "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "positive_rate_test": round(float(np.mean(y_te)), 4),
            "best_params": {**best_params, "n_estimators": best_rounds},
            "pr_auc_test": round(compute_pr_auc(y_te, te_cal), 4),
            "roc_auc_test": round(compute_roc_auc(y_te, te_cal), 4),
            "uncalibrated_brier": raw_brier,
            "calibrated_brier": cal_brier,
            "uncalibrated_ece": raw_ece,
            "calibrated_ece": cal_ece,
            "lead_time_metrics": lead_stats,
        }

    def save(self, out_dir: Path) -> None:
        assert self.model is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(out_dir / "xgb_risk.json"))
        (out_dir / "risk_meta.json").write_text(
            json.dumps(
                {"feature_cols": self.feature_cols, "platt_a": self.platt_a, "platt_b": self.platt_b},
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, out_dir: Path) -> "FailureRiskPipeline":
        meta = json.loads((out_dir / "risk_meta.json").read_text(encoding="utf-8"))
        inst = cls()
        inst.feature_cols = meta["feature_cols"]
        inst.platt_a = float(meta["platt_a"])
        inst.platt_b = float(meta["platt_b"])
        m = xgb.Booster()
        m.load_model(str(out_dir / "xgb_risk.json"))
        inst.model = m
        return inst
