"""Data quality contracts, MLflow Model Registry promotion gates, and PSI/KS Drift Monitoring."""

from datetime import UTC, datetime
import json
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
from pathlib import Path
from typing import Any
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class DataQualityReport(dict):
    pass


def validate_batch_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Enforce schema, null-rate, and physical domain bounds prior to batch inference."""
    checks: dict[str, bool] = {
        "non_empty": len(df) > 0,
        "zero_null_utilization": int(df["utilization_pct"].isna().sum()) == 0,
        "utilization_bounds_0_100": bool((df["utilization_pct"] >= 0.0).all() and (df["utilization_pct"] <= 100.0).all()),
        "non_negative_errors": bool((df["error_count"] >= 0).all() and (df["crc_errors"] >= 0).all()),
        "temperature_physical_bounds": bool((df["temperature_c"] >= -20.0).all() and (df["temperature_c"] <= 95.0).all()),
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "rows_validated": len(df),
        "checks": checks,
        "checked_at": datetime.now(UTC).isoformat(),
    }


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) across reference quantile bins."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(expected, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    monitored_cols: list[str],
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict[str, Any]:
    """Compute feature-level and prediction-score drift using PSI and 2-sample KS test."""
    feature_reports: dict[str, dict[str, Any]] = {}
    overall_status = "OK"

    for col in monitored_cols:
        ref_vals = reference_df[col].to_numpy(dtype=np.float64)
        cur_vals = current_df[col].to_numpy(dtype=np.float64)
        psi = compute_psi(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals)

        if psi >= psi_alert:
            status = "ALERT"
            overall_status = "ALERT"
        elif psi >= psi_warn or float(ks_res.pvalue) < 0.01:
            status = "WARN"
            if overall_status == "OK":
                overall_status = "WARN"
        else:
            status = "OK"

        feature_reports[col] = {
            "psi": psi,
            "ks_statistic": round(float(ks_res.statistic), 4),
            "ks_pvalue": round(float(ks_res.pvalue), 6),
            "ref_mean": round(float(np.mean(ref_vals)), 3),
            "cur_mean": round(float(np.mean(cur_vals)), 3),
            "status": status,
        }

    return {
        "overall_status": overall_status,
        "thresholds": {"psi_warn": psi_warn, "psi_alert": psi_alert},
        "features": feature_reports,
        "evaluated_at": datetime.now(UTC).isoformat(),
    }


def log_and_register_models(
    mlflow_uri: str,
    risk_metrics: dict[str, Any],
    forecast_metrics: dict[str, Any],
    risk_dir: Path,
    lstm_dir: Path,
) -> dict[str, Any]:
    """Log experiments to MLflow and apply promotion gate checks."""
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("telco-capacity-risk-mlops")

    lstm_mae = forecast_metrics["mean_metrics"]["pytorch_lstm"]["mae"]
    naive_mae = forecast_metrics["mean_metrics"]["seasonal_naive"]["mae"]
    ridge_mae = forecast_metrics["mean_metrics"].get("ridge_lag", {}).get("mae")
    pr_auc = risk_metrics["pr_auc_test"]
    ece = risk_metrics["calibrated_ece"]

    candidates = {"seasonal_naive": naive_mae, "pytorch_lstm": lstm_mae}
    if ridge_mae is not None:
        candidates["ridge_lag"] = ridge_mae
    best_forecaster = min(candidates, key=lambda k: candidates[k])

    promote_risk = pr_auc >= 0.65 and ece <= 0.08
    promote_lstm = best_forecaster == "pytorch_lstm" and lstm_mae < naive_mae

    with mlflow.start_run(run_name="risk-xgb-and-capacity-forecast") as run:
        mlflow.log_params(risk_metrics["best_params"])
        mlflow.log_metric("risk_pr_auc", pr_auc)
        mlflow.log_metric("risk_roc_auc", risk_metrics["roc_auc_test"])
        mlflow.log_metric("risk_calibrated_ece", ece)
        mlflow.log_metric("lstm_backtest_mae", lstm_mae)
        mlflow.log_metric("seasonal_naive_mae", naive_mae)
        if ridge_mae is not None:
            mlflow.log_metric("ridge_lag_mae", ridge_mae)
        mlflow.set_tag("risk_promotion_stage", "Production" if promote_risk else "Staging")
        mlflow.set_tag("best_forecaster_model", best_forecaster)
        mlflow.set_tag("lstm_promotion_stage", "Production" if promote_lstm else "Staging")
        mlflow.log_artifacts(str(risk_dir), artifact_path="risk_model")
        mlflow.log_artifacts(str(lstm_dir), artifact_path="lstm_model")
        run_id = run.info.run_id

    return {
        "mlflow_run_id": run_id,
        "risk_stage": "Production" if promote_risk else "Staging",
        "best_forecaster_model": best_forecaster,
        "lstm_stage": "Production" if promote_lstm else "Staging",
        "gate_checks": {
            "risk_pr_auc_ge_0_65": pr_auc >= 0.65,
            "risk_ece_le_0_08": ece <= 0.08,
            "lstm_beats_seasonal_naive": lstm_mae < naive_mae,
            "lstm_is_overall_winner": promote_lstm,
        },
    }
