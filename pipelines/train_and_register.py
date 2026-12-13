"""End-to-end training, rolling-origin backtesting, MLflow registration & drift simulation."""

import json
import pandas as pd
from configs.settings import PROJECT_ROOT, get_settings
from telco_mlops.features.store import ChronologicalFeatureStore
from telco_mlops.mlops.monitoring import (
    evaluate_drift,
    log_and_register_models,
    validate_batch_data_quality,
)
from telco_mlops.models.forecast_model import CapacityForecastBenchmark
from telco_mlops.models.risk_model import FailureRiskPipeline, RISK_FEATURE_COLS


def run_training_pipeline() -> dict:
    settings = get_settings()
    csv_path = settings.data_dir / "raw" / "link_telemetry_hourly.csv"
    if not csv_path.exists():
        from pipelines.generate_telco_telemetry import generate_dataset

        csv_path = generate_dataset(settings.data_dir)

    raw_df = pd.read_csv(csv_path)
    dq = validate_batch_data_quality(raw_df)
    if not dq["passed"]:
        raise RuntimeError(f"Data quality gate failed: {dq}")

    store = ChronologicalFeatureStore(db_path=settings.duckdb_path, sql_dir=settings.sql_dir)
    store.ingest_raw_dataframe(raw_df)
    feat_df = store.build_features()

    train_df, val_df, test_df = store.chronological_split(feat_df, train_frac=0.60, val_frac=0.20, embargo_hours=24)

    risk_pipe = FailureRiskPipeline()
    risk_metrics = risk_pipe.train(train_df, val_df, test_df, n_trials=10)
    risk_dir = settings.artifacts_dir / "risk_model"
    risk_pipe.save(risk_dir)

    forecast_bench = CapacityForecastBenchmark(lookback=24, horizon=6)
    forecast_metrics = forecast_bench.run_rolling_origin_backtest(feat_df, n_folds=3)
    lstm_dir = settings.artifacts_dir / "lstm_model"
    forecast_bench.save(lstm_dir)

    # Compute drift between training reference distribution and held-out test + simulated shifted stream
    train_scored = train_df.copy()
    test_scored = test_df.copy()
    train_scored["pred_risk_prob"] = risk_pipe.predict_proba(train_df)
    test_scored["pred_risk_prob"] = risk_pipe.predict_proba(test_df)

    normal_drift = evaluate_drift(
        train_scored,
        test_scored,
        monitored_cols=["utilization_pct", "error_roll_sum_12h", "temperature_c", "pred_risk_prob"],
        psi_warn=settings.psi_warn_threshold,
        psi_alert=settings.psi_alert_threshold,
    )

    shifted = test_scored.copy()
    shifted["utilization_pct"] = (shifted["utilization_pct"] + 18.0).clip(0.0, 100.0)
    shifted["temperature_c"] = shifted["temperature_c"] + 9.0
    shifted["error_roll_sum_12h"] = shifted["error_roll_sum_12h"] + 15.0
    shifted["pred_risk_prob"] = risk_pipe.predict_proba(shifted)
    alert_drift = evaluate_drift(
        train_scored,
        shifted,
        monitored_cols=["utilization_pct", "error_roll_sum_12h", "temperature_c", "pred_risk_prob"],
        psi_warn=settings.psi_warn_threshold,
        psi_alert=settings.psi_alert_threshold,
    )

    registry_report = log_and_register_models(
        mlflow_uri=settings.mlflow_uri,
        risk_metrics=risk_metrics,
        forecast_metrics=forecast_metrics,
        risk_dir=risk_dir,
        lstm_dir=lstm_dir,
    )

    report = {
        "data_quality": dq,
        "risk_scoring": risk_metrics,
        "capacity_forecasting": forecast_metrics,
        "mlflow_registry": registry_report,
        "drift_baseline_test": normal_drift,
        "drift_simulated_shift": alert_drift,
    }
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "mlops_training_and_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_training_pipeline(), indent=2))
