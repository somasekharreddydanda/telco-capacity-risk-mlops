"""Tests for Calibrated XGBoost Failure Risk, PyTorch LSTM Backtest & PSI/KS Drift Monitor."""

from pathlib import Path
import numpy as np
import pandas as pd
from configs.settings import PROJECT_ROOT
from pipelines.generate_telco_telemetry import generate_dataset
from telco_mlops.features.store import ChronologicalFeatureStore
from telco_mlops.mlops.monitoring import evaluate_drift, validate_batch_data_quality
from telco_mlops.models.forecast_model import CapacityForecastBenchmark
from telco_mlops.models.risk_model import FailureRiskPipeline


def test_risk_lstm_and_drift_pipeline(tmp_path: Path) -> None:
    csv_path = generate_dataset(tmp_path, n_days=18, n_links=4, seed=7)
    raw_df = pd.read_csv(csv_path)
    dq = validate_batch_data_quality(raw_df)
    assert dq["passed"] is True

    store = ChronologicalFeatureStore(db_path=tmp_path / "telco.duckdb", sql_dir=PROJECT_ROOT / "sql")
    store.ingest_raw_dataframe(raw_df)
    feat_df = store.build_features()
    tr, va, te = store.chronological_split(feat_df)

    risk = FailureRiskPipeline()
    rm = risk.train(tr, va, te, n_trials=4)
    assert rm["pr_auc_test"] > 0.30
    assert rm["calibrated_ece"] < 0.25

    bench = CapacityForecastBenchmark(lookback=24, horizon=6)
    fm = bench.run_rolling_origin_backtest(feat_df, n_folds=2)
    assert fm["mean_metrics"]["pytorch_lstm"]["mae"] < fm["mean_metrics"]["seasonal_naive"]["mae"]

    # Drift alert test
    shifted = te.copy()
    shifted["utilization_pct"] = (shifted["utilization_pct"] + 25.0).clip(0.0, 100.0)
    drift = evaluate_drift(tr, shifted, monitored_cols=["utilization_pct"])
    assert drift["overall_status"] in {"WARN", "ALERT"}
    assert drift["features"]["utilization_pct"]["psi"] > 0.10
