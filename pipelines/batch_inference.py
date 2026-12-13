"""Scheduled batch scoring job enforcing data quality contracts and drift checks."""

import json
from pathlib import Path
import pandas as pd
from configs.settings import PROJECT_ROOT, get_settings
from telco_mlops.features.store import ChronologicalFeatureStore
from telco_mlops.mlops.monitoring import evaluate_drift, validate_batch_data_quality
from telco_mlops.models.risk_model import FailureRiskPipeline


def run_batch_scoring(top_k_alerts: int = 10) -> dict:
    settings = get_settings()
    risk_dir = settings.artifacts_dir / "risk_model"
    if not (risk_dir / "risk_meta.json").exists():
        from pipelines.train_and_register import run_training_pipeline

        run_training_pipeline()

    raw_df = pd.read_csv(settings.data_dir / "raw" / "link_telemetry_hourly.csv")
    dq = validate_batch_data_quality(raw_df)
    if not dq["passed"]:
        raise ValueError(f"Batch aborted due to failed data quality contract: {dq}")

    store = ChronologicalFeatureStore(db_path=settings.duckdb_path, sql_dir=settings.sql_dir)
    feat_df = store.build_features()
    train_df, _, test_df = store.chronological_split(feat_df)

    pipe = FailureRiskPipeline.load(risk_dir)
    latest = feat_df.sort_values("ts_hour").groupby("link_id").tail(1).copy()
    latest["failure_risk_prob"] = pipe.predict_proba(latest)
    latest["risk_tier"] = pd.cut(
        latest["failure_risk_prob"], bins=[-0.1, 0.25, 0.55, 1.1], labels=["LOW", "ELEVATED", "CRITICAL"]
    ).astype(str)

    train_ref = train_df.copy()
    train_ref["pred_risk_prob"] = pipe.predict_proba(train_df)
    cur_eval = test_df.copy()
    cur_eval["pred_risk_prob"] = pipe.predict_proba(test_df)

    drift = evaluate_drift(
        train_ref,
        cur_eval,
        monitored_cols=["utilization_pct", "error_roll_sum_12h", "temperature_c", "pred_risk_prob"],
        psi_warn=settings.psi_warn_threshold,
        psi_alert=settings.psi_alert_threshold,
    )

    top_links = latest.sort_values("failure_risk_prob", ascending=False).head(top_k_alerts)[
        ["link_id", "region", "utilization_pct", "error_roll_sum_12h", "temperature_c", "failure_risk_prob", "risk_tier"]
    ].to_dict(orient="records")

    out = {"data_quality": dq, "drift_status": drift, "top_risk_links": top_links}
    out_path = settings.artifacts_dir / "latest_batch_predictions.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_batch_scoring(), indent=2))
