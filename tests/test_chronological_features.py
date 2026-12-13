"""Tests for chronological DuckDB feature store and zero-leakage embargo splits."""

from pathlib import Path
from configs.settings import PROJECT_ROOT
from pipelines.generate_telco_telemetry import generate_dataset
import pandas as pd
from telco_mlops.features.store import ChronologicalFeatureStore


def test_chronological_split_has_strict_24h_embargo(tmp_path: Path) -> None:
    csv_path = generate_dataset(tmp_path, n_days=12, n_links=4, seed=11)
    df = pd.read_csv(csv_path)
    store = ChronologicalFeatureStore(db_path=tmp_path / "telco.duckdb", sql_dir=PROJECT_ROOT / "sql")
    store.ingest_raw_dataframe(df)
    feat_df = store.build_features()
    assert not feat_df.empty
    train_df, val_df, test_df = store.chronological_split(feat_df)

    assert int(val_df["ts_hour"].min()) - int(train_df["ts_hour"].max()) >= 24 * 3600
    assert int(test_df["ts_hour"].min()) - int(val_df["ts_hour"].max()) >= 24 * 3600
