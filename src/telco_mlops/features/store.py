"""Leakage-free chronological feature store backed by DuckDB (BigQuery SQL mirror)."""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


class ChronologicalFeatureStore:
    """Builds historical telemetry features and enforces gap-separated chronological splits."""

    def __init__(self, db_path: Path, sql_dir: Path) -> None:
        self.db_path = db_path
        self.sql_dir = sql_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS raw_link_telemetry (
                    link_id VARCHAR,
                    region VARCHAR,
                    ts_hour BIGINT,
                    utilization_pct DOUBLE,
                    error_count INTEGER,
                    crc_errors INTEGER,
                    optical_rx_dbm DOUBLE,
                    temperature_c DOUBLE,
                    failure_event INTEGER
                );
                """
            )

    def ingest_raw_dataframe(self, df: pd.DataFrame) -> int:
        with self._connect() as conn:
            conn.execute("DELETE FROM raw_link_telemetry")
            conn.register("tmp_raw_telco", df)
            conn.execute("INSERT INTO raw_link_telemetry SELECT * FROM tmp_raw_telco")
        return len(df)

    def build_features(self) -> pd.DataFrame:
        sql = (self.sql_dir / "bigquery" / "chronological_features.sql").read_text(encoding="utf-8")
        with self._connect() as conn:
            df = conn.execute(sql).df()
        return df

    @staticmethod
    def chronological_split(
        df: pd.DataFrame,
        train_frac: float = 0.60,
        val_frac: float = 0.20,
        embargo_hours: int = 24,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split strictly by ts_hour with a 24h embargo gap matching the forward label horizon."""
        ts_sorted = np.sort(df["ts_hour"].unique())
        tr_cut = int(ts_sorted[int(len(ts_sorted) * train_frac)])
        va_start = tr_cut + embargo_hours * 3600
        va_cut = int(ts_sorted[int(len(ts_sorted) * (train_frac + val_frac))])
        te_start = va_cut + embargo_hours * 3600

        train_df = df[df["ts_hour"] <= tr_cut].reset_index(drop=True)
        val_df = df[(df["ts_hour"] > va_start) & (df["ts_hour"] <= va_cut)].reset_index(drop=True)
        test_df = df[df["ts_hour"] > te_start].reset_index(drop=True)
        return train_df, val_df, test_df
