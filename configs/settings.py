"""Settings for TelcoGuard Predictive Risk & Capacity MLOps Platform."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TELCO_MLOPS_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    data_dir: Path = PROJECT_ROOT / "data"
    sql_dir: Path = PROJECT_ROOT / "sql"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    duckdb_path: Path = PROJECT_ROOT / "artifacts" / "telco_mlops.duckdb"
    mlflow_uri: str = f"file:{(PROJECT_ROOT / 'mlruns').as_posix()}"

    psi_warn_threshold: float = 0.10
    psi_alert_threshold: float = 0.25
    gcp_project: str = "your-gcp-project-id"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return s
