"""FastAPI tests for TelcoGuard."""

from pathlib import Path
from fastapi.testclient import TestClient
from configs.settings import PROJECT_ROOT, Settings
from telco_mlops.api.app import create_app


def test_telco_api_health_and_ui(tmp_path: Path) -> None:
    s = Settings(
        data_dir=PROJECT_ROOT / "data",
        sql_dir=PROJECT_ROOT / "sql",
        artifacts_dir=tmp_path / "artifacts",
        duckdb_path=tmp_path / "t.duckdb",
    )
    app = create_app(settings=s)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "healthy"
