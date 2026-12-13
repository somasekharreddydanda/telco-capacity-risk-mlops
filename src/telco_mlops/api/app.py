"""FastAPI service & MLOps Monitoring Dashboard for TelcoGuard."""

import json
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import pandas as pd
from configs.settings import PROJECT_ROOT, Settings, get_settings
from telco_mlops.models.risk_model import FailureRiskPipeline, RISK_FEATURE_COLS


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    active = settings or get_settings()
    risk_dir = active.artifacts_dir / "risk_model"
    risk_pipe = FailureRiskPipeline.load(risk_dir) if (risk_dir / "risk_meta.json").exists() else None

    application = FastAPI(title="TelcoGuard Predictive Risk & Capacity MLOps", version="0.1.0")
    application.state.risk_pipe = risk_pipe
    application.state.settings = active

    @application.get("/", response_class=HTMLResponse)
    async def ui() -> HTMLResponse:
        idx = STATIC_DIR / "index.html"
        return HTMLResponse(idx.read_text(encoding="utf-8")) if idx.exists() else HTMLResponse("<h1>TelcoGuard MLOps</h1>")

    @application.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "healthy", "risk_model_loaded": application.state.risk_pipe is not None}

    @application.get("/api/v1/mlops/report")
    async def get_eval_report() -> dict[str, Any]:
        rep = PROJECT_ROOT / "reports" / "mlops_training_and_eval_report.json"
        if not rep.exists():
            return {"status": "not_trained"}
        return json.loads(rep.read_text(encoding="utf-8"))

    @application.get("/api/v1/batch/latest")
    async def get_latest_batch() -> dict[str, Any]:
        p = active.artifacts_dir / "latest_batch_predictions.json"
        if not p.exists():
            return {"top_risk_links": []}
        return json.loads(p.read_text(encoding="utf-8"))

    @application.post("/api/v1/risk/predict")
    async def predict_link_risk(payload: dict[str, float]) -> dict[str, Any]:
        pipe: FailureRiskPipeline | None = application.state.risk_pipe
        if pipe is None:
            raise HTTPException(status_code=503, detail="Risk model not trained.")
        missing = [c for c in RISK_FEATURE_COLS if c not in payload]
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
        df = pd.DataFrame([payload])
        prob = float(pipe.predict_proba(df)[0])
        tier = "CRITICAL" if prob >= 0.55 else ("ELEVATED" if prob >= 0.25 else "LOW")
        return {"calibrated_failure_prob_24h": round(prob, 4), "risk_tier": tier}

    return application


app = create_app()
