# TelcoGuard MLOps — Predictive Network Failure-Risk Scoring, LSTM Capacity Forecasting & Drift Monitoring

**How can we forecast capacity and flag failure risk without using future data?**

After generating telemetry, run `python -m pipelines.train_and_register`. Compare `drift_baseline_test` with `drift_simulated_shift` in `reports/mlops_training_and_eval_report.json`. The simulated shift tests whether monitoring responds to a controlled change.

[Read the evaluation code](pipelines/train_and_register.py) · [Explore my other AI projects](https://github.com/somasekharreddydanda)


> End-to-end MLOps platform for leakage-free chronological telemetry feature engineering, calibrated failure-risk scoring (Optuna-tuned XGBoost + Platt scaling), rolling-origin time-series forecasting (PyTorch LSTM vs. Ridge & Seasonal-Naive baselines), MLflow tracking/promotion gates, data-quality contracts, and PSI/KS production drift monitoring.

---

## 1. Real-World Business Problem

Network reliability teams need advance warning before interface and optical hardware degradations trigger customer outages, alongside accurate short-horizon bandwidth forecasts for capacity planning. Naive pipelines frequently suffer from:
1. **Target Leakage:** Random train/test splits or overlapping rolling windows leak future failures into training rows.
2. **Uncalibrated Risk Scores:** Raw boosted tree scores misrepresent true outage probability, causing alert fatigue.
3. **Unmonitored Production Drift:** Capacity growth and thermal shifts degrade accuracy silently without automated data-quality contracts and distribution monitoring.

## 2. Proposed Solution

- **Chronological Feature Store (`sql/bigquery/chronological_features.sql`, `src/telco_mlops/features/store.py`):** BigQuery SQL (CTEs, `LAG` utilization, rolling errors, temperature/optical deltas, strictly forward `1..24h` failure label) executed locally on **DuckDB** with a strict **24-hour embargo gap** between Train, Validation, and Test splits.
- **Calibrated Failure-Risk Scoring (`src/telco_mlops/models/risk_model.py`):** Optuna-tuned **XGBoost Booster** optimizing validation PR-AUC (`aucpr`), calibrated via **Platt scaling**, and evaluated with PR-AUC, ROC-AUC, Brier Score, Expected Calibration Error (ECE), and **Actionable Lead Time**.
- **Capacity Forecasting (`src/telco_mlops/models/forecast_model.py`):** Multi-step 6-hour horizon **PyTorch LSTM** sequence forecaster benchmarked across 3 **rolling-origin backtest folds** against `Seasonal-Naive` and `Ridge-Lag` baselines using MAE, RMSE, sMAPE, and P90 error.
- **Production MLOps Lifecycle (`src/telco_mlops/mlops/monitoring.py`):** Pre-scoring data quality contracts, MLflow experiment tracking & automatic promotion gate checks (`Production` vs `Staging`), scheduled batch inference (`pipelines/batch_inference.py`), **PSI + 2-sample KS drift monitoring**, FastAPI dashboard (`/`), and Vertex AI pipeline blueprint (`infrastructure/vertex_ai_pipeline.yaml`).

---

## 3. System Architecture

```mermaid
flowchart LR
    RAW[Hourly Link Telemetry] --> DQ[Data Quality Contract]
    DQ --> DUCK[(DuckDB / BigQuery SQL Feature Store)]
    DUCK -->|24h Embargo Splits| XGB[Optuna XGBoost + Platt Calibration]
    DUCK -->|Rolling-Origin Folds| LSTM[PyTorch LSTM vs Ridge & Seasonal-Naive]
    XGB --> MLF[(MLflow Tracking & Promotion Gate)]
    LSTM --> MLF
    MLF --> BATCH[Scheduled Batch Inference]
    BATCH --> DRIFT[PSI + KS Drift Monitor & SLO Alerts]
    BATCH --> API[FastAPI + MLOps Dashboard]
```

---

## 4. Quick Start

```bash
pip install -e ".[dev]"

# 1. Generate 45-day hourly carrier telemetry across 12 links (12,960 rows)
python -m pipelines.generate_telco_telemetry

# 2. Run training, 3-fold rolling-origin backtesting, MLflow logging & drift checks
python -m pipelines.train_and_register

# 3. Run scheduled batch scoring & live drift evaluation
python -m pipelines.batch_inference

# 4. Launch FastAPI MLOps Console
uvicorn telco_mlops.api.app:app --host 127.0.0.1 --port 8002
```

---

## 5. Measured Evaluation Results

### 5.1 Failure-Risk Scoring (`pipelines/train_and_register.py`, Chronological Split: 7,608 / 2,244 / 2,244)
- **PR-AUC (Test):** `0.7602` (`positive_rate_test = 0.0642`) | **ROC-AUC (Test):** `0.8719`
- **Probability Calibration Gain:** Uncalibrated Brier `0.04989` -> Calibrated **`0.03296`**; Uncalibrated ECE `0.12961` -> Calibrated **`0.07183`** (`-44.6%` calibration error)
- **Actionable Lead Time (`threshold=0.40`):** `6 / 6` test failure episodes warned in advance (**100% episode recall**), mean **`18.33 hours`** (`median 18.5 hours`) before failure.

### 5.2 Capacity Forecasting — 3-Fold Rolling-Origin Backtest (6h Horizon)

| Model | Mean MAE | Mean RMSE | Mean sMAPE | Mean P90 Abs Error |
| :--- | :---: | :---: | :---: | :---: |
| `seasonal_naive` (24h Baseline) | `3.349` | `4.133` | `6.88%` | `6.805` |
| `pytorch_lstm` | `2.457` | `3.080` | `5.06%` | `5.057` |
| `ridge_lag` | `2.257` | `2.824` | `4.63%` | `4.621` |

*Engineering Note:* Both PyTorch LSTM and Ridge-Lag outperform Seasonal-Naive across every fold (`-26.6%` MAE for LSTM vs. Seasonal-Naive). On smooth diurnal + linear-trend utilization series, closed-form L2 Ridge over 24 lags edges out a lightweight 30-epoch LSTM—highlighting why linear baselines are mandatory in time-series benchmarking.

### 5.3 MLflow Promotion Gates & Drift Monitoring
- **MLflow Promotion:** Risk XGBoost (`PR-AUC >= 0.65`, `ECE <= 0.08`) and PyTorch LSTM (`MAE < Seasonal-Naive MAE`) both passed into `Production` stage (`run_id: 472f29d7280746f08e807ecdf6aef327`).
- **Drift Detection:** Natural utilization growth from train (`49.21%`) to test (`54.72%`) triggers `utilization_pct PSI=0.2007 (WARN)`, while injected +18% utilization / +9°C thermal / error shifts trigger `ALERT` (`error_roll_sum_12h PSI=7.4634`, `pred_risk_prob PSI=4.0728`).

---

## 6. Testing

```bash
pytest -v
```

## 7. License

MIT License — see [LICENSE](LICENSE).
