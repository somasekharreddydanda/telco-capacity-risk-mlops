FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY configs ./configs
COPY sql ./sql
COPY src ./src
COPY pipelines ./pipelines
RUN pip install --upgrade pip && pip install --no-cache-dir . && \
    python -m pipelines.generate_telco_telemetry && \
    python -m pipelines.train_and_register && \
    python -m pipelines.batch_inference
EXPOSE 8002
CMD ["uvicorn", "telco_mlops.api.app:app", "--host", "0.0.0.0", "--port", "8002"]
