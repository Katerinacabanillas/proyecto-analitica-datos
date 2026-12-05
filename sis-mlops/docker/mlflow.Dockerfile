# syntax=docker/dockerfile:1.7
# Servidor MLflow: backend SQLite (volumen) y artefactos en MinIO (S3).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# sqlalchemy<2.1: MLflow 2.x no arranca con SQLAlchemy 2.1 (migraciones de alembic).
RUN pip install "mlflow>=2.16,<3" "sqlalchemy>=2.0,<2.1" "boto3>=1.34" \
    && apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 mlflow && useradd --uid 1000 --gid 1000 --create-home mlflow \
    && mkdir -p /mlflow && chown mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow
EXPOSE 5000

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 \
     --backend-store-uri sqlite:////mlflow/mlflow.db \
     --artifacts-destination s3://${MLFLOW_BUCKET:-mlflow}/ \
     --serve-artifacts"]
