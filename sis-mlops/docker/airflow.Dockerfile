# syntax=docker/dockerfile:1.7
# Airflow para orquestar la CLI de sis-mlops.
# Airflow 2.x exige SQLAlchemy 1.4 y MLflow 2.x usa SQLAlchemy 2.0: por eso el proyecto se
# instala en un entorno virtual aparte (/opt/sis-venv) que los DAG invocan con SIS_PYTHON.
FROM apache/airflow:2.10.5-python3.12

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md /tmp/sis-mlops/
COPY src /tmp/sis-mlops/src
RUN python -m venv /opt/sis-venv \
    && /opt/sis-venv/bin/pip install --no-cache-dir /tmp/sis-mlops \
    && rm -rf /tmp/sis-mlops \
    && chown -R airflow:root /opt/sis-venv

USER airflow
ENV SIS_PYTHON=/opt/sis-venv/bin/python \
    SIS_PROJECT_DIR=/opt/sis-mlops
