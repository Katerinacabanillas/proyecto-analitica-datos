"""DAGs de Airflow para sis-mlops.

Airflow solo orquesta: cada tarea llama a la CLI (``python main.py <comando>``); toda la
lógica vive en el paquete. ``SIS_PYTHON`` apunta al entorno virtual del proyecto (separado
del de Airflow por incompatibilidades de SQLAlchemy).

- ``sis_mlops_training``: mensual, día 5 a las 03:00 (tras la carga a Silver).
- ``sis_mlops_monitoring``: semanal, lunes 04:00; reentrena si hay drift o degradación.
- ``sis_mlops_batch_inference``: mensual, día 6 a las 04:00.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("SIS_PROJECT_DIR", "/opt/sis-mlops")
PYTHON = os.environ.get("SIS_PYTHON", "python")


def cli(command: str) -> str:
    return f"cd {PROJECT_DIR} && {PYTHON} main.py {command}"


default_args = {
    "owner": "analitica",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(hours=3),
}

with DAG(
    dag_id="sis_mlops_training",
    description="Entrenamiento mensual: ingesta → validación → features → train → registro",
    schedule="0 3 5 * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "entrenamiento"],
) as training_dag:
    ingest = BashOperator(task_id="ingest", bash_command=cli("ingest"))
    validate = BashOperator(task_id="validate", bash_command=cli("validate"))
    eda = BashOperator(task_id="eda", bash_command=cli("eda"))
    preprocess = BashOperator(task_id="preprocess", bash_command=cli("preprocess"))
    features = BashOperator(task_id="features", bash_command=cli("features"))
    train = BashOperator(task_id="train", bash_command=cli("train"))
    evaluate = BashOperator(task_id="evaluate", bash_command=cli("evaluate"))
    register = BashOperator(task_id="register", bash_command=cli("register"))
    ingest >> validate >> [eda, preprocess]
    preprocess >> features >> train >> evaluate >> register

with DAG(
    dag_id="sis_mlops_monitoring",
    description="Monitoreo semanal de drift y degradación con reentrenamiento condicional",
    schedule="0 4 * * 1",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "monitoreo"],
) as monitoring_dag:
    BashOperator(task_id="monitor", bash_command=cli("monitor --refresh --retrain"))

with DAG(
    dag_id="sis_mlops_batch_inference",
    description="Pronóstico mensual por lotes con el champion",
    schedule="0 4 6 * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "inferencia"],
) as inference_dag:
    BashOperator(task_id="predict", bash_command=cli("predict --refresh --horizon 3"))
