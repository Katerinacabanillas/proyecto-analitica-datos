# sis-mlops

Pronóstico de las **atenciones mensuales del Seguro Integral de Salud (SIS, Perú)** por
región y nivel de establecimiento, con **XGBoost Regressor**: desde la capa Silver del data
lake en MinIO hasta una API de predicción, con orquestación, registro de modelos y monitoreo.

| | |
|---|---|
| Tipo | Aprendizaje supervisado · regresión sobre series de tiempo (modelo global) |
| Algoritmo | XGBoost Regressor (alternativo: Random Forest, por configuración) |
| Métrica principal | WAPE, comparada con los baselines *naive* y *seasonal naive* |
| Stack | Python 3.11+ · pandas · XGBoost · Optuna · MLflow · FastAPI · Typer · Pydantic |
| Infraestructura | Docker Compose · MinIO · MLflow · Airflow · DVC · GitHub Actions / GitLab CI |

---

## Contenido

1. [Arquitectura](#1-arquitectura)
2. [Estructura](#2-estructura)
3. [Datos](#3-datos)
4. [Instalación](#4-instalación)
5. [Comandos](#5-comandos)
6. [Metodología](#6-metodología)
7. [API](#7-api)
8. [Despliegue](#8-despliegue)
9. [Calidad](#9-calidad)
10. [Plan por fases](#10-plan-por-fases)

---

## 1. Arquitectura

**Monolito modular** (ADR-001 en [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md)):
un único paquete instalable con módulos separados por responsabilidad. MinIO, MLflow y
Airflow son servicios externos integrados.

```mermaid
flowchart LR
    subgraph MINIO["MinIO · data lake"]
        S["silver/sis/<br/>Parquet particionado"]
    end
    subgraph APP["sis-mlops (monolito modular)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>variables sin fuga"]
        T["training/<br/>split temporal · Strategy · Optuna · métricas"]
        P["persistence/<br/>Joblib + UBJSON · champion/challenger"]
        I["inference/<br/>pronóstico recursivo"]
        M["monitoring/<br/>drift · degradación"]
        A["api/<br/>FastAPI"]
        D --> F --> T --> P --> I --> A
        P --> M
    end
    S -->|"proyección + pre-agregación"| D
    P -.-> MLF["MLflow Registry"]
    A --> U["Usuarios / sistemas"]
    AF["Airflow"] -.->|orquesta la CLI| APP
```

| Patrón | Dónde |
|---|---|
| Pipeline | `Pipeline`, `PipelineStep`, `IngestStep` … `MonitorStep` ([pipelines/steps.py](src/sis_mlops/pipelines/steps.py)) |
| Strategy + Factory | `ModelStrategy` → `XGBoostStrategy`, `RandomForestStrategy`; `ModelFactory` ([training/trainer.py](src/sis_mlops/training/trainer.py)) |
| Repository + Factory | `DataRepository`, `LocalParquetRepository`, `MinioParquetRepository`, `build_repository()` ([data/ingestion.py](src/sis_mlops/data/ingestion.py)) |
| Adapter | `MinioStorage`, `MLflowModelRegistry` |
| Dependency Injection | `PipelineContext(config, hyperparameters, settings, state, options)` |
| Configuration | `AppConfig`, `HyperparametersConfig`, `EnvSettings` ([settings.py](src/sis_mlops/settings.py)) |
| Facade | `ModelRegistryService`, `ModelService` (API) |

Pipelines:

```
training   = ingest → validate → [eda] → preprocess → features → [optimize] → train → evaluate → [register]
inference  = [ingest → validate → preprocess] → predict
monitoring = [ingest → validate → preprocess → features] → monitor (→ retrain si corresponde)
```

Cada etapa lee su entrada de memoria o, si no está, del disco. Si falta, indica qué ejecutar:
`No existe …/atenciones_raw.parquet. Ejecute primero: python main.py ingest`.

## 2. Estructura

```
sis-mlops/
├── airflow/dags/sis_mlops_dags.py     DAGs: entrenamiento, monitoreo, inferencia batch
├── config/
│   ├── config.yaml                    Comportamiento (columnas, features, split, modelo, API…)
│   └── hyperparameters.yaml           Parámetros y espacio de búsqueda por algoritmo
├── datasets/{source,raw,interim,processed}/
├── docker/{mlflow,airflow}.Dockerfile
├── docs/PROMPT_Y_ARQUITECTURA.md
├── experiments/  models/  reports/  logs/
├── notebooks/01_eda_silver_sis.ipynb
├── postman/sis-mlops.postman_collection.json
├── src/sis_mlops/
│   ├── settings.py · cli.py · exceptions.py · logging_config.py
│   ├── data/          minio_client · ingestion · validation · preprocessing · eda · synthetic
│   ├── features/      feature_engineering
│   ├── training/      split · trainer · evaluator · optimization
│   ├── persistence/   joblib_manager · model_registry · mlflow_pyfunc
│   ├── inference/     predictor
│   ├── monitoring/    data_drift · model_performance
│   ├── pipelines/     steps · training_pipeline · inference_pipeline
│   └── api/           main · schemas
├── tests/             conftest · test_data · test_modeling · test_pipeline_e2e
├── check_deploy.sh    Verificación del servidor (solo lectura)
├── docker-compose.yml · Dockerfile · dvc.yaml · main.py · pyproject.toml
└── .gitlab-ci.yml     (GitHub Actions: ../.github/workflows/sis-mlops-deploy.yml)
```

Artefactos:

```
datasets/raw/         atenciones_raw.parquet                        ← ingest
datasets/interim/     atenciones_mensual.parquet                    ← preprocess
datasets/processed/   features.parquet + feature_engineer.joblib    ← features
experiments/          best_params.json · optuna_trials.csv          ← optimize
models/               model.joblib · model.ubj · metadata.json · holdout_predictions.parquet ← train
models/registry/      registry.json · v0001/ · v0002/ …             ← register
reports/<etapa>/      <etapa>_report.json · PNG · CSV               ← cada etapa
logs/sis_mlops.log    rotativo (10 MB × 5)
```

## 3. Datos

Capa Silver en MinIO: bucket `analitica-datos`, prefijo `silver/sis/anio=YYYY/semestre=S/…/*.parquet`.

- ~755 Parquet de ~100 000 filas (~75 M filas, ~900 MB, 2017–2025). Los `_SUCCESS.json` se ignoran.
- 21 columnas, **todas de texto**: `ano`, `mes` (`"04"`), `region`, `provincia`, `ubigeo_distrito`,
  `distrito`, `cod_unidad_ejecutora`, `desc_unidad_ejecutora`, `cod_ipress`, `ipress`,
  `nivel_eess` (0, I, II, III), `plan_seguro`, `cod_servicio`, `desc_servicio`, `sexo`,
  `grupo_edad`, `atenciones` y las columnas de linaje `_anio_origen`, `_semestre_origen`,
  `_archivo_origen`, `_archivo_interno`.
- Objetivo: `atenciones`. Granularidad: **región × nivel_eess** (~100 series). El periodo se
  construye con `ano` + `mes`.
- Problemas conocidos: tildes inconsistentes (`ÁNCASH`/`ANCASH`), vacíos en provincia/distrito,
  objetivo en texto, último mes incompleto.

**Ingesta escalable**: de cada archivo se leen solo 5 columnas y se agrega por mes antes de
concatenar (75 M filas → ~82 mil). **Sin MinIO**: `python main.py seed` genera datos
sintéticos con el mismo esquema y los mismos problemas en `datasets/source/`.

## 4. Instalación

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                # extras opcionales: notebooks, dvc
cp .env.example .env                   # completar credenciales si se usa MinIO
pre-commit install
```

> **macOS**: XGBoost necesita OpenMP. Instálelo con `brew install libomp`. Sin él, la
> importación de `xgboost` falla con `Library not loaded: libomp.dylib`.

## 5. Comandos

```bash
python main.py seed                      # datos sintéticos (esquema Silver)
python main.py ingest                    # MinIO o local, con proyección y pre-agregación
python main.py validate                  # reglas de calidad (falla si no se cumplen)
python main.py eda                       # reports/eda: JSON, Markdown y PNG
python main.py preprocess                # serie mensual limpia
python main.py features                  # variables sin fuga
python main.py optimize --n-trials 30    # Optuna + CV de ventana expansiva
python main.py train                     # split temporal, early stopping, refit
python main.py evaluate                  # métricas, baselines, métricas por grupo, gráficos
python main.py register                  # champion/challenger (local + MLflow)
python main.py models                    # versiones del registro
python main.py promote 2                 # promoción manual de v0002
python main.py predict --horizon 3       # pronóstico recursivo → reports/predictions/
python main.py monitor --retrain         # drift + degradación → reentrenamiento
python main.py pipeline --eda --optimize # todo el entrenamiento
python main.py serve                     # API en api.host:api.port
python main.py info                      # configuración efectiva (sin secretos)
```

También está disponible como `sis-mlops <comando>` tras la instalación. Con DVC:
`dvc repro` ejecuta solo las etapas cuyas dependencias o parámetros cambiaron.

## 6. Metodología

| Práctica | Implementación |
|---|---|
| Sin fuga de información | Para el periodo *t* solo se usan datos hasta *t − horizonte*; validado en `FeaturesConfig` y en pruebas |
| Variables | Lags 1, 2, 3, 6, 12; medias y desvíos móviles 3, 6, 12; EWM; media expansiva; momentum; mes/año y seno/coseno; región y nivel como categóricas nativas |
| Modelo global | Un XGBoost para las ~100 series |
| Partición temporal | train → validación (early stopping, 6 meses) → test (6 meses). Nunca aleatoria |
| Optimización | Optuna TPE + MedianPruner, CV de ventana expansiva sin tocar el test |
| Reentrenamiento final | Con todo el histórico y el número óptimo de árboles |
| Evaluación | MAE, RMSE, MAPE, sMAPE, **WAPE**, R², contra *naive* y *seasonal naive*; métricas por serie |
| Persistencia | `model.joblib` (modelo + `FeatureEngineer` + historia + metadatos), `model.ubj`, `metadata.json` |
| Gobierno | Se promueve solo si el WAPE mejora (`evaluation.promotion_tolerance`) |
| Pronóstico | Recursivo multi-mes; predicciones ≥ 0 |
| Entrenar ≠ publicar | El nivel 0 se entrena pero no se publica (`inference.exclude_values`) |
| Monitoreo | PSI > 0,2 **y** KS p < 0,05 por variable; drift si > 30 % de variables; degradación > 15 % |

**Por qué WAPE**: el MAPE global de la fuente real llegó a 54 % por 15 series ínfimas de
nivel 0; el WAPE pondera por volumen y no se dispara con valores cercanos a 0.

**Resultados**

| Datos | Test | Modelo (WAPE) | Mejor baseline (WAPE) | Mejora | R² |
|---|---|---:|---:|---:|---:|
| Reales (referencia de sis-mlops) | jul–dic 2025 | 4,85 % | 6,44 % | ~25 % | 0,991 |
| Sintéticos (`seed`, esta versión) | jun–nov 2025 | 4,47 % | 5,58 % (*seasonal naive*) | ~20 % | 0,996 |

Los resultados sintéticos solo verifican que el pipeline funciona; las cifras de negocio son
las de datos reales.

## 7. API

| Método | Ruta | Descripción | Protección |
|---|---|---|---|
| GET | `/health` | Estado y versión del modelo cargado | — |
| GET | `/model/info` | Algoritmo, métricas, variables, series | — |
| POST | `/predict` | Pronóstico recursivo con filtros opcionales | — |
| POST | `/model/reload` | Recarga el champion sin reiniciar | `X-API-Key` si `API_KEY` está definida |

```bash
curl -X POST http://127.0.0.1:8010/predict -H 'Content-Type: application/json' \
     -d '{"horizon": 3, "filters": {"region": ["LIMA", "CUSCO"], "nivel_eess": ["I"]}}'
```

Documentación interactiva en `/docs`. Colección de Postman: [postman/sis-mlops.postman_collection.json](postman/sis-mlops.postman_collection.json)
(variables `base_url` y `api_key`).

## 8. Despliegue

Servidor: Ubuntu 24.04, proyecto en `/u01/sis-mlops` (o `/u01/<repo>/sis-mlops`). MinIO ya
corre como servicio systemd del host; los contenedores lo alcanzan por `host.docker.internal`.

```mermaid
flowchart TB
    subgraph HOST["Servidor · Ubuntu 24.04 · /u01"]
        MINIO["MinIO (systemd) :9000 / :9001"]
        KONG["Kong API Gateway :8000"]
        subgraph DOCKER["Docker Compose · sis-mlops"]
            API["sis-mlops-api · 127.0.0.1:8010"]
            TR["sis-mlops-trainer (job)"]
            MLF["sis-mlops-mlflow · 127.0.0.1:5000"]
            AF["sis-mlops-airflow (perfil) · 127.0.0.1:8080"]
        end
    end
    TR -->|host.docker.internal:9000| MINIO
    MLF -->|artefactos S3| MINIO
    AF -->|ejecuta la CLI| TR
    KONG -.->|HTTPS| API
```

Primer despliegue:

```bash
cd /u01 && git clone <repo> && cd sis-mlops
cp .env.example .env && chmod 600 .env        # SIS_DATA_SOURCE=minio, MINIO_ENDPOINT=host.docker.internal:9000, API_KEY
sudo chown -R 1000:1000 datasets models reports experiments logs
ss -tlnp                                      # verificar puertos libres (Kong usa 8000)
docker compose build
./check_deploy.sh                             # solo lee: archivos, .env, permisos, Docker, MinIO
docker compose up -d api mlflow
docker compose --profile jobs run --rm trainer pipeline --eda --optimize
docker compose exec -T api curl -fsS -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: <clave>"
docker compose --profile airflow up -d airflow   # opcional
```

Red y seguridad:

- MinIO debe escuchar en `0.0.0.0:9000`; `ufw allow from 172.16.0.0/12 to any port 9000`.
- API, MLflow y Airflow solo en `127.0.0.1`. Acceso por túnel: `ssh -L 8010:127.0.0.1:8010 usuario@servidor`.
- Publicación externa por Kong o proxy inverso con HTTPS y `API_KEY`.
- Desplegar por Git, no copiando carpetas (evita `.venv` y cachés de Windows).
- Respaldar `models/` antes del primer entrenamiento en un entorno nuevo.

**CI/CD**

- GitHub Actions ([../.github/workflows/sis-mlops-deploy.yml](../.github/workflows/sis-mlops-deploy.yml)):
  ruff → mypy → pytest → despliegue SSH en `main` con healthcheck dentro del contenedor.
  `workflow_dispatch` con entradas `entrenar` y `optimizar`. Secrets: `VPS_HOST`, `VPS_USER`,
  `VPS_SSH_KEY`, `VPS_PORT`; variable `VPS_REPO_PATH`.
- GitLab CI ([.gitlab-ci.yml](.gitlab-ci.yml)): lint → test → build (Container Registry) → deploy manual.

**Airflow** ([airflow/dags/sis_mlops_dags.py](airflow/dags/sis_mlops_dags.py)): entrenamiento
mensual (día 5, 03:00, tras la carga a Silver), monitoreo semanal con reentrenamiento
condicional e inferencia batch mensual. Zona horaria `America/Lima`.

## 9. Calidad

```bash
ruff check src tests main.py && ruff format --check src tests main.py
mypy
pytest --cov                 # 31 pruebas (unitarias + extremo a extremo), cobertura 87 %
pytest -m "not integration"  # solo unitarias
```

Las pruebas usan una configuración aislada en `tmp_path` (MLflow y MinIO desactivados,
hiperparámetros livianos) y datos del generador sintético.

## 10. Plan por fases

| Fase | Contenido | Estado |
|---|---|---|
| 1 | Estructura, configuración tipada, logging, excepciones | Hecho |
| 2 | Ingesta escalable, validación, EDA, preprocesamiento, datos sintéticos | Hecho |
| 3 | Variables, split temporal, XGBoost/RF, Optuna, evaluación contra baselines | Hecho |
| 4 | Persistencia, registro champion/challenger, MLflow | Hecho |
| 5 | Pronóstico recursivo, API, monitoreo | Hecho |
| 6 | Docker, Compose, DVC, Airflow, CI/CD, `check_deploy.sh`, Postman | Hecho |
| 7 | Primer entrenamiento con la capa Silver real en el servidor | Pendiente |
| 8 | Publicación por Kong con HTTPS; alertas del monitoreo | Pendiente |
