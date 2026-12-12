# sis-mlops · Prompt, arquitectura y decisiones

| | |
|---|---|
| Versión del documento | 1.1 · diciembre 2026 · paquete `sis_mlops` 1.0.0 |
| Audiencia | Equipo de analítica e ingeniería que mantiene, despliega o extiende el proyecto |
| Complementa a | [README](../README.md) (uso diario: instalación, comandos, API, despliegue) |

Este documento explica **por qué** el sistema está construido así: el problema, el
algoritmo, los contratos entre etapas, las decisiones de arquitectura (ADR), los
resultados, las limitaciones conocidas y los próximos pasos.

## Índice

1. [Problema y alcance](#1-problema-y-alcance)
2. [Algoritmo](#2-algoritmo)
3. [Arquitectura](#3-arquitectura)
4. [Contratos de datos](#4-contratos-de-datos)
5. [Calidad de datos](#5-calidad-de-datos)
6. [Flujos principales](#6-flujos-principales)
7. [Decisiones de arquitectura (ADR)](#7-decisiones-de-arquitectura-adr)
8. [Errores, configuración y seguridad](#8-errores-configuración-y-seguridad)
9. [Resultados](#9-resultados)
10. [Experimentos descartados](#10-experimentos-descartados)
11. [Limitaciones y riesgos](#11-limitaciones-y-riesgos)
12. [Estado de verificación](#12-estado-de-verificación)
13. [Hoja de ruta](#13-hoja-de-ruta)
14. [Prompt de construcción](#14-prompt-de-construcción)
15. [Glosario](#15-glosario)

---

## 1. Problema y alcance

Pronosticar las **atenciones mensuales del SIS** por **región × nivel de establecimiento**
(~25 regiones × 4 niveles ≈ 100 series) para planificar recursos. El horizonte habitual es
de 1 a 6 meses; la API acepta hasta 12 (`inference.max_horizon`).

| Dentro del alcance | Fuera del alcance (por ahora) |
|---|---|
| Pronóstico puntual mensual por región y nivel | Intervalos de predicción |
| Lectura de la capa Silver (MinIO) o local | Escritura de resultados en la capa Gold |
| Entrenamiento, registro, API y monitoreo en un servidor | Alta disponibilidad, varios servidores |
| Datos sintéticos para desarrollo y CI | Desagregación por IPRESS, servicio o grupo de edad |

## 2. Algoritmo

**XGBoost Regressor como modelo global**: un solo modelo aprende de todas las series a la
vez; la región y el nivel entran como variables categóricas nativas (`enable_categorical`).

| Alternativa | Por qué no se eligió |
|---|---|
| Un modelo por serie | Pocos datos por modelo (~80 meses) y 100 modelos que operar |
| ARIMA / ETS por serie | Ajuste manual por serie; no combina variables de distinto tipo |
| Random Forest | Se conserva como estrategia alternativa (`model.algorithm: random_forest`); sin early stopping |

El pronóstico multi-mes es **recursivo**: la predicción de *t + 1* se usa como dato para
calcular los lags de *t + 2* (ADR-008).

### Variables (horizonte = 1)

| Grupo | Variables | Cálculo |
|---|---|---|
| Rezagos | `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12` | Valor de la serie en *t − k* |
| Ventanas móviles | `roll_mean_{3,6,12}`, `roll_std_{3,6,12}` | Sobre la serie desplazada un mes |
| Suavizados | `ewm`, `expanding_mean`, `momentum` | EWM con α = 0,3; media histórica; lag_1 / roll_mean_3 − 1 |
| Calendario | `month`, `year`, `month_sin`, `month_cos` | Estacionalidad cíclica y tendencia |
| Grupos | `region`, `nivel_eess` | Categóricas con las categorías fijadas en el entrenamiento |

Regla anti-fuga: para el periodo *t* solo se usan valores hasta *t − horizonte*. La
configuración rechaza un lag menor que el horizonte (`FeaturesConfig`), y una prueba
verifica `lag_1`, `lag_12`, `roll_mean_3` y `expanding_mean` contra la serie original.
Se descartan los primeros 12 meses de cada serie (calentamiento).

## 3. Arquitectura

### 3.1 Vista lógica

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

### 3.2 Módulos y patrones

| Módulo | Responsabilidad | Patrón y clases |
|---|---|---|
| raíz | Configuración, CLI, logging, excepciones | Configuration: `AppConfig`, `HyperparametersConfig`, `EnvSettings` |
| `data/` | Leer, validar, limpiar, explorar, generar datos sintéticos | Repository + Factory: `DataRepository`, `build_repository()`; Adapter: `MinioStorage` |
| `features/` | Transformador fit/transform persistible | `FeatureEngineer` |
| `training/` | Partición, algoritmos, métricas, Optuna | Strategy + Factory: `ModelStrategy`, `XGBoostStrategy`, `RandomForestStrategy`, `ModelFactory` |
| `persistence/` | Bundle y registro de modelos | Facade: `ModelRegistryService`; Adapter: `MLflowModelRegistry` |
| `inference/` | Cargar el champion y pronosticar | `Predictor` |
| `monitoring/` | Drift y degradación | `DataDriftDetector`, `assess_performance()` |
| `pipelines/` | Etapas y su composición | Pipeline: `Pipeline`, `PipelineStep`; DI: `PipelineContext` |
| `api/` | Servicio REST | Facade: `ModelService` |

### 3.3 Vista de despliegue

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
        VOL[("datasets · models · reports · experiments · logs")]
    end
    TR -->|host.docker.internal:9000| MINIO
    MLF -->|artefactos S3| MINIO
    API --- VOL
    TR --- VOL
    AF -->|ejecuta la CLI| TR
    KONG -.->|HTTPS| API
    CI["GitHub Actions / GitLab CI"] -->|lint · test · deploy SSH| HOST
```

## 4. Contratos de datos

Cada etapa escribe un artefacto con un esquema fijo; la siguiente lo lee de memoria o de disco.

| Etapa | Artefacto | Columnas | Volumen (real · sintético) |
|---|---|---|---|
| Fuente | `silver/sis/anio=YYYY/semestre=S/…/*.parquet` | 21 columnas de texto | ~75 M filas · 50 mil |
| `ingest` | `datasets/raw/atenciones_raw.parquet` | `ano`, `mes`, `region`, `nivel_eess`, `atenciones` (float), `n_registros` | ~82 mil · 10 mil |
| `preprocess` | `datasets/interim/atenciones_mensual.parquet` | `periodo` (fecha, día 1), `region`, `nivel_eess`, `atenciones` | 1 fila por serie y mes |
| `features` | `datasets/processed/features.parquet` | `periodo`, grupos, `atenciones` y las 20 variables | Sin los 12 meses de calentamiento |
| `train` | `models/holdout_predictions.parquet` | `periodo`, grupos, `real`, `prediccion`, `naive`, `seasonal_naive` | Meses de test |
| `predict` | `reports/predictions/forecast_<YYYYMM>_h<H>.csv` | `periodo`, grupos, `prediccion`, `paso` | Series × horizonte |

**Bundle del modelo** (`models/model.joblib`): estrategia entrenada, `FeatureEngineer`
ajustado, historia mensual completa y metadatos. Se acompaña de `model.ubj` (booster nativo)
y `metadata.json`, que es la fuente de verdad de los metadatos (el registro le agrega la
versión `vNNNN` después de copiar el bundle).

## 5. Calidad de datos

Reglas de `validate` ([data/validation.py](../src/sis_mlops/data/validation.py)). Con
`fail_on_error: true`, una regla de severidad *error* detiene el pipeline.

| Regla | Severidad | Criterio (config) |
|---|---|---|
| `columnas_requeridas` | error | Año, mes, grupos y objetivo presentes |
| `filas_minimas` | error | ≥ `min_rows` (100) |
| `proporcion_nulos` | error | ≤ `max_null_ratio` (5 %) por columna |
| `objetivo_numerico` | error | `atenciones` convertible a número |
| `objetivo_no_negativo` | error | Sin negativos (`allow_negative_target: false`) |
| `duplicados` | error | ≤ `max_duplicate_ratio` (1 %) por llave año-mes-grupo |
| `periodos_validos` | error | Año entre 1990 y 2100, mes entre 1 y 12 |
| `cobertura_meses` | error | ≥ `min_months` (30) |
| `continuidad_temporal` | aviso | Meses faltantes en el rango global |

El preprocesamiento corrige, además: tildes y espacios (`ÁNCASH` → `ANCASH`, la Ñ se
conserva), vacíos → `DESCONOCIDO`, último mes incompleto (< 60 % de la mediana de 12 meses),
meses faltantes (→ 0) y picos extremos (IQR × 3 por serie).

## 6. Flujos principales

### 6.1 Entrenamiento

```
ingest → validate → [eda] → preprocess → features → [optimize] → train → evaluate → [register]
```

1. `train` parte en el tiempo: train → validación (6 meses, early stopping) → test (6 meses).
2. Evalúa en test y guarda el holdout con los baselines.
3. Reentrena con todo el histórico usando el número óptimo de árboles (`refit_on_full_data`).
4. `register` copia el modelo a `models/registry/vNNNN/` y lo promueve si mejora el WAPE.

### 6.2 Champion / challenger

```mermaid
stateDiagram-v2
    [*] --> challenger: register
    challenger --> champion: WAPE mejora (o no hay champion)
    challenger --> challenger: WAPE no mejora
    champion --> archived: otro modelo es promovido
    archived --> champion: promote N (manual)
```

Regla: se promueve si `WAPE_nuevo < WAPE_champion × (1 − promotion_tolerance)`. La API no
cambia de modelo sola: hay que llamar a `POST /model/reload`.

### 6.3 Pronóstico (`POST /predict`)

```mermaid
sequenceDiagram
    participant C as Cliente
    participant A as API (ModelService)
    participant P as Predictor
    participant F as FeatureEngineer
    participant M as XGBoost
    C->>A: POST /predict {horizon: 3, filters}
    A->>P: forecast(3, filters)
    loop paso = 1..3
        P->>F: historia + fila vacía del mes siguiente
        F-->>P: variables del mes siguiente
        P->>M: predict
        M-->>P: predicción (≥ 0)
        P->>P: agrega la predicción a la historia
    end
    P-->>A: excluye nivel 0, aplica filtros
    A-->>C: predicciones + totales por mes
```

### 6.4 Monitoreo

`monitor` compara los últimos 6 meses de variables (ventana actual) con el resto
(referencia) y evalúa el champion en la ventana actual:

- **Drift por variable**: PSI > 0,2 **y** p-valor KS < 0,05 (sin calendario ni categóricas).
- **Drift del dataset**: más del 30 % de las variables con drift.
- **Degradación**: WAPE actual empeora más del 15 % respecto del WAPE de test.
- Con `--retrain`, cualquiera de las dos condiciones dispara train → evaluate → register.

## 7. Decisiones de arquitectura (ADR)

### ADR-001: Monolito modular
- Contexto: equipo pequeño, un servidor, un único dominio de predicción.
- Decisión: un paquete Python instalable con módulos por responsabilidad.
- Alternativas descartadas: microservicios (ingesta, entrenamiento y API por separado):
  costo operativo sin beneficio a este volumen.
- Consecuencias: un solo despliegue y una sola imagen; los límites entre módulos permiten
  separar servicios después sin reescribir.

### ADR-002: Ingesta con proyección y pre-agregación
- Contexto: ~75 M filas de texto no caben cómodamente en pandas.
- Decisión: leer 5 columnas por archivo y agregar por mes y grupo antes de concatenar.
- Alternativas descartadas: Spark/Dask (infraestructura extra); leer todo y agregar (memoria).
- Consecuencias: ~82 mil filas en memoria. Si se agregan grupos (servicio, edad), la
  reducción es menor y hay que medir de nuevo.

### ADR-003: Registro local como fuente de verdad, MLflow como espejo
- Contexto: la API debe arrancar aunque MLflow no esté disponible.
- Decisión: `models/registry/registry.json` decide el champion; MLflow recibe la corrida, el
  modelo `pyfunc` y el alias `champion` (`mlflow.required: false`).
- Alternativas descartadas: depender solo de MLflow (punto único de falla para la API).
- Consecuencias: dos registros que mantener coherentes; solo `ModelRegistryService` escribe
  en ambos.

### ADR-004: Historia dentro del bundle
- Contexto: el pronóstico recursivo necesita los últimos meses observados.
- Decisión: el bundle guarda la serie mensual del entrenamiento; `predict` usa el
  preprocesamiento más reciente si existe (`--history latest`).
- Consecuencias: la API no necesita acceso a los datos; el bundle pesa unos pocos MB.

### ADR-005: Drift con PSI **y** KS
- Contexto: con miles de filas, KS declara significativas diferencias mínimas. En la primera
  corrida, el 89 % de las variables "derivaba" con PSI < 0,1.
- Decisión: una variable deriva solo si PSI > 0,2 y p-valor KS < 0,05. Las variables de
  calendario se excluyen (cambian por construcción).
- Consecuencias: menos falsas alarmas; el reentrenamiento se dispara por cambios reales.

### ADR-006: Partición temporal con reentrenamiento final
- Contexto: una partición aleatoria filtra el futuro al entrenamiento.
- Decisión: train → validación → test en orden cronológico; early stopping en validación;
  luego reentrenar con todo el histórico y `best_iteration + 1` árboles.
- Alternativas descartadas: publicar el modelo sin reentrenar (perdería los 12 meses más
  recientes, los más informativos).
- Consecuencias: el modelo publicado no se evalúa directamente; su métrica de referencia es
  la del modelo de test, entrenado con el mismo procedimiento.

### ADR-007: WAPE como métrica principal
- Contexto: el MAPE global de los datos reales llegó a 54 % por 15 series ínfimas de nivel 0.
- Decisión: WAPE = Σ|y − ŷ| / Σ|y|, que pondera por volumen; MAE, RMSE, MAPE, sMAPE y R²
  se reportan como apoyo.
- Consecuencias: el error se lee como "porcentaje del volumen total"; las series pequeñas
  se revisan en `metrics_by_group.csv`.

### ADR-008: Pronóstico recursivo
- Contexto: se necesitan horizontes de 1 a 12 meses.
- Decisión: un modelo de un paso aplicado recursivamente.
- Alternativas descartadas: un modelo por horizonte (estrategia directa): 12 modelos que
  entrenar, registrar y monitorear.
- Consecuencias: el error se acumula con el horizonte; ver limitación L2.

### ADR-009: Airflow en un entorno virtual aparte
- Contexto: Airflow 2.x exige SQLAlchemy 1.4 y MLflow 2.x usa SQLAlchemy 2.0.
- Decisión: la imagen de Airflow instala el proyecto en `/opt/sis-venv`; los DAG lo invocan
  con `SIS_PYTHON`. Airflow solo orquesta la CLI.
- Consecuencias: dos entornos en la misma imagen; la lógica nunca vive en los DAG.

## 8. Errores, configuración y seguridad

**Excepciones de dominio** ([exceptions.py](../src/sis_mlops/exceptions.py)): la CLI captura
`SisMlopsError`, registra el mensaje y termina con código 1, sin traza.

```
SisMlopsError
├── ConfigurationError     YAML o .env inválidos
├── DataSourceError        MinIO o carpeta local inaccesibles
├── DataValidationError    reglas de calidad incumplidas (lleva el reporte)
├── ModelNotFoundError     no hay modelo o versión
└── PipelineError          error inesperado en una etapa (lleva etapa y causa)
```

**Configuración**: el comportamiento está en `config/config.yaml` y
`config/hyperparameters.yaml`, validados con Pydantic (`extra="forbid"`: una clave mal
escrita falla al cargar). Los secretos solo en `.env`, como `SecretStr`. `SIS_DATA_SOURCE`
reemplaza `data.source` sin editar el YAML.

**Seguridad**

| Medida | Dónde |
|---|---|
| Puertos de API, MLflow y Airflow solo en `127.0.0.1` | `docker-compose.yml` |
| `X-API-Key` para `POST /model/reload` (comparación en tiempo constante) | `api/main.py` |
| Contenedores con usuario no root (UID 1000) | `Dockerfile` |
| `.env` fuera de Git y de la imagen | `.gitignore`, `.dockerignore` |
| Detección de llaves privadas antes del commit | `.pre-commit-config.yaml` |
| Verificación de permisos de `.env` y del servidor | `check_deploy.sh` |

Pendiente: `/predict` y `/model/info` no exigen API key; antes de publicar por Kong, la
autenticación debe hacerse en el gateway.

## 9. Resultados

| Datos | Test | XGBoost WAPE | Mejor baseline | Mejora | R² |
|---|---|---:|---:|---:|---:|
| Reales (referencia de sis-mlops) | jul–dic 2025 | 4,85 % | 6,44 % | ~25 % | 0,991 |
| Sintéticos (parámetros por defecto) | jun–nov 2025 | 4,47 % | 5,58 % | 19,9 % | 0,996 |
| Sintéticos (Optuna, 20 trials) | jun–nov 2025 | 4,58 % | 5,58 % | 17,9 % | 0,996 |

Los resultados sintéticos solo verifican que el pipeline funciona. En ellos, Optuna no
mejoró el test: el óptimo de la validación cruzada no siempre se traslada a 6 meses de test.
Por eso la promoción depende del WAPE en test: un modelo optimizado que no mejora no
reemplaza al champion.

## 10. Experimentos descartados

| Experimento | Resultado | Decisión |
|---|---|---|
| `log1p` del objetivo | WAPE empeora de 4,8 % a 8,8 % (datos reales) | Opción `model.target_transform`, en `none` |
| Excluir `nivel_eess = 0` del entrenamiento | Empeoran los niveles I, II y III | Se entrena y se excluye solo de la salida (`inference.exclude_values`) |
| Drift con PSI **o** KS | 89 % de variables con "drift" sin cambio real | Se exigen ambos (ADR-005) |

## 11. Limitaciones y riesgos

| # | Limitación | Impacto | Mitigación actual / propuesta |
|---|---|---|---|
| L1 | Con `refit_on_full_data`, la ventana de monitoreo ya fue vista en el entrenamiento | La degradación medida justo después de entrenar es optimista | Interpretar el monitoreo con meses posteriores al entrenamiento; propuesta: monitorear solo periodos posteriores a `data_period.end` |
| L2 | El error del pronóstico recursivo crece con el horizonte | Horizontes largos menos confiables | Medir el WAPE por paso en un backtest; evaluar estrategia directa para > 6 meses |
| L3 | En Optuna, el early stopping usa el mismo fold que se puntúa | Puntaje de CV levemente optimista | La promoción se decide con el test, no con la CV |
| L4 | Una región o nivel nuevo no existe en las categorías del entrenamiento | La categoría se trata como faltante hasta reentrenar | El reentrenamiento mensual la incorpora |
| L5 | Sin intervalos de predicción | No se comunica la incertidumbre | Propuesta: regresión cuantílica o conformal |
| L6 | Un solo servidor | Punto único de falla | Respaldo de `models/` y del volumen de MLflow |

## 12. Estado de verificación

| Componente | Estado | Evidencia |
|---|---|---|
| Paquete, CLI y pipeline completo | Verificado | `python main.py pipeline --eda --optimize` con datos sintéticos (41 s) |
| Pruebas | Verificado | 31 pruebas en verde, cobertura 87 %; ruff y mypy sin errores |
| API | Verificado | uvicorn + curl en los 4 endpoints, incluido el 401 sin API key |
| MLflow local | Verificado | Corrida y modelo registrados con backend SQLite |
| Notebook de EDA | Verificado | Todas las celdas ejecutadas sin errores |
| Imágenes Docker y Compose | No verificado | Pendiente `docker compose build` en el servidor |
| Airflow | Parcial | El DAG compila; no se ejecutó en un Airflow real |
| CI/CD | Parcial | Workflows válidos como YAML; el despliegue requiere los secrets `VPS_*` |
| Datos reales (MinIO) | No verificado | Pendiente el primer entrenamiento en el servidor |

## 13. Hoja de ruta

| Prioridad | Tarea | Motivo |
|---|---|---|
| 1 | Construir imágenes y ejecutar `check_deploy.sh` en el servidor | Cierra los pendientes de la sección 12 |
| 2 | Primer entrenamiento con la capa Silver real y comparar con la referencia (4,85 %) | Validar el pipeline con datos de negocio |
| 3 | Backtest con WAPE por paso del horizonte | Cuantificar L2 |
| 4 | Monitoreo solo sobre meses posteriores al entrenamiento | Resolver L1 |
| 5 | Publicación por Kong con HTTPS y autenticación | Exponer la API de forma segura |
| 6 | Intervalos de predicción | Resolver L5 |
| 7 | Escribir los pronósticos en la capa Gold | Consumo por tableros |

## 14. Prompt de construcción

Prompt con el que se generó el proyecto. La versión parametrizable, con estándares y
checklist, está en [PLANTILLA_NUEVO_PROYECTO_MLOPS.md](../../PLANTILLA_NUEVO_PROYECTO_MLOPS.md).

````markdown
# Rol
Actúa como ingeniero de MLOps senior. Construye un proyecto Python completo, listo para
producción, aplicando las mejores prácticas de arquitectura y desarrollo.

# Objetivo
Proyecto `sis-mlops`: pronosticar las atenciones mensuales del Seguro Integral de Salud
(SIS, Perú) con aprendizaje supervisado (XGBoost Regressor), desde la capa Silver de un
data lake en MinIO hasta una API de predicción, con orquestación y monitoreo.

# Datos (capa Silver, MinIO)
- Bucket `analitica-datos`, prefijo `silver/sis/anio=YYYY/semestre=.../*.parquet`.
- 755 Parquet de ~100.000 filas (~75 M filas, ~900 MB, 2017–2025). Hay `_SUCCESS.json`
  que deben ignorarse.
- 21 columnas, TODAS de tipo string (ano, mes, region, …, atenciones y linaje).
- No hay columna de fecha: el periodo se construye con ano + mes.
- Valores con tildes inconsistentes (ÁNCASH/ANCASH) y vacíos en provincia/distrito.

# Requisitos funcionales
1. Ingesta escalable (proyección + pre-agregación), fuente intercambiable MinIO/local.
2. Validación de calidad con reporte JSON.
3. EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG.
4. Preprocesamiento: texto y tildes, inválidos, meses vacíos con 0, último mes incompleto,
   outliers (IQR) por serie.
5. Features sin fuga de información.
6. Modelo global XGBoost, partición temporal, early stopping, reentrenamiento final.
7. Optuna con validación cruzada de ventana expansiva.
8. MAE, RMSE, MAPE, sMAPE, WAPE (principal) y R² contra naive y seasonal naive.
9. Persistencia Joblib (bundle) + UBJSON.
10. Registro champion/challenger (local + MLflow).
11. Pronóstico recursivo multi-mes y API FastAPI con API key opcional.
12. Monitoreo: drift (PSI + KS) y degradación → reentrenamiento.
13. Datos sintéticos con el mismo esquema Silver.

# Arquitectura, infraestructura y entregables
Monolito modular con src layout; patrones Pipeline, Strategy, Factory, Repository, Adapter,
DI y Configuration; CLI única; ruff, mypy, pytest; Docker multi-stage no root; Compose con
MinIO del host por host.docker.internal; MLflow, Airflow, DVC; CI/CD con despliegue SSH;
README y este documento. Verificar todo de extremo a extremo antes de entregar.
````

## 15. Glosario

| Término | Significado |
|---|---|
| Capa Silver | Datos limpios y particionados del data lake, previos a la agregación de negocio (Gold) |
| Serie | Atenciones mensuales de una combinación región × nivel |
| Modelo global | Un único modelo entrenado con todas las series |
| Baseline *naive* | Predice el último valor conocido |
| Baseline *seasonal naive* | Predice el valor del mismo mes del año anterior |
| WAPE | Error absoluto total dividido por el volumen total |
| PSI | Índice de estabilidad poblacional: mide cuánto cambió una distribución |
| KS | Prueba de Kolmogorov-Smirnov: indica si dos distribuciones difieren |
| Champion / challenger | Modelo en producción / modelo candidato que compite por reemplazarlo |
| Bundle | Archivo `model.joblib` con modelo, transformador, historia y metadatos |
| Early stopping | Detener el entrenamiento cuando la validación deja de mejorar |
