# sis-mlops · Prompt, arquitectura y decisiones

Documento técnico del proyecto: algoritmo, decisiones de arquitectura (ADR), diagramas,
resultados y experimentos descartados. El uso diario está en el [README](../README.md).

## 1. Problema

Pronosticar las atenciones mensuales del SIS por **región × nivel de establecimiento**
(~25 regiones × 4 niveles ≈ 100 series) para planificar recursos. El horizonte habitual es
de 1 a 6 meses.

## 2. Algoritmo

**XGBoost Regressor como modelo global**: un solo modelo aprende de todas las series a la
vez; la región y el nivel entran como variables categóricas nativas (`enable_categorical`).

- Comparado con un modelo por serie: más datos por modelo, comparte patrones (estacionalidad,
  caída por COVID-19) y es más fácil de operar.
- Comparado con ARIMA/ETS por serie: maneja 100 series sin ajuste manual y combina
  variables de distintos tipos.
- **Random Forest** queda como estrategia alternativa (`model.algorithm: random_forest`),
  sin early stopping.

El pronóstico multi-mes es **recursivo**: la predicción de *t + 1* se usa como dato para
calcular los lags de *t + 2*.

### Variables (horizonte = 1)

| Grupo | Variables |
|---|---|
| Rezagos | `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12` |
| Ventanas móviles (sobre la serie desplazada) | `roll_mean_{3,6,12}`, `roll_std_{3,6,12}` |
| Suavizados | `ewm` (α = 0,3), `expanding_mean`, `momentum` = lag_1 / roll_mean_3 − 1 |
| Calendario | `month`, `year`, `month_sin`, `month_cos` |
| Grupos | `region`, `nivel_eess` (categóricas con categorías fijadas en el entrenamiento) |

Se descartan los 12 primeros meses de cada serie (calentamiento).

## 3. Prompt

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

El prompt completo y parametrizable está en `PLANTILLA_NUEVO_PROYECTO_MLOPS.md`.

## 4. Decisiones de arquitectura

### ADR-001: Monolito modular
- Contexto: un equipo pequeño, un servidor, un único dominio de predicción.
- Decisión: un paquete Python instalable con módulos por responsabilidad (`data`, `features`,
  `training`, `persistence`, `inference`, `monitoring`, `pipelines`, `api`).
- Alternativas descartadas: microservicios (ingesta, entrenamiento y API por separado):
  costo operativo sin beneficio a este volumen.
- Consecuencias: un solo despliegue y una sola imagen; los límites entre módulos permiten
  separar servicios después sin reescribir.

### ADR-002: Ingesta con proyección y pre-agregación
- Contexto: ~75 M filas de texto no caben cómodamente en pandas.
- Decisión: leer 5 columnas por archivo y agregar por mes y grupo antes de concatenar.
- Alternativas descartadas: Spark/Dask (infraestructura extra); leer todo y agregar
  (memoria).
- Consecuencias: ~82 mil filas en memoria. Si se necesitan más columnas (servicio, edad),
  se agregan en `group_columns` y la reducción es menor.

### ADR-003: Registro local como fuente de verdad, MLflow como espejo
- Contexto: la API debe arrancar aunque MLflow no esté disponible.
- Decisión: `models/registry/registry.json` decide el champion; MLflow recibe la corrida, el
  modelo `pyfunc` y el alias `champion` (`mlflow.required: false`).
- Alternativas descartadas: depender solo de MLflow (punto único de falla para la API).
- Consecuencias: dos registros que hay que mantener coherentes; el servicio de fachada
  (`ModelRegistryService`) es el único que escribe en ambos.

### ADR-004: Historia dentro del bundle
- Contexto: el pronóstico recursivo necesita los últimos meses observados.
- Decisión: el bundle guarda la serie mensual del entrenamiento; `predict` usa el
  preprocesamiento más reciente si existe.
- Consecuencias: la API no necesita acceso a los datos; el bundle crece con el histórico
  (~82 mil filas, unos pocos MB).

### ADR-005: Drift con PSI **y** KS
- Contexto: con miles de filas, KS declara significativas diferencias mínimas. En la primera
  corrida, el 89 % de las variables "derivaba" con PSI < 0,1.
- Decisión: una variable deriva solo si PSI > 0,2 y p-valor KS < 0,05. Las variables de
  calendario se excluyen (cambian por construcción).
- Consecuencias: menos falsas alarmas; el reentrenamiento automático se dispara por cambios
  de magnitud real.

## 5. Resultados

| Datos | Test | XGBoost WAPE | Mejor baseline | Mejora | R² |
|---|---|---:|---:|---:|---:|
| Reales (referencia) | jul–dic 2025 | 4,85 % | 6,44 % | ~25 % | 0,991 |
| Sintéticos (parámetros por defecto) | jun–nov 2025 | 4,47 % | 5,58 % | 19,9 % | 0,996 |
| Sintéticos (Optuna, 20 trials) | jun–nov 2025 | 4,58 % | 5,58 % | 17,9 % | 0,996 |

En los datos sintéticos, Optuna no mejoró el test: el óptimo de la validación cruzada no
siempre se traslada al test con solo 6 meses. Por eso `train` usa `best_params.json` solo
si existe, y la promoción depende del WAPE en test: un modelo optimizado que no mejora no
reemplaza al champion.

## 6. Experimentos descartados

| Experimento | Resultado | Decisión |
|---|---|---|
| `log1p` del objetivo | WAPE empeora de 4,8 % a 8,8 % | Opción `model.target_transform`, en `none` |
| Excluir `nivel_eess = 0` del entrenamiento | Empeoran los niveles I, II y III | Se entrena y se excluye solo de la salida (`inference.exclude_values`) |
| Drift con PSI **o** KS | 89 % de variables con "drift" sin cambio real | Se exigen ambos (ADR-005) |

## 7. Lecciones aplicadas

- El MAPE global alto venía de series ínfimas, no del modelo: revisar métricas por grupo.
- El último mes cargado suele estar incompleto: se descarta si es < 60 % de la mediana.
- MLflow 2.x no arranca con SQLAlchemy 2.1: `sqlalchemy>=2.0,<2.1`. Airflow 2.x exige
  SQLAlchemy 1.4, por eso el proyecto corre en un entorno virtual aparte dentro de su imagen.
- Kong ocupa el puerto 8000: la API se publica en 8010 (`API_PORT`).
- El healthcheck del despliegue se ejecuta dentro del contenedor, no por el puerto del host.
