"""CLI única del proyecto: ``python main.py <comando>``.

Cada comando ejecuta una etapa (leyendo de disco lo que produjo la anterior) o un pipeline
completo. Los errores de dominio (``SisMlopsError``) terminan con código 1 y un mensaje
claro, sin traza.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

import typer

from sis_mlops import __version__
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)
from sis_mlops.settings import get_config, get_hyperparameters, get_settings

app = typer.Typer(
    name="sis-mlops",
    help="Pronóstico de atenciones mensuales del SIS: ingesta → entrenamiento → API.",
    no_args_is_help=True,
    add_completion=False,
)
logger = get_logger("sis_mlops.cli")

F = TypeVar("F", bound=Callable[..., Any])


def _context(**options: Any) -> PipelineContext:
    settings = get_settings()
    config = get_config()
    setup_logging(config.paths.logs, settings.log_level)
    return PipelineContext(config, get_hyperparameters(), settings, options=options)


def handle_errors(func: F) -> F:
    """Convierte ``SisMlopsError`` en un mensaje y código de salida 1."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except SisMlopsError as exc:
            logger.error("%s", exc)
            raise typer.Exit(code=1) from exc

    return wrapper  # type: ignore[return-value]


def _run(step: PipelineStep, **options: Any) -> dict[str, Any]:
    return Pipeline(step.name, [step]).run(_context(**options))


def _echo(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


# =============================================================================
# Datos
# =============================================================================
@app.command()
@handle_errors
def seed(
    start_year: int = typer.Option(2019, help="Primer año"),
    end_year: int = typer.Option(2025, help="Último año"),
    end_month: int = typer.Option(12, min=1, max=12, help="Último mes del último año"),
    rows: int = typer.Option(6, help="Filas de detalle por serie y mes"),
    output: Path | None = typer.Option(None, help="Carpeta destino (por defecto paths.source)"),
    seed_value: int = typer.Option(42, "--seed", help="Semilla aleatoria"),
) -> None:
    """Genera datos sintéticos con el esquema de la capa Silver."""
    from sis_mlops.data.synthetic import SyntheticDataGenerator

    ctx = _context()
    target = output or ctx.config.paths.source
    generator = SyntheticDataGenerator(
        start_year=start_year, end_year=end_year, end_month=end_month,
        rows_per_series_month=rows, seed=seed_value,
    )  # fmt: skip
    _echo(generator.write(target))


@app.command()
@handle_errors
def ingest() -> None:
    """Lee la capa Silver (MinIO o local) con proyección y pre-agregación."""
    _run(IngestStep())


@app.command()
@handle_errors
def validate() -> None:
    """Valida la calidad de los datos ingeridos (falla si no se cumplen las reglas)."""
    _run(ValidateStep())


@app.command()
@handle_errors
def eda() -> None:
    """Genera el EDA: resumen JSON, reporte Markdown y gráficos."""
    _run(EdaStep())


@app.command()
@handle_errors
def preprocess() -> None:
    """Normaliza, limpia y completa la serie mensual."""
    _run(PreprocessStep())


@app.command()
@handle_errors
def features() -> None:
    """Calcula las variables (sin fuga de información)."""
    _run(FeaturesStep())


# =============================================================================
# Modelo
# =============================================================================
@app.command()
@handle_errors
def optimize(
    n_trials: int | None = typer.Option(None, help="Número de trials de Optuna"),
    timeout: int | None = typer.Option(None, help="Tiempo máximo en segundos"),
) -> None:
    """Busca hiperparámetros con Optuna y validación cruzada de ventana expansiva."""
    _echo(_run(OptimizeStep(), n_trials=n_trials, timeout=timeout)["optimize"])


@app.command()
@handle_errors
def train(
    use_best_params: bool = typer.Option(True, help="Usar experiments/best_params.json"),
) -> None:
    """Entrena, evalúa en test y reentrena con todo el histórico."""
    _echo(_run(TrainStep(), use_best_params=use_best_params)["train"])


@app.command()
@handle_errors
def evaluate() -> None:
    """Evalúa el holdout contra los baselines y genera métricas por grupo y gráficos."""
    result = _run(EvaluateStep())["evaluate"]
    _echo({k: result[k] for k in ("metrics", "best_baseline", "improvement_vs_best_baseline")})


@app.command()
@handle_errors
def register() -> None:
    """Registra el modelo (local + MLflow); lo promueve solo si mejora la métrica."""
    _echo(_run(RegisterStep())["register"])


@app.command()
@handle_errors
def models() -> None:
    """Lista las versiones del registro local."""
    from sis_mlops.persistence.model_registry import LocalModelRegistry

    ctx = _context()
    registry = LocalModelRegistry(ctx.config.paths.models / "registry")
    versions = registry.list_versions()
    if not versions:
        typer.echo(
            "El registro está vacío. Ejecute: python main.py train && python main.py register"
        )
        return
    metric = ctx.config.evaluation.primary_metric
    typer.echo(f"{'versión':<9}{'estado':<12}{'algoritmo':<15}{metric:>10}  creado")
    for entry in versions:
        typer.echo(
            f"{entry['version']:<9}{entry['status']:<12}{entry.get('algorithm') or '-':<15}"
            f"{entry['value']:>10.4f}  {entry['created_at'][:19]}"
        )


@app.command()
@handle_errors
def promote(version: str = typer.Argument(..., help="Versión: 2 o v0002")) -> None:
    """Promueve manualmente una versión del registro a champion."""
    from sis_mlops.persistence.model_registry import LocalModelRegistry

    ctx = _context()
    name = LocalModelRegistry(ctx.config.paths.models / "registry").promote(version)
    typer.echo(f"{name} es ahora el champion. Recargue la API: POST /model/reload")


# =============================================================================
# Inferencia y monitoreo
# =============================================================================
@app.command()
@handle_errors
def predict(
    horizon: int | None = typer.Option(None, min=1, help="Meses a pronosticar"),
    history: str = typer.Option("latest", help="latest (preprocesamiento) | model (bundle)"),
    refresh: bool = typer.Option(False, help="Ingerir y preprocesar antes de predecir"),
) -> None:
    """Pronóstico recursivo multi-mes con el champion."""
    from sis_mlops.pipelines.inference_pipeline import build_inference_pipeline

    result = build_inference_pipeline(refresh).run(_context(horizon=horizon, history=history))
    _echo(result["predict"])


@app.command()
@handle_errors
def monitor(
    retrain: bool = typer.Option(False, help="Reentrenar si hay drift o degradación"),
    refresh: bool = typer.Option(False, help="Ingerir y recalcular variables antes"),
) -> None:
    """Detecta drift (PSI + KS) y degradación; opcionalmente reentrena."""
    from sis_mlops.pipelines.inference_pipeline import build_monitoring_pipeline

    report = build_monitoring_pipeline(refresh).run(_context(retrain=retrain))["monitor"]
    _echo({k: report[k] for k in ("retrain_recommended", "retrained", "performance")}
          | {"drift_share": report["data_drift"]["drift_share"]})  # fmt: skip


@app.command()
@handle_errors
def pipeline(
    eda: bool = typer.Option(False, "--eda", help="Incluir EDA"),
    optimize: bool = typer.Option(False, "--optimize", help="Incluir Optuna"),
    register: bool = typer.Option(True, help="Registrar el modelo al final"),
    n_trials: int | None = typer.Option(None, help="Trials de Optuna"),
) -> None:
    """Pipeline completo de entrenamiento."""
    from sis_mlops.pipelines.training_pipeline import build_training_pipeline

    results = build_training_pipeline(eda=eda, optimize=optimize, register=register).run(
        _context(n_trials=n_trials)
    )
    summary: dict[str, Any] = {"test_metrics": results["train"]["test_metrics"]}
    summary["improvement_vs_best_baseline"] = results["evaluate"]["improvement_vs_best_baseline"]
    if "register" in results:
        summary["registry"] = results["register"]
    _echo(summary)


@app.command()
@handle_errors
def serve(
    host: str | None = typer.Option(None, help="Interfaz (por defecto api.host)"),
    port: int | None = typer.Option(None, help="Puerto (por defecto api.port)"),
    reload: bool = typer.Option(False, help="Recarga automática (desarrollo)"),
) -> None:
    """Levanta la API FastAPI con uvicorn."""
    import uvicorn

    ctx = _context()
    uvicorn.run(
        "sis_mlops.api.main:create_app",
        factory=True,
        host=host or ctx.config.api.host,
        port=port or ctx.config.api.port,
        reload=reload,
        log_level=ctx.settings.log_level.lower(),
    )


@app.command()
@handle_errors
def info() -> None:
    """Muestra la configuración efectiva (sin secretos)."""
    ctx = _context()
    _echo(
        {
            "version": __version__,
            "environment": ctx.settings.sis_env,
            "data_source": ctx.config.data.source,
            "algorithm": ctx.config.model.algorithm,
            "primary_metric": ctx.config.evaluation.primary_metric,
            "minio_endpoint": ctx.settings.minio_endpoint,
            "minio_configured": ctx.settings.minio_configured,
            "mlflow_enabled": ctx.config.mlflow.enabled,
            "mlflow_tracking_uri": ctx.settings.mlflow_tracking_uri,
            "api_key_configured": ctx.settings.api_key is not None,
            "paths": {k: str(v) for k, v in ctx.config.paths.model_dump().items()},
        }
    )


if __name__ == "__main__":
    app()
