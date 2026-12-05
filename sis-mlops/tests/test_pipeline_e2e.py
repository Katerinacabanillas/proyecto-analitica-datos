"""Pruebas de extremo a extremo: pipeline completo, predicción, monitoreo, API y CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from sis_mlops.api.main import create_app
from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.pipelines.inference_pipeline import build_inference_pipeline
from sis_mlops.pipelines.steps import MonitorStep, PipelineContext, TrainStep
from sis_mlops.settings import get_config, get_hyperparameters, get_settings

from .conftest import make_project

pytestmark = pytest.mark.integration


def test_training_pipeline_produces_artifacts(trained_project: PipelineContext) -> None:
    paths = trained_project.config.paths
    results = trained_project.state["results"]
    assert list(results) == ["ingest", "validate", "eda", "preprocess", "features",
                             "optimize", "train", "evaluate", "register"]  # fmt: skip
    for path in [
        paths.raw / "atenciones_raw.parquet",
        paths.interim / "atenciones_mensual.parquet",
        paths.processed / "features.parquet",
        paths.processed / "feature_engineer.joblib",
        paths.experiments / "best_params.json",
        paths.experiments / "optuna_trials.csv",
        paths.models / "model.joblib",
        paths.models / "model.ubj",
        paths.models / "metadata.json",
        paths.models / "holdout_predictions.parquet",
        paths.models / "registry" / "registry.json",
        paths.models / "registry" / "v0001" / "model.joblib",
        paths.reports / "validation" / "validation_report.json",
        paths.reports / "eda" / "eda_report.md",
        paths.reports / "eda" / "01_tendencia_mensual.png",
        paths.reports / "evaluation" / "evaluation_report.json",
        paths.reports / "evaluation" / "metrics_by_group.csv",
        paths.reports / "evaluation" / "real_vs_predicho.png",
    ]:
        assert path.is_file(), f"Falta {path}"
    assert results["train"]["test_metrics"]["wape"] < 0.25
    assert results["register"]["promoted"] is True
    assert results["train"]["used_optuna_params"] is True


def test_retraining_registers_challenger(trained_project: PipelineContext) -> None:
    from sis_mlops.pipelines.steps import Pipeline, RegisterStep

    result = Pipeline("retrain", [TrainStep(), RegisterStep()]).run(trained_project)["register"]
    registry = trained_project.config.paths.models / "registry"
    assert result["version"] == "v0002"
    assert (registry / "v0001").is_dir() and (registry / "v0002").is_dir()
    # Mismos datos y parámetros: el challenger no mejora y el champion se mantiene.
    assert result["promoted"] is False


def test_predict_recursive_forecast(trained_project: PipelineContext) -> None:
    trained_project.options.update({"horizon": 3})
    result = build_inference_pipeline().run(trained_project)["predict"]
    forecast: pd.DataFrame = trained_project.state["forecast"]
    assert result["horizon"] == 3
    assert forecast[PERIOD_COLUMN].nunique() == 3
    assert forecast["paso"].tolist().count(1) == len(forecast) // 3
    assert "0" not in set(forecast["nivel_eess"]), "El nivel 0 no se publica"
    assert (forecast["prediccion"] >= 0).all()
    assert Path(result["file"]).name == "forecast_202412_h3.csv"


def test_monitoring_report(trained_project: PipelineContext) -> None:
    report = MonitorStep().run(trained_project)
    assert {"data_drift", "performance", "retrain_recommended"} <= set(report)
    assert report["data_drift"]["n_features"] > 0
    path = trained_project.config.paths.reports / "monitoring" / "monitoring_report.json"
    assert path.is_file()


def test_api_endpoints(trained_project: PipelineContext) -> None:
    settings = trained_project.settings.model_copy(update={"api_key": SecretStr("secreta")})
    with TestClient(create_app(trained_project.config, settings)) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["model_loaded"] is True
        assert health["model_version"] == "v0001"

        info = client.get("/model/info").json()
        assert info["primary_metric"] == "wape"
        assert "lag_1" in info["features"]

        response = client.post(
            "/predict", json={"horizon": 2, "filters": {"region": ["Lima"], "nivel_eess": ["I"]}}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["n_rows"] == 2
        assert {p["region"] for p in body["predictions"]} == {"LIMA"}

        assert client.post("/predict", json={"horizon": 99}).status_code == 422
        assert client.post("/predict", json={"filters": {"x": ["1"]}}).status_code == 422
        assert client.post("/model/reload").status_code == 401
        reload = client.post("/model/reload", headers={"X-API-Key": "secreta"})
        assert reload.status_code == 200 and reload.json()["reloaded"] is True


def test_api_without_model_is_degraded(context: PipelineContext) -> None:
    with TestClient(create_app(context.config, context.settings)) as client:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/predict", json={}).status_code == 503


def test_cli_runs_stages_and_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sis_mlops.cli import app

    make_project(tmp_path)
    monkeypatch.setenv("SIS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("SIS_DATA_SOURCE", "local")
    monkeypatch.chdir(tmp_path)
    for accessor in (get_settings, get_config, get_hyperparameters):
        accessor.cache_clear()
    runner = CliRunner()
    try:
        missing = runner.invoke(app, ["validate"])
        assert missing.exit_code == 1  # error de dominio: sin traza
        assert runner.invoke(app, ["ingest"]).exit_code == 0
        assert runner.invoke(app, ["validate"]).exit_code == 0
        info = runner.invoke(app, ["info"])
        assert info.exit_code == 0 and '"data_source": "local"' in info.output
        assert runner.invoke(app, ["models"]).exit_code == 0
    finally:
        for accessor in (get_settings, get_config, get_hyperparameters):
            accessor.cache_clear()
