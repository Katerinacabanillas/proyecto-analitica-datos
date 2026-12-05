"""Fixtures con un proyecto aislado en ``tmp_path``.

Cada prueba trabaja sobre una copia de la configuración real con rutas temporales, MLflow y
subida a MinIO desactivados, ventanas reducidas e hiperparámetros livianos. Los datos se
generan con el generador sintético (mismo esquema que la capa Silver).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from sis_mlops.data.synthetic import SyntheticDataGenerator
from sis_mlops.logging_config import setup_logging
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import (
    AppConfig,
    EnvSettings,
    HyperparametersConfig,
    load_config,
    load_hyperparameters,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_REGIONS = ["LIMA", "CUSCO", "ÁNCASH", "PUNO"]


def _test_config_dict() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    )
    raw["data"]["source"] = "local"
    raw["data"]["validation"]["min_months"] = 24
    raw["split"] = {"validation_months": 3, "test_months": 3, "cv_folds": 2}
    raw["mlflow"]["enabled"] = False
    raw["artifacts"]["upload_to_minio"] = False
    raw["monitoring"]["current_window_months"] = 3
    return raw


def _test_hyperparameters_dict() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "config" / "hyperparameters.yaml").read_text(encoding="utf-8")
    )
    raw["optimization"] = {"n_trials": 2, "timeout_seconds": 120}
    raw["models"]["xgboost"]["params"]["n_estimators"] = 120
    raw["models"]["xgboost"]["params"]["n_jobs"] = 2
    raw["models"]["random_forest"]["params"].update({"n_estimators": 40, "n_jobs": 2})
    return raw


def make_project(root: Path, with_data: bool = True) -> Path:
    """Crea un proyecto mínimo (config + datos sintéticos) en ``root``."""
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "config.yaml").write_text(
        yaml.safe_dump(_test_config_dict(), allow_unicode=True), encoding="utf-8"
    )
    (root / "config" / "hyperparameters.yaml").write_text(
        yaml.safe_dump(_test_hyperparameters_dict(), allow_unicode=True), encoding="utf-8"
    )
    if with_data:
        SyntheticDataGenerator(
            start_year=2021, end_year=2024, rows_per_series_month=4, regions=TEST_REGIONS, seed=7
        ).write(root / "datasets" / "source")
    return root


@pytest.fixture
def settings() -> EnvSettings:
    return EnvSettings(_env_file=None, sis_env="test", sis_data_source="local")  # type: ignore[call-arg]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return make_project(tmp_path)


@pytest.fixture
def config(project: Path, settings: EnvSettings) -> AppConfig:
    return load_config(root=project, settings=settings)


@pytest.fixture
def hyperparameters(project: Path) -> HyperparametersConfig:
    return load_hyperparameters(root=project)


@pytest.fixture
def context(
    config: AppConfig, hyperparameters: HyperparametersConfig, settings: EnvSettings
) -> PipelineContext:
    setup_logging(None, "WARNING")
    return PipelineContext(config, hyperparameters, settings)


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory: pytest.TempPathFactory) -> PipelineContext:
    """Proyecto con el pipeline completo ya ejecutado (compartido por las pruebas e2e)."""
    from sis_mlops.pipelines.training_pipeline import build_training_pipeline

    setup_logging(None, "WARNING")
    root = make_project(tmp_path_factory.mktemp("sis_project"))
    env = EnvSettings(_env_file=None, sis_env="test", sis_data_source="local")  # type: ignore[call-arg]
    ctx = PipelineContext(
        load_config(root=root, settings=env),
        load_hyperparameters(root=root),
        env,
        options={"n_trials": 2},
    )
    ctx.state["results"] = build_training_pipeline(eda=True, optimize=True).run(ctx)
    return ctx
