"""Pruebas de configuración, datos sintéticos, ingesta, validación y preprocesamiento."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository, build_repository
from sis_mlops.data.preprocessing import PERIOD_COLUMN, Preprocessor, normalize_text
from sis_mlops.data.synthetic import SILVER_COLUMNS
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import ConfigurationError, DataSourceError, DataValidationError
from sis_mlops.settings import AppConfig, EnvSettings, FeaturesConfig, load_config


# =============================================================================
# Configuración
# =============================================================================
def test_config_rejects_unknown_keys(project: Path, settings: EnvSettings) -> None:
    path = project / "config" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["model"]["algoritmo_typo"] = "xgboost"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(root=project, settings=settings)


def test_config_resolves_paths_and_env_override(project: Path) -> None:
    env = EnvSettings(_env_file=None, sis_data_source="minio")  # type: ignore[call-arg]
    config = load_config(root=project, settings=env)
    assert config.paths.raw.is_absolute()
    assert config.paths.raw.is_relative_to(project)
    assert config.data.source == "minio"


def test_features_config_rejects_leakage() -> None:
    with pytest.raises(ValueError, match="fuga"):
        FeaturesConfig(horizon=3, lags=[1, 3, 12])


# =============================================================================
# Datos sintéticos e ingesta
# =============================================================================
def test_normalize_text() -> None:
    assert normalize_text("  Áncash ", "DESCONOCIDO") == "ANCASH"
    assert normalize_text("la  libertad", "DESCONOCIDO") == "LA LIBERTAD"
    assert normalize_text("Cañete", "DESCONOCIDO") == "CAÑETE"
    assert normalize_text("", "DESCONOCIDO") == "DESCONOCIDO"
    assert normalize_text(None, "DESCONOCIDO") == "DESCONOCIDO"


def test_synthetic_data_has_silver_schema(config: AppConfig) -> None:
    files = sorted(config.paths.source.rglob("*.parquet"))
    assert files, "No se generaron archivos"
    frame = pd.read_parquet(files[0])
    assert list(frame.columns) == SILVER_COLUMNS
    assert len(SILVER_COLUMNS) == 21
    assert all(frame[c].dtype == object for c in frame.columns)
    assert list(config.paths.source.rglob("_SUCCESS.json")), "Faltan los _SUCCESS.json"


def test_ingestion_projects_and_aggregates(config: AppConfig, settings: EnvSettings) -> None:
    repository = build_repository(config, settings)
    assert isinstance(repository, LocalParquetRepository)
    data, report = DataIngestor(config, repository).run()
    assert report.rows_output < report.rows_read
    assert report.n_files == len(list(config.paths.source.rglob("*.parquet")))
    assert set(data.columns) == {*config.data.columns.source_columns, "n_registros"}
    assert pd.api.types.is_numeric_dtype(data["atenciones"])
    keys = ["ano", "mes", "region", "nivel_eess"]
    assert not data.duplicated(subset=keys).any()


def test_ingestion_missing_source_raises(config: AppConfig, tmp_path: Path) -> None:
    repository = LocalParquetRepository(tmp_path / "no-existe")
    with pytest.raises(DataSourceError, match=r"python main\.py seed"):
        DataIngestor(config, repository).run()


# =============================================================================
# Validación
# =============================================================================
@pytest.fixture
def raw(config: AppConfig, settings: EnvSettings) -> pd.DataFrame:
    data, _ = DataIngestor(config, build_repository(config, settings)).run()
    return data


def test_validation_passes_on_clean_data(config: AppConfig, raw: pd.DataFrame) -> None:
    report = DataValidator(config).validate(raw)
    assert report.passed, report.failed_checks
    assert report.to_dict()["n_errors"] == 0


def test_validation_fails_on_negative_target(config: AppConfig, raw: pd.DataFrame) -> None:
    raw.loc[raw.index[:5], "atenciones"] = -10
    validator = DataValidator(config)
    report = validator.validate(raw)
    assert not report.passed
    assert "objetivo_no_negativo" in [c.name for c in report.failed_checks]
    with pytest.raises(DataValidationError) as error:
        validator.raise_if_failed(report)
    assert error.value.report["passed"] is False


# =============================================================================
# Preprocesamiento
# =============================================================================
def test_preprocessing_cleans_series(config: AppConfig, raw: pd.DataFrame) -> None:
    monthly, report = Preprocessor(config).run(raw)
    regions = set(monthly["region"])
    assert "ANCASH" in regions and "ÁNCASH" not in regions
    assert report.n_series == 4 * 4  # 4 regiones × 4 niveles
    assert report.dropped_incomplete_period == "2024-12-01"
    assert monthly[PERIOD_COLUMN].max() == pd.Timestamp("2024-11-01")
    assert (monthly["atenciones"] >= 0).all()
    sizes = monthly.groupby(["region", "nivel_eess"]).size()
    assert sizes.nunique() == 1, "Todas las series deben quedar completas"


def test_preprocessing_fills_missing_months(config: AppConfig, raw: pd.DataFrame) -> None:
    # Sin recorte de outliers: el IQR subiría los 0 rellenados hasta el límite inferior.
    config.preprocessing.outliers.method = "none"
    holes = raw[(raw["region"] == "LIMA") & (raw["nivel_eess"] == "II") & (raw["mes"] == "03")]
    monthly, report = Preprocessor(config).run(raw.drop(index=holes.index))
    assert report.filled_missing_months >= len(holes)
    lima = monthly[(monthly["region"] == "LIMA") & (monthly["nivel_eess"] == "II")]
    march = lima[lima[PERIOD_COLUMN].dt.month == 3]
    assert (march["atenciones"] == 0).all()
