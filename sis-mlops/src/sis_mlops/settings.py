"""Configuración tipada (patrón Configuration).

- Comportamiento: ``config/config.yaml`` y ``config/hyperparameters.yaml`` (versionados),
  validados con Pydantic y ``extra="forbid"``.
- Secretos y entorno: ``.env`` mediante ``EnvSettings`` (pydantic-settings). Nunca en código.
- Las variables de entorno tienen prioridad sobre el YAML (p. ej. ``SIS_DATA_SOURCE``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.exceptions import ConfigurationError

DEFAULT_CONFIG_FILE = Path("config") / "config.yaml"
DEFAULT_HYPERPARAMETERS_FILE = Path("config") / "hyperparameters.yaml"
ENV_FILE_NAME = ".env"

MetricName = Literal["mae", "rmse", "mape", "smape", "wape", "r2"]
AlgorithmName = Literal["xgboost", "random_forest"]


class _StrictModel(BaseModel):
    """Base de las secciones del YAML: cualquier clave desconocida es un error."""

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Secciones de config.yaml
# =============================================================================
class ProjectConfig(_StrictModel):
    name: str
    version: str
    random_state: int = 42


class PathsConfig(_StrictModel):
    source: Path
    raw: Path
    interim: Path
    processed: Path
    models: Path
    experiments: Path
    reports: Path
    logs: Path

    def resolve_against(self, root: Path) -> PathsConfig:
        """Devuelve una copia con las rutas relativas convertidas en absolutas."""
        values = {
            name: (value if value.is_absolute() else root / value)
            for name, value in self.model_dump().items()
        }
        return PathsConfig(**values)


class MinioDataConfig(_StrictModel):
    bucket: str
    prefix: str


class LocalDataConfig(_StrictModel):
    pattern: str = "**/*.parquet"


class ColumnsConfig(_StrictModel):
    year_column: str
    month_column: str
    target_column: str
    group_columns: list[str] = Field(min_length=1)
    categorical_columns: list[str] = Field(default_factory=list)

    @property
    def source_columns(self) -> list[str]:
        """Columnas que se leen de la fuente (proyección)."""
        return [self.year_column, self.month_column, *self.group_columns, self.target_column]


class IngestionConfig(_StrictModel):
    select_columns: bool = True
    aggregate_on_read: bool = True
    count_column: str = "n_registros"


class ValidationConfig(_StrictModel):
    min_rows: int = Field(default=100, ge=1)
    min_months: int = Field(default=24, ge=1)
    max_null_ratio: float = Field(default=0.05, ge=0, le=1)
    max_duplicate_ratio: float = Field(default=0.01, ge=0, le=1)
    allow_negative_target: bool = False
    fail_on_error: bool = True


class DataConfig(_StrictModel):
    source: Literal["local", "minio"] = "local"
    minio: MinioDataConfig
    local: LocalDataConfig = LocalDataConfig()
    columns: ColumnsConfig
    ingestion: IngestionConfig = IngestionConfig()
    validation: ValidationConfig = ValidationConfig()


class OutliersConfig(_StrictModel):
    method: Literal["iqr", "none"] = "iqr"
    factor: float = Field(default=3.0, gt=0)


class PreprocessingConfig(_StrictModel):
    unknown_label: str = "DESCONOCIDO"
    strip_accents: bool = True
    drop_duplicates: bool = True
    fill_missing_months: bool = True
    drop_incomplete_last_month: bool = True
    incomplete_month_ratio: float = Field(default=0.6, gt=0, le=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)
    outliers: OutliersConfig = OutliersConfig()


class FeaturesConfig(_StrictModel):
    horizon: int = Field(default=1, ge=1)
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12], min_length=1)
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float | None = Field(default=0.3, gt=0, lt=1)
    calendar_features: bool = True
    include_group_features: bool = True
    drop_warmup: bool = True

    @model_validator(mode="after")
    def _lags_respect_horizon(self) -> FeaturesConfig:
        too_short = [lag for lag in self.lags if lag < self.horizon]
        if too_short:
            raise ValueError(
                f"Los lags {too_short} son menores que el horizonte {self.horizon}: "
                "habría fuga de información"
            )
        return self

    @field_validator("lags", "rolling_windows")
    @classmethod
    def _positive_sorted(cls, value: list[int]) -> list[int]:
        if any(v < 1 for v in value):
            raise ValueError("Los lags y ventanas deben ser enteros positivos")
        return sorted(set(value))


class SplitConfig(_StrictModel):
    validation_months: int = Field(default=6, ge=1)
    test_months: int = Field(default=6, ge=1)
    cv_folds: int = Field(default=3, ge=1)


class ModelConfig(_StrictModel):
    algorithm: AlgorithmName = "xgboost"
    target_transform: Literal["none", "log1p"] = "none"
    early_stopping_rounds: int = Field(default=50, ge=1)
    refit_on_full_data: bool = True


class EvaluationConfig(_StrictModel):
    primary_metric: MetricName = "wape"
    promotion_tolerance: float = Field(default=0.0, ge=0, lt=1)


class MlflowConfig(_StrictModel):
    enabled: bool = True
    required: bool = False
    experiment_name: str
    registered_model_name: str
    champion_alias: str = "champion"


class ArtifactsConfig(_StrictModel):
    upload_to_minio: bool = False
    bucket: str = "mlops-artifacts"
    prefix: str = ""


class InferenceConfig(_StrictModel):
    default_horizon: int = Field(default=3, ge=1)
    max_horizon: int = Field(default=12, ge=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_within_max(self) -> InferenceConfig:
        if self.default_horizon > self.max_horizon:
            raise ValueError("default_horizon no puede superar max_horizon")
        return self


class MonitoringConfig(_StrictModel):
    current_window_months: int = Field(default=6, ge=1)
    psi_threshold: float = Field(default=0.2, gt=0)
    ks_pvalue_threshold: float = Field(default=0.05, gt=0, lt=1)
    drift_share_threshold: float = Field(default=0.3, gt=0, le=1)
    max_metric_degradation: float = Field(default=0.15, gt=0)


class ApiConfig(_StrictModel):
    title: str = "SIS MLOps API"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class AppConfig(_StrictModel):
    """Raíz de ``config/config.yaml``."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    features: FeaturesConfig = FeaturesConfig()
    split: SplitConfig = SplitConfig()
    model: ModelConfig = ModelConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    mlflow: MlflowConfig
    artifacts: ArtifactsConfig = ArtifactsConfig()
    inference: InferenceConfig = InferenceConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    api: ApiConfig = ApiConfig()

    @model_validator(mode="after")
    def _categoricals_are_groups(self) -> AppConfig:
        unknown = set(self.data.columns.categorical_columns) - set(self.data.columns.group_columns)
        if unknown:
            raise ValueError(f"categorical_columns fuera de group_columns: {sorted(unknown)}")
        return self


# =============================================================================
# hyperparameters.yaml
# =============================================================================
class SearchParam(_StrictModel):
    type: Literal["float", "int", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[Any] | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> SearchParam:
        if self.type == "categorical":
            if not self.choices:
                raise ValueError("Un parámetro categorical requiere 'choices'")
        elif self.low is None or self.high is None or self.low > self.high:
            raise ValueError("Un parámetro numérico requiere low <= high")
        return self


class ModelHyperparameters(_StrictModel):
    params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, SearchParam] = Field(default_factory=dict)


class OptimizationConfig(_StrictModel):
    n_trials: int = Field(default=30, ge=1)
    timeout_seconds: int | None = Field(default=1800, ge=1)


class HyperparametersConfig(_StrictModel):
    """Raíz de ``config/hyperparameters.yaml``."""

    optimization: OptimizationConfig = OptimizationConfig()
    models: dict[str, ModelHyperparameters]

    def for_algorithm(self, algorithm: str) -> ModelHyperparameters:
        if algorithm not in self.models:
            raise ConfigurationError(
                f"No hay hiperparámetros para '{algorithm}' en hyperparameters.yaml"
            )
        return self.models[algorithm]


# =============================================================================
# Variables de entorno (.env)
# =============================================================================
class EnvSettings(BaseSettings):
    """Variables de entorno y secretos. Los secretos son ``SecretStr``: no se imprimen."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_NAME, env_file_encoding="utf-8", extra="ignore"
    )

    sis_env: Literal["development", "test", "staging", "production"] = "development"
    sis_data_source: Literal["local", "minio"] | None = None
    sis_project_root: Path | None = None
    sis_config_path: Path | None = None
    log_level: str = "INFO"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: SecretStr | None = None
    minio_secret_key: SecretStr | None = None
    minio_secure: bool = False

    mlflow_tracking_uri: str = "sqlite:///mlruns.db"
    mlflow_bucket: str = "mlflow"

    api_key: SecretStr | None = None
    api_bind: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def minio_configured(self) -> bool:
        return bool(self.minio_access_key and self.minio_secret_key)


# =============================================================================
# Carga
# =============================================================================
def find_project_root(start: Path | None = None) -> Path:
    """Busca hacia arriba la carpeta que contiene ``config/config.yaml``.

    ``SIS_PROJECT_ROOT`` tiene prioridad.
    """
    env_root = os.environ.get("SIS_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidates = [Path.cwd(), Path(__file__).resolve().parent]
    if start is not None:
        candidates.insert(0, start.resolve())
    for base in candidates:
        for folder in (base, *base.parents):
            if (folder / DEFAULT_CONFIG_FILE).is_file():
                return folder
    raise ConfigurationError(
        "No se encontró config/config.yaml. Ejecute desde la raíz del proyecto "
        "o defina SIS_PROJECT_ROOT."
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"No existe el archivo de configuración {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            content = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"YAML inválido en {path}: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigurationError(f"{path} debe contener un mapeo en la raíz")
    return content


def load_config(
    path: Path | None = None,
    root: Path | None = None,
    settings: EnvSettings | None = None,
) -> AppConfig:
    """Carga y valida ``config.yaml``, resuelve rutas y aplica overrides del entorno."""
    root = root or find_project_root()
    path = path or DEFAULT_CONFIG_FILE
    if not path.is_absolute():
        path = root / path
    try:
        config = AppConfig.model_validate(_read_yaml(path))
    except ValueError as exc:
        raise ConfigurationError(f"Configuración inválida en {path}:\n{exc}") from exc
    config.paths = config.paths.resolve_against(root)
    if settings is not None and settings.sis_data_source is not None:
        config.data.source = settings.sis_data_source
    return config


def load_hyperparameters(
    path: Path | None = None, root: Path | None = None
) -> HyperparametersConfig:
    """Carga y valida ``hyperparameters.yaml``."""
    root = root or find_project_root()
    path = path or (root / DEFAULT_HYPERPARAMETERS_FILE)
    try:
        return HyperparametersConfig.model_validate(_read_yaml(path))
    except ValueError as exc:
        raise ConfigurationError(f"Hiperparámetros inválidos en {path}:\n{exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> EnvSettings:
    """Variables de entorno; el ``.env`` se busca en la raíz del proyecto."""
    try:
        env_file = find_project_root() / ENV_FILE_NAME
    except ConfigurationError:
        env_file = Path(ENV_FILE_NAME)
    return EnvSettings(_env_file=env_file if env_file.is_file() else None)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    settings = get_settings()
    root = find_project_root()
    return load_config(path=settings.sis_config_path, root=root, settings=settings)


@lru_cache(maxsize=1)
def get_hyperparameters() -> HyperparametersConfig:
    return load_hyperparameters(root=find_project_root())
