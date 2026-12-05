"""Registro de modelos champion/challenger: local (``models/registry``) + MLflow.

- ``LocalModelRegistry``: versiones ``vNNNN`` con ``registry.json``. Fuente de verdad de la
  API y la inferencia; funciona sin servicios externos.
- ``MLflowModelRegistry`` (Adapter): registra la corrida y el modelo en MLflow y mueve el
  alias ``champion`` cuando corresponde.
- ``ModelRegistryService`` (Facade): registra en ambos y sube artefactos a MinIO si se pide.

Regla de promoción: el challenger reemplaza al champion solo si mejora la métrica principal
al menos en ``evaluation.promotion_tolerance`` (relativo).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import BUNDLE_FILE, read_metadata, write_metadata
from sis_mlops.settings import AppConfig, EnvSettings, find_project_root
from sis_mlops.training.evaluator import is_better

logger = get_logger(__name__)

REGISTRY_FILE = "registry.json"
VERSION_PREFIX = "v"


def should_promote(
    challenger: float, champion: float | None, metric: str, tolerance: float = 0.0
) -> bool:
    """Promueve si no hay champion o si el challenger mejora la métrica."""
    if champion is None:
        return True
    return is_better(challenger, champion, metric, tolerance)


@dataclass
class RegistrationResult:
    version: str
    promoted: bool
    reason: str
    metric: str
    value: float
    champion_value: float | None
    mlflow_run_id: str | None = None
    mlflow_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# Registro local
# =============================================================================
class LocalModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.file = root / REGISTRY_FILE

    def _load(self) -> dict[str, Any]:
        if not self.file.is_file():
            return {"champion": None, "versions": []}
        data: dict[str, Any] = json.loads(self.file.read_text(encoding="utf-8"))
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.file.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

    @staticmethod
    def _version_name(number: int) -> str:
        return f"{VERSION_PREFIX}{number:04d}"

    def list_versions(self) -> list[dict[str, Any]]:
        versions: list[dict[str, Any]] = self._load()["versions"]
        return versions

    @property
    def champion(self) -> str | None:
        champion: str | None = self._load()["champion"]
        return champion

    def champion_entry(self) -> dict[str, Any] | None:
        data = self._load()
        return next((v for v in data["versions"] if v["version"] == data["champion"]), None)

    def champion_dir(self) -> Path:
        champion = self.champion
        if champion is None:
            raise ModelNotFoundError(
                "No hay un modelo champion. Ejecute primero: python main.py train && "
                "python main.py register"
            )
        return self.root / champion

    def version_dir(self, version: str) -> Path:
        name = version if version.startswith(VERSION_PREFIX) else self._version_name(int(version))
        folder = self.root / name
        if not folder.is_dir():
            raise ModelNotFoundError(f"No existe la versión {name} en {self.root}")
        return folder

    def register(self, model_dir: Path, metric: str, tolerance: float = 0.0) -> RegistrationResult:
        if not (model_dir / BUNDLE_FILE).is_file():
            raise ModelNotFoundError(
                f"No existe {model_dir / BUNDLE_FILE}. Ejecute primero: python main.py train"
            )
        metadata = read_metadata(model_dir)
        value = float(metadata["test_metrics"][metric])
        data = self._load()
        number = len(data["versions"]) + 1
        version = self._version_name(number)
        target = self.root / version
        target.mkdir(parents=True, exist_ok=False)
        for path in model_dir.iterdir():
            if path.is_file():
                shutil.copy2(path, target / path.name)

        champion = self.champion_entry()
        champion_value = float(champion["value"]) if champion else None
        promoted = should_promote(value, champion_value, metric, tolerance)
        if champion is None:
            reason = "primer modelo registrado"
        elif promoted:
            reason = f"{metric} mejora de {champion_value:.4f} a {value:.4f}"
        else:
            reason = f"{metric} {value:.4f} no mejora al champion ({champion_value:.4f})"

        entry = {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(),
            "algorithm": metadata.get("algorithm"),
            "metric": metric,
            "value": value,
            "test_metrics": metadata.get("test_metrics"),
            "status": "challenger",
        }
        data["versions"].append(entry)
        if promoted:
            self._set_champion(data, version)
        self._save(data)
        metadata["registry_version"] = version
        write_metadata(metadata, target)
        logger.info(
            "Registrada %s (%s=%.4f): %s → %s",
            version, metric, value, "PROMOVIDA" if promoted else "challenger", reason,
        )  # fmt: skip
        return RegistrationResult(version, promoted, reason, metric, value, champion_value)

    def promote(self, version: str) -> str:
        folder = self.version_dir(version)
        data = self._load()
        self._set_champion(data, folder.name)
        self._save(data)
        logger.info("Promoción manual: %s es el nuevo champion", folder.name)
        return folder.name

    @staticmethod
    def _set_champion(data: dict[str, Any], version: str) -> None:
        for entry in data["versions"]:
            if entry["version"] == version:
                entry["status"] = "champion"
                entry["promoted_at"] = datetime.now(UTC).isoformat()
            elif entry["status"] == "champion":
                entry["status"] = "archived"
        data["champion"] = version


# =============================================================================
# MLflow (Adapter)
# =============================================================================
def resolve_tracking_uri(uri: str) -> str:
    """Convierte ``sqlite:///mlruns.db`` relativo en una ruta absoluta de la raíz."""
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix) :]).is_absolute():
        try:
            root = find_project_root()
        except SisMlopsError:
            return uri
        return f"{prefix}{(root / uri[len(prefix) :]).as_posix()}"
    return uri


class MLflowModelRegistry:
    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        import mlflow

        self.mlflow = mlflow
        self.config = config.mlflow
        mlflow.set_tracking_uri(resolve_tracking_uri(settings.mlflow_tracking_uri))
        mlflow.set_experiment(self.config.experiment_name)

    def log(self, model_dir: Path, promoted: bool) -> tuple[str, str | None]:
        from mlflow import MlflowClient

        from sis_mlops.persistence.mlflow_pyfunc import SisForecastPyfunc

        metadata = read_metadata(model_dir)
        with self.mlflow.start_run(run_name=metadata.get("registry_version")) as run:
            params = dict(metadata.get("params") or {})
            params["algorithm"] = metadata.get("algorithm")
            params["best_iteration"] = metadata.get("best_iteration")
            self.mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            self.mlflow.log_metrics(
                {f"test_{k}": float(v) for k, v in metadata["test_metrics"].items()}
            )
            self.mlflow.set_tags({"registry_version": metadata.get("registry_version", ""),
                                  "promoted": str(promoted)})  # fmt: skip
            self.mlflow.log_artifacts(str(model_dir), artifact_path="bundle")
            info = self.mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=SisForecastPyfunc(),
                artifacts={"bundle": str(model_dir / BUNDLE_FILE)},
                input_example=pd.DataFrame({"horizon": [3]}),
                registered_model_name=self.config.registered_model_name,
            )
            version = getattr(info, "registered_model_version", None)
        if promoted and version is not None:
            MlflowClient().set_registered_model_alias(
                self.config.registered_model_name, self.config.champion_alias, str(version)
            )
        logger.info("MLflow: corrida %s, versión del modelo %s", run.info.run_id, version)
        return run.info.run_id, str(version) if version is not None else None


# =============================================================================
# Facade
# =============================================================================
class ModelRegistryService:
    """Registra en local + MLflow y, opcionalmente, sube artefactos a MinIO."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self.config = config
        self.settings = settings
        self.local = LocalModelRegistry(config.paths.models / "registry")

    def register(self, model_dir: Path) -> RegistrationResult:
        result = self.local.register(
            model_dir,
            self.config.evaluation.primary_metric,
            self.config.evaluation.promotion_tolerance,
        )
        version_dir = self.local.root / result.version
        if self.config.mlflow.enabled:
            try:
                run_id, mlflow_version = MLflowModelRegistry(self.config, self.settings).log(
                    version_dir, result.promoted
                )
                result.mlflow_run_id, result.mlflow_version = run_id, mlflow_version
            except Exception as exc:
                if self.config.mlflow.required:
                    raise SisMlopsError(f"No se pudo registrar en MLflow: {exc}") from exc
                logger.warning("MLflow no disponible (se continúa con el registro local): %s", exc)
        if self.config.artifacts.upload_to_minio:
            from sis_mlops.data.minio_client import MinioStorage

            prefix = f"{self.config.artifacts.prefix.rstrip('/')}/models/{result.version}"
            MinioStorage(self.settings).upload_dir(
                self.config.artifacts.bucket, prefix, version_dir
            )
        return result
