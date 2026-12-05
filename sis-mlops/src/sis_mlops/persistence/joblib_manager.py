"""Persistencia del bundle del modelo.

Un bundle contiene todo lo necesario para predecir sin el pipeline de entrenamiento:
estrategia entrenada, ``FeatureEngineer`` ajustado, historia reciente (para los lags del
pronóstico recursivo) y metadatos. Se guarda como:

- ``model.joblib``: bundle completo.
- ``model.ubj``: booster nativo de XGBoost (portabilidad, otras herramientas).
- ``metadata.json``: métricas, parámetros, variables, fechas y versiones.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sis_mlops import __version__
from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.training.trainer import ModelStrategy

logger = get_logger(__name__)

BUNDLE_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
NATIVE_STEM = "model"
HOLDOUT_FILE = "holdout_predictions.parquet"


@dataclass
class ModelBundle:
    model: ModelStrategy
    feature_engineer: FeatureEngineer
    history: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_metric(self) -> str:
        return str(self.metadata.get("primary_metric", "wape"))

    @property
    def primary_metric_value(self) -> float:
        return float(self.metadata.get("test_metrics", {}).get(self.primary_metric, float("nan")))


def library_versions() -> dict[str, str]:
    import numpy
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "sis_mlops": __version__,
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


def save_bundle(bundle: ModelBundle, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    bundle.metadata.setdefault("saved_at", datetime.now(UTC).isoformat())
    bundle.metadata.setdefault("versions", library_versions())
    joblib.dump(bundle, folder / BUNDLE_FILE, compress=3)
    native = bundle.model.save_native(folder / NATIVE_STEM)
    if native is not None:
        bundle.metadata["native_model_file"] = native.name
    write_metadata(bundle.metadata, folder)
    logger.info("Modelo guardado en %s", folder)
    return folder / BUNDLE_FILE


def write_metadata(metadata: dict[str, Any], folder: Path) -> None:
    (folder / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def read_metadata(folder: Path) -> dict[str, Any]:
    path = folder / METADATA_FILE
    if not path.is_file():
        raise ModelNotFoundError(f"No existe {path}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_bundle(path: Path) -> ModelBundle:
    """Carga un bundle desde su carpeta o desde el archivo ``model.joblib``."""
    file = path / BUNDLE_FILE if path.is_dir() else path
    if not file.is_file():
        raise ModelNotFoundError(
            f"No existe el modelo {file}. Ejecute primero: python main.py train"
        )
    bundle = joblib.load(file)
    if not isinstance(bundle, ModelBundle):
        raise ModelNotFoundError(f"{file} no contiene un ModelBundle válido")
    # metadata.json es la fuente de verdad: el registro le agrega la versión (vNNNN)
    # después de copiar el bundle.
    if (file.parent / METADATA_FILE).is_file():
        bundle.metadata.update(read_metadata(file.parent))
    return bundle
