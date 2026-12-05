"""Pronóstico recursivo multi-mes con el modelo champion.

Para predecir *t + 2* se necesita el valor de *t + 1*, que aún no existe: se usa la
predicción del paso anterior como si fuera un dato observado (pronóstico recursivo).
La historia viene en el bundle (último entrenamiento) o del preprocesamiento más reciente.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN, normalize_text
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle, load_bundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig
from sis_mlops.training.evaluator import PREDICTION_COLUMN

logger = get_logger(__name__)

FORECAST_COLUMN = PREDICTION_COLUMN
STEP_COLUMN = "paso"


def resolve_model_dir(config: AppConfig) -> Path:
    """Carpeta del champion; si no hay registro, el último modelo entrenado."""
    registry = LocalModelRegistry(config.paths.models / "registry")
    try:
        return registry.champion_dir()
    except ModelNotFoundError:
        fallback = config.paths.models
        if (fallback / "model.joblib").is_file():
            logger.warning("No hay champion registrado: se usa %s", fallback)
            return fallback
        raise


class Predictor:
    def __init__(
        self,
        bundle: ModelBundle,
        exclude_values: dict[str, list[str]] | None = None,
        unknown_label: str = "DESCONOCIDO",
    ) -> None:
        self.bundle = bundle
        self.engineer = bundle.feature_engineer
        self.exclude_values = exclude_values or {}
        self.unknown_label = unknown_label

    @classmethod
    def from_config(cls, config: AppConfig) -> Predictor:
        folder = resolve_model_dir(config)
        return cls(
            load_bundle(folder),
            exclude_values=config.inference.exclude_values,
            unknown_label=config.preprocessing.unknown_label,
        )

    @property
    def group_columns(self) -> list[str]:
        return self.engineer.group_columns

    @property
    def target_column(self) -> str:
        return self.engineer.target_column

    def info(self) -> dict[str, Any]:
        meta = self.bundle.metadata
        history = self.bundle.history
        return {
            "registry_version": meta.get("registry_version"),
            "algorithm": meta.get("algorithm"),
            "trained_at": meta.get("trained_at"),
            "primary_metric": self.bundle.primary_metric,
            "test_metrics": meta.get("test_metrics", {}),
            "features": self.engineer.feature_names_,
            "group_columns": self.group_columns,
            "history_end": str(history[PERIOD_COLUMN].max().date()),
            "n_series": int(history.groupby(self.group_columns, observed=True).ngroups),
            "groups": {
                c: sorted(history[c].astype(str).unique().tolist()) for c in self.group_columns
            },
            "excluded_from_output": self.exclude_values,
        }

    def forecast(
        self,
        horizon: int,
        history: pd.DataFrame | None = None,
        filters: dict[str, list[str]] | None = None,
        apply_exclusions: bool = True,
    ) -> pd.DataFrame:
        if horizon < 1:
            raise SisMlopsError("El horizonte debe ser al menos 1")
        hist = (history if history is not None else self.bundle.history)[
            [PERIOD_COLUMN, *self.group_columns, self.target_column]
        ].copy()
        for column in self.group_columns:
            hist[column] = hist[column].astype(str)

        last = hist[PERIOD_COLUMN].max()
        active = hist.loc[hist[PERIOD_COLUMN] == last, self.group_columns].drop_duplicates()
        outputs = []
        for step in range(1, horizon + 1):
            period = last + pd.DateOffset(months=step)
            placeholder = active.copy()
            placeholder[PERIOD_COLUMN] = period
            placeholder[self.target_column] = float("nan")
            combined = pd.concat([hist, placeholder], ignore_index=True)
            features = self.engineer.transform(combined, drop_warmup=False)
            rows = features.loc[features[PERIOD_COLUMN] == period]
            predicted = self.bundle.model.predict(self.engineer.matrix(rows))
            result = rows[[PERIOD_COLUMN, *self.group_columns]].copy()
            for column in self.group_columns:
                result[column] = result[column].astype(str)
            result[FORECAST_COLUMN] = predicted
            result[STEP_COLUMN] = step
            outputs.append(result)
            appended = result.rename(columns={FORECAST_COLUMN: self.target_column})
            hist = pd.concat([hist, appended.drop(columns=STEP_COLUMN)], ignore_index=True)

        forecast = pd.concat(outputs, ignore_index=True)
        forecast[FORECAST_COLUMN] = forecast[FORECAST_COLUMN].round(0)
        if apply_exclusions:
            forecast = self._filter(forecast, self.exclude_values, keep=False)
        if filters:
            forecast = self._filter(forecast, filters, keep=True)
        return forecast.sort_values([*self.group_columns, PERIOD_COLUMN]).reset_index(drop=True)

    def _filter(
        self, frame: pd.DataFrame, values: dict[str, list[str]], keep: bool
    ) -> pd.DataFrame:
        mask = pd.Series(keep, index=frame.index)
        for column, wanted in values.items():
            if column not in frame.columns or not wanted:
                continue
            normalized = {normalize_text(v, self.unknown_label) for v in wanted}
            match = frame[column].isin(normalized)
            mask = (mask & match) if keep else (mask | match)
        return frame.loc[mask] if keep else frame.loc[~mask]
