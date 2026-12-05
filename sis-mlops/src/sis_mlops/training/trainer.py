"""Entrenamiento: estrategias de modelo intercambiables (Strategy + Factory) y Trainer.

- ``XGBoostStrategy``: modelo global con categóricas nativas y early stopping.
- ``RandomForestStrategy``: alternativa sin early stopping (categóricas → códigos).

El ``Trainer`` entrena con train, detiene con validación, evalúa en test y, si
``model.refit_on_full_data``, reentrena con todo el histórico usando el número óptimo de
árboles encontrado por el early stopping.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.exceptions import ConfigurationError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import ACTUAL_COLUMN, PREDICTION_COLUMN, compute_metrics
from sis_mlops.training.split import TemporalSplit, temporal_split

logger = get_logger(__name__)


# =============================================================================
# Strategy
# =============================================================================
class ModelStrategy(ABC):
    """Contrato común de los algoritmos. Predice siempre en la escala original y ≥ 0."""

    name: ClassVar[str]
    native_suffix: ClassVar[str | None] = None

    def __init__(
        self,
        params: dict[str, Any],
        random_state: int = 42,
        early_stopping_rounds: int | None = None,
        target_transform: str = "none",
    ) -> None:
        self.params = dict(params)
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.target_transform = target_transform
        self.feature_names_: list[str] = []

    def _forward(self, y: pd.Series | np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype=float)
        return np.log1p(values) if self.target_transform == "log1p" else values

    def _inverse(self, values: np.ndarray) -> np.ndarray:
        values = np.expm1(values) if self.target_transform == "log1p" else values
        return np.clip(values, 0, None)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> ModelStrategy:
        self.feature_names_ = list(X.columns)
        y_val_t = self._forward(y_val) if y_val is not None else None
        self._fit(X, self._forward(y), X_val, y_val_t)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._inverse(self._predict(X[self.feature_names_]))

    @abstractmethod
    def _fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> None: ...

    @abstractmethod
    def _predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def feature_importance(self) -> pd.Series: ...

    @property
    def best_iteration(self) -> int | None:
        return None

    def refit_params(self) -> dict[str, Any]:
        """Parámetros para reentrenar con todo el histórico (sin early stopping)."""
        return dict(self.params)

    def save_native(self, path: Path) -> Path | None:
        """Guarda el modelo en su formato nativo, si lo tiene."""
        return None


class XGBoostStrategy(ModelStrategy):
    name: ClassVar[str] = "xgboost"
    native_suffix: ClassVar[str | None] = ".ubj"

    def _build(self, use_early_stopping: bool) -> Any:
        from xgboost import XGBRegressor

        params = {**self.params}
        params.setdefault("tree_method", "hist")
        return XGBRegressor(
            **params,
            enable_categorical=True,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds if use_early_stopping else None,
        )

    def _fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> None:
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        self.model_ = self._build(use_early_stopping=bool(has_val and self.early_stopping_rounds))
        if has_val:
            assert X_val is not None
            self.model_.fit(X, y, eval_set=[(X_val[self.feature_names_], y_val)], verbose=False)
        else:
            self.model_.fit(X, y, verbose=False)

    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(X), dtype=float)

    @property
    def best_iteration(self) -> int | None:
        if self.model_.get_params().get("early_stopping_rounds") is None:
            return None
        return int(self.model_.best_iteration)

    def refit_params(self) -> dict[str, Any]:
        params = dict(self.params)
        if self.best_iteration is not None:
            params["n_estimators"] = self.best_iteration + 1
        return params

    def feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model_.feature_importances_, index=self.feature_names_, name="importancia"
        ).sort_values(ascending=False)

    def save_native(self, path: Path) -> Path:
        target = path.with_suffix(self.native_suffix or ".ubj")
        self.model_.save_model(target)
        return target


class RandomForestStrategy(ModelStrategy):
    name: ClassVar[str] = "random_forest"

    @staticmethod
    def _encode(X: pd.DataFrame) -> pd.DataFrame:
        encoded = X.copy()
        for column in encoded.columns:
            if isinstance(encoded[column].dtype, pd.CategoricalDtype):
                encoded[column] = encoded[column].cat.codes
        return encoded.fillna(-1)

    def _fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        self.model_ = RandomForestRegressor(**self.params, random_state=self.random_state)
        self.model_.fit(self._encode(X), y)

    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(self._encode(X)), dtype=float)

    def feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model_.feature_importances_, index=self.feature_names_, name="importancia"
        ).sort_values(ascending=False)


# =============================================================================
# Factory
# =============================================================================
class ModelFactory:
    """Crea la estrategia según ``model.algorithm``."""

    _strategies: ClassVar[dict[str, type[ModelStrategy]]] = {
        XGBoostStrategy.name: XGBoostStrategy,
        RandomForestStrategy.name: RandomForestStrategy,
    }

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._strategies)

    @classmethod
    def create(
        cls,
        algorithm: str,
        params: dict[str, Any],
        random_state: int = 42,
        early_stopping_rounds: int | None = None,
        target_transform: str = "none",
    ) -> ModelStrategy:
        if algorithm not in cls._strategies:
            raise ConfigurationError(
                f"Algoritmo desconocido '{algorithm}'. Disponibles: {cls.available()}"
            )
        return cls._strategies[algorithm](
            params,
            random_state=random_state,
            early_stopping_rounds=early_stopping_rounds,
            target_transform=target_transform,
        )


# =============================================================================
# Trainer
# =============================================================================
@dataclass
class TrainingResult:
    model: ModelStrategy
    algorithm: str
    params: dict[str, Any]
    best_iteration: int | None
    test_metrics: dict[str, float]
    holdout: pd.DataFrame
    split: dict[str, Any]
    feature_importance: pd.Series
    refit_on_full_data: bool
    train_rows: int
    extra: dict[str, Any] = field(default_factory=dict)


class Trainer:
    """Orquesta split temporal, entrenamiento, evaluación en test y reentrenamiento final."""

    def __init__(self, config: AppConfig, hyperparameters: HyperparametersConfig) -> None:
        self.config = config
        self.hyperparameters = hyperparameters

    def base_params(self, best_params: dict[str, Any] | None = None) -> dict[str, Any]:
        algorithm = self.config.model.algorithm
        params = dict(self.hyperparameters.for_algorithm(algorithm).params)
        if best_params:
            params.update(best_params)
        return params

    def create_strategy(self, params: dict[str, Any], early_stopping: bool = True) -> ModelStrategy:
        model_cfg = self.config.model
        return ModelFactory.create(
            model_cfg.algorithm,
            params,
            random_state=self.config.project.random_state,
            early_stopping_rounds=model_cfg.early_stopping_rounds if early_stopping else None,
            target_transform=model_cfg.target_transform,
        )

    def train(
        self,
        features: pd.DataFrame,
        engineer: FeatureEngineer,
        best_params: dict[str, Any] | None = None,
    ) -> TrainingResult:
        target = engineer.target_column
        split: TemporalSplit = temporal_split(
            features, self.config.split.validation_months, self.config.split.test_months
        )
        logger.info("Partición temporal: %s", split.describe())
        params = self.base_params(best_params)

        strategy = self.create_strategy(params)
        strategy.fit(
            engineer.matrix(split.train),
            split.train[target],
            engineer.matrix(split.validation),
            split.validation[target],
        )
        if strategy.best_iteration is not None:
            logger.info("Early stopping: mejor iteración %d", strategy.best_iteration)

        predictions = strategy.predict(engineer.matrix(split.test))
        holdout = split.test[[PERIOD_COLUMN, *engineer.group_columns]].copy()
        holdout[ACTUAL_COLUMN] = split.test[target].to_numpy()
        holdout[PREDICTION_COLUMN] = predictions
        metrics = compute_metrics(holdout[ACTUAL_COLUMN], holdout[PREDICTION_COLUMN])
        metric = self.config.evaluation.primary_metric
        logger.info("Test %s=%.4f | métricas=%s", metric, metrics[metric], metrics)

        final = strategy
        train_rows = len(split.train)
        if self.config.model.refit_on_full_data:
            final_params = strategy.refit_params()
            final = self.create_strategy(final_params, early_stopping=False)
            final.fit(engineer.matrix(features), features[target])
            train_rows = len(features)
            logger.info("Reentrenado con todo el histórico (%d filas)", train_rows)

        return TrainingResult(
            model=final,
            algorithm=self.config.model.algorithm,
            params=final.params,
            best_iteration=strategy.best_iteration,
            test_metrics=metrics,
            holdout=holdout.reset_index(drop=True),
            split=split.describe(),
            feature_importance=strategy.feature_importance(),
            refit_on_full_data=self.config.model.refit_on_full_data,
            train_rows=train_rows,
        )
