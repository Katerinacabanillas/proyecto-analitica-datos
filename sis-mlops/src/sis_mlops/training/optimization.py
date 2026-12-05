"""Optimización de hiperparámetros con Optuna (TPE + MedianPruner).

La función objetivo promedia la métrica principal sobre folds de **ventana expansiva**
construidos solo con train + validación: el test nunca participa en la búsqueda.
Resultados: ``experiments/best_params.json`` y ``experiments/optuna_trials.csv``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig, SearchParam
from sis_mlops.training.evaluator import HIGHER_IS_BETTER, compute_metrics
from sis_mlops.training.split import expanding_window_folds
from sis_mlops.training.trainer import Trainer

logger = get_logger(__name__)

BEST_PARAMS_FILE = "best_params.json"
TRIALS_FILE = "optuna_trials.csv"


@dataclass
class OptimizationResult:
    algorithm: str
    metric: str
    best_value: float
    best_params: dict[str, Any]
    n_trials: int
    trials: pd.DataFrame

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": self.algorithm,
            "metric": self.metric,
            "best_value": self.best_value,
            "best_params": self.best_params,
            "n_trials": self.n_trials,
            "created_at": datetime.now(UTC).isoformat(),
        }
        path = folder / BEST_PARAMS_FILE
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        self.trials.to_csv(folder / TRIALS_FILE, index=False)
        return path


def load_best_params(folder: Path, algorithm: str) -> dict[str, Any] | None:
    """Lee ``best_params.json`` si existe y corresponde al algoritmo configurado."""
    path = folder / BEST_PARAMS_FILE
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("algorithm") != algorithm:
        logger.warning(
            "best_params.json es de '%s' y el algoritmo es '%s': se ignora",
            payload.get("algorithm"),
            algorithm,
        )
        return None
    params: dict[str, Any] = payload.get("best_params", {})
    return params


def suggest(trial: Any, name: str, spec: SearchParam) -> Any:
    if spec.type == "categorical":
        return trial.suggest_categorical(name, spec.choices)
    assert spec.low is not None and spec.high is not None
    if spec.type == "int":
        return trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
    return trial.suggest_float(name, spec.low, spec.high, log=spec.log)


class HyperparameterOptimizer:
    def __init__(self, config: AppConfig, hyperparameters: HyperparametersConfig) -> None:
        self.config = config
        self.hyperparameters = hyperparameters
        self.trainer = Trainer(config, hyperparameters)

    def optimize(
        self,
        features: pd.DataFrame,
        engineer: FeatureEngineer,
        n_trials: int | None = None,
        timeout: int | None = None,
    ) -> OptimizationResult:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        algorithm = self.config.model.algorithm
        space = self.hyperparameters.for_algorithm(algorithm).search_space
        metric = self.config.evaluation.primary_metric
        direction: Literal["minimize", "maximize"] = (
            "maximize" if metric in HIGHER_IS_BETTER else "minimize"
        )
        n_trials = n_trials or self.hyperparameters.optimization.n_trials
        timeout = timeout or self.hyperparameters.optimization.timeout_seconds

        test_start = sorted(features[PERIOD_COLUMN].unique())[-self.config.split.test_months]
        search_data = features.loc[features[PERIOD_COLUMN] < test_start]
        folds = expanding_window_folds(
            search_data, self.config.split.cv_folds, self.config.split.validation_months
        )
        target = engineer.target_column
        logger.info(
            "Optuna: %d trials, %d folds de ventana expansiva, métrica %s (%s)",
            n_trials, len(folds), metric, direction,
        )  # fmt: skip

        def objective(trial: optuna.Trial) -> float:
            suggested = {name: suggest(trial, name, spec) for name, spec in space.items()}
            params = self.trainer.base_params(suggested)
            scores = []
            for step, (train, valid) in enumerate(folds):
                strategy = self.trainer.create_strategy(params)
                strategy.fit(
                    engineer.matrix(train), train[target],
                    engineer.matrix(valid), valid[target],
                )  # fmt: skip
                predicted = strategy.predict(engineer.matrix(valid))
                scores.append(compute_metrics(valid[target], predicted)[metric])
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(scores))

        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=self.config.project.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
            study_name=f"{self.config.project.name}-{algorithm}",
        )
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        logger.info("Mejor %s=%.4f con %s", metric, study.best_value, study.best_params)
        return OptimizationResult(
            algorithm=algorithm,
            metric=metric,
            best_value=float(study.best_value),
            best_params=dict(study.best_params),
            n_trials=len(study.trials),
            trials=study.trials_dataframe(),
        )
