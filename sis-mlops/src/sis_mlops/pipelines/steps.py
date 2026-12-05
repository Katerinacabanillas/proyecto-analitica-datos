"""Etapas del pipeline (patrón Pipeline) con inyección de dependencias (``PipelineContext``).

Cada etapa lee su entrada del estado en memoria o, si no está, del disco (``StageStore``):
así se puede ejecutar sola (``python main.py train``) o encadenada (``python main.py
pipeline``). Si falta una entrada, el error indica qué comando ejecutar antes.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import joblib
import pandas as pd

from sis_mlops import __version__
from sis_mlops.exceptions import PipelineError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig

logger = get_logger(__name__)


# =============================================================================
# Contexto y almacenamiento de etapas
# =============================================================================
class StageStore:
    """Ubicación en disco de los artefactos de cada etapa."""

    def __init__(self, config: AppConfig) -> None:
        self.paths = config.paths
        self.entity = config.data.columns.target_column

    @property
    def raw(self) -> Path:
        return self.paths.raw / f"{self.entity}_raw.parquet"

    @property
    def monthly(self) -> Path:
        return self.paths.interim / f"{self.entity}_mensual.parquet"

    @property
    def features(self) -> Path:
        return self.paths.processed / "features.parquet"

    @property
    def feature_engineer(self) -> Path:
        return self.paths.processed / "feature_engineer.joblib"

    @property
    def model_dir(self) -> Path:
        return self.paths.models

    @property
    def holdout(self) -> Path:
        return self.paths.models / "holdout_predictions.parquet"

    def report_dir(self, stage: str) -> Path:
        folder = self.paths.reports / stage
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def save_report(self, stage: str, payload: dict[str, Any]) -> Path:
        path = self.report_dir(stage) / f"{stage}_report.json"
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return path

    @staticmethod
    def require(path: Path, command: str) -> Path:
        if not path.is_file():
            raise SisMlopsError(f"No existe {path}. Ejecute primero: python main.py {command}")
        return path

    @staticmethod
    def write_parquet(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        logger.info("Guardado %s (%d filas)", path, len(frame))


@dataclass
class PipelineContext:
    """Dependencias compartidas por las etapas (inyección de dependencias)."""

    config: AppConfig
    hyperparameters: HyperparametersConfig
    settings: EnvSettings
    state: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def store(self) -> StageStore:
        return StageStore(self.config)

    # Acceso perezoso: memoria → disco → error con el comando a ejecutar.
    def raw(self) -> pd.DataFrame:
        if "raw" not in self.state:
            self.state["raw"] = pd.read_parquet(self.store.require(self.store.raw, "ingest"))
        frame: pd.DataFrame = self.state["raw"]
        return frame

    def monthly(self) -> pd.DataFrame:
        if "monthly" not in self.state:
            path = self.store.require(self.store.monthly, "preprocess")
            self.state["monthly"] = pd.read_parquet(path)
        frame: pd.DataFrame = self.state["monthly"]
        return frame

    def features(self) -> tuple[pd.DataFrame, Any]:
        if "features" not in self.state:
            self.state["features"] = pd.read_parquet(
                self.store.require(self.store.features, "features")
            )
            self.state["engineer"] = joblib.load(
                self.store.require(self.store.feature_engineer, "features")
            )
            engineer = self.state["engineer"]
            for column in engineer.categorical_columns:
                if engineer.config.include_group_features:
                    self.state["features"][column] = pd.Categorical(
                        self.state["features"][column].astype(str),
                        categories=engineer.categories_[column],
                    )
        return self.state["features"], self.state["engineer"]


# =============================================================================
# Pipeline
# =============================================================================
class PipelineStep(ABC):
    name: ClassVar[str]

    @abstractmethod
    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        """Ejecuta la etapa y devuelve un resumen serializable."""


class Pipeline:
    def __init__(self, name: str, steps: list[PipelineStep]) -> None:
        self.name = name
        self.steps = steps

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        logger.info("=== Pipeline '%s': %s ===", self.name, [s.name for s in self.steps])
        results: dict[str, Any] = {}
        start = time.perf_counter()
        for step in self.steps:
            step_start = time.perf_counter()
            logger.info("--- Etapa: %s ---", step.name)
            try:
                results[step.name] = step.run(ctx)
            except SisMlopsError:
                raise
            except Exception as exc:
                raise PipelineError(step.name, exc) from exc
            logger.info(
                "Etapa %s completada en %.1f s", step.name, time.perf_counter() - step_start
            )
        logger.info("Pipeline '%s' completado en %.1f s", self.name, time.perf_counter() - start)
        return results


# =============================================================================
# Etapas
# =============================================================================
class IngestStep(PipelineStep):
    name: ClassVar[str] = "ingest"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.ingestion import DataIngestor, build_repository

        repository = build_repository(ctx.config, ctx.settings)
        data, report = DataIngestor(ctx.config, repository).run()
        ctx.store.write_parquet(data, ctx.store.raw)
        report.save(ctx.store.report_dir("ingestion") / "ingestion_report.json")
        ctx.state["raw"] = data
        for key in ("monthly", "features", "engineer"):
            ctx.state.pop(key, None)
        return report.to_dict()


class ValidateStep(PipelineStep):
    name: ClassVar[str] = "validate"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.validation import DataValidator

        validator = DataValidator(ctx.config)
        report = validator.validate(ctx.raw())
        report.save(ctx.store.report_dir("validation") / "validation_report.json")
        validator.raise_if_failed(report)
        return report.to_dict()


class EdaStep(PipelineStep):
    name: ClassVar[str] = "eda"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.eda import EdaAnalyzer

        return EdaAnalyzer(ctx.config, ctx.store.report_dir("eda")).run(ctx.raw())


class PreprocessStep(PipelineStep):
    name: ClassVar[str] = "preprocess"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.preprocessing import Preprocessor

        monthly, report = Preprocessor(ctx.config).run(ctx.raw())
        ctx.store.write_parquet(monthly, ctx.store.monthly)
        report.save(ctx.store.report_dir("preprocessing") / "preprocessing_report.json")
        ctx.state["monthly"] = monthly
        return report.to_dict()


class FeaturesStep(PipelineStep):
    name: ClassVar[str] = "features"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.preprocessing import PERIOD_COLUMN
        from sis_mlops.features.feature_engineering import FeatureEngineer

        columns = ctx.config.data.columns
        engineer = FeatureEngineer(
            ctx.config.features,
            columns.group_columns,
            columns.target_column,
            columns.categorical_columns,
        )
        features = engineer.fit_transform(ctx.monthly())
        ctx.store.write_parquet(features, ctx.store.features)
        joblib.dump(engineer, ctx.store.feature_engineer)
        ctx.state["features"], ctx.state["engineer"] = features, engineer
        summary = {
            "rows": len(features),
            "features": engineer.feature_names_,
            "warmup_months": engineer.warmup_months,
            "period_min": str(features[PERIOD_COLUMN].min().date()),
            "period_max": str(features[PERIOD_COLUMN].max().date()),
            "null_ratio": features[engineer.feature_names_].isna().mean().round(4).to_dict(),
        }
        ctx.store.save_report("features", summary)
        return summary


class OptimizeStep(PipelineStep):
    name: ClassVar[str] = "optimize"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.training.optimization import HyperparameterOptimizer

        features, engineer = ctx.features()
        result = HyperparameterOptimizer(ctx.config, ctx.hyperparameters).optimize(
            features,
            engineer,
            n_trials=ctx.options.get("n_trials"),
            timeout=ctx.options.get("timeout"),
        )
        path = result.save(ctx.config.paths.experiments)
        logger.info("Mejores parámetros guardados en %s", path)
        return {
            "best_value": result.best_value,
            "best_params": result.best_params,
            "n_trials": result.n_trials,
        }


class TrainStep(PipelineStep):
    name: ClassVar[str] = "train"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.preprocessing import PERIOD_COLUMN
        from sis_mlops.persistence.joblib_manager import ModelBundle, save_bundle
        from sis_mlops.training.evaluator import add_baselines
        from sis_mlops.training.optimization import load_best_params
        from sis_mlops.training.trainer import Trainer

        config = ctx.config
        features, engineer = ctx.features()
        monthly = ctx.monthly()
        best_params = None
        if ctx.options.get("use_best_params", True):
            best_params = load_best_params(config.paths.experiments, config.model.algorithm)
            if best_params:
                logger.info("Se usan los parámetros de Optuna: %s", best_params)

        result = Trainer(config, ctx.hyperparameters).train(features, engineer, best_params)
        metric = config.evaluation.primary_metric
        metadata = {
            "project": config.project.name,
            "package_version": __version__,
            "algorithm": result.algorithm,
            "params": result.params,
            "best_iteration": result.best_iteration,
            "used_optuna_params": bool(best_params),
            "target_transform": config.model.target_transform,
            "primary_metric": metric,
            "test_metrics": result.test_metrics,
            "split": result.split,
            "refit_on_full_data": result.refit_on_full_data,
            "train_rows": result.train_rows,
            "features": engineer.feature_names_,
            "group_columns": engineer.group_columns,
            "target_column": engineer.target_column,
            "horizon": config.features.horizon,
            "data_period": {
                "start": str(monthly[PERIOD_COLUMN].min().date()),
                "end": str(monthly[PERIOD_COLUMN].max().date()),
            },
            "trained_at": datetime.now(UTC).isoformat(),
            "environment": ctx.settings.sis_env,
        }
        bundle = ModelBundle(result.model, engineer, monthly.copy(), metadata)
        bundle.metadata["feature_importance"] = (
            result.feature_importance.round(6).head(30).to_dict()
        )
        save_bundle(bundle, ctx.store.model_dir)

        holdout = add_baselines(
            result.holdout,
            monthly,
            engineer.group_columns,
            engineer.target_column,
            config.features.horizon,
        )
        ctx.store.write_parquet(holdout, ctx.store.holdout)
        ctx.state["bundle"], ctx.state["holdout"] = bundle, holdout
        keys = ("algorithm", "best_iteration", "used_optuna_params", "test_metrics", "split")
        summary = {k: metadata[k] for k in keys}
        ctx.store.save_report("training", summary)
        return summary


class EvaluateStep(PipelineStep):
    name: ClassVar[str] = "evaluate"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.persistence.joblib_manager import load_bundle
        from sis_mlops.training.evaluator import ModelEvaluator

        holdout = ctx.state.get("holdout")
        if holdout is None:
            holdout = pd.read_parquet(ctx.store.require(ctx.store.holdout, "train"))
        bundle = ctx.state.get("bundle") or load_bundle(ctx.store.model_dir)
        importance = pd.Series(bundle.metadata.get("feature_importance", {}), dtype=float)
        evaluator = ModelEvaluator(
            bundle.feature_engineer.group_columns,
            ctx.config.evaluation.primary_metric,
            ctx.store.report_dir("evaluation"),
        )
        return evaluator.evaluate(holdout, importance)


class RegisterStep(PipelineStep):
    name: ClassVar[str] = "register"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.persistence.model_registry import ModelRegistryService

        result = ModelRegistryService(ctx.config, ctx.settings).register(ctx.store.model_dir)
        payload = result.to_dict()
        ctx.store.save_report("registry", payload)
        return payload


class PredictStep(PipelineStep):
    name: ClassVar[str] = "predict"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.preprocessing import PERIOD_COLUMN
        from sis_mlops.inference.predictor import Predictor

        config = ctx.config
        horizon = int(ctx.options.get("horizon") or config.inference.default_horizon)
        if horizon > config.inference.max_horizon:
            raise SisMlopsError(f"El horizonte máximo es {config.inference.max_horizon}")
        predictor = Predictor.from_config(config)
        history = None
        if ctx.options.get("history", "latest") == "latest" and (
            "monthly" in ctx.state or ctx.store.monthly.is_file()
        ):
            history = ctx.monthly()
            logger.info("Historia: preprocesamiento más reciente (%s)", ctx.store.monthly)
        else:
            logger.info("Historia: la guardada con el modelo")
        forecast = predictor.forecast(horizon, history=history)
        first = forecast[PERIOD_COLUMN].min()
        stem = f"forecast_{first:%Y%m}_h{horizon}"
        folder = ctx.store.report_dir("predictions")
        forecast.to_csv(folder / f"{stem}.csv", index=False)
        forecast.to_parquet(folder / f"{stem}.parquet", index=False)
        ctx.state["forecast"] = forecast
        logger.info("Pronóstico de %d filas guardado en %s", len(forecast), folder / f"{stem}.csv")
        return {
            "horizon": horizon,
            "rows": len(forecast),
            "file": str(folder / f"{stem}.csv"),
            "total_by_period": {
                str(k.date()): float(v)
                for k, v in forecast.groupby(PERIOD_COLUMN)["prediccion"].sum().items()
            },
        }


class MonitorStep(PipelineStep):
    name: ClassVar[str] = "monitor"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        from sis_mlops.data.preprocessing import PERIOD_COLUMN
        from sis_mlops.features.feature_engineering import CALENDAR_FEATURES
        from sis_mlops.inference.predictor import resolve_model_dir
        from sis_mlops.monitoring.data_drift import DataDriftDetector
        from sis_mlops.monitoring.model_performance import assess_performance
        from sis_mlops.persistence.joblib_manager import load_bundle
        from sis_mlops.training.evaluator import compute_metrics

        config = ctx.config
        cfg = config.monitoring
        features, _ = ctx.features()
        bundle = load_bundle(resolve_model_dir(config))
        engineer = bundle.feature_engineer

        periods = sorted(features[PERIOD_COLUMN].unique())
        if len(periods) <= cfg.current_window_months:
            raise SisMlopsError("No hay meses suficientes para separar referencia y ventana actual")
        start = periods[-cfg.current_window_months]
        reference = features.loc[features[PERIOD_COLUMN] < start]
        current = features.loc[features[PERIOD_COLUMN] >= start]

        excluded = {*engineer.categorical_columns, *CALENDAR_FEATURES}
        numeric = [f for f in engineer.feature_names_ if f not in excluded]
        drift = DataDriftDetector(cfg).detect(reference, current, numeric)

        current_eval = current.copy()
        for column in engineer.categorical_columns:
            if engineer.config.include_group_features:
                current_eval[column] = pd.Categorical(
                    current_eval[column].astype(str), categories=engineer.categories_[column]
                )
        predicted = bundle.model.predict(engineer.matrix(current_eval))
        metrics = compute_metrics(current_eval[engineer.target_column], predicted)
        performance = assess_performance(
            metrics,
            bundle.metadata.get("test_metrics", {}),
            bundle.primary_metric,
            cfg.max_metric_degradation,
        )
        retrain_recommended = bool(drift["dataset_drift"] or performance["degraded"])
        report: dict[str, Any] = {
            "created_at": datetime.now(UTC).isoformat(),
            "model_version": bundle.metadata.get("registry_version"),
            "reference_window": {"start": str(pd.Timestamp(periods[0]).date()),
                                 "end": str(pd.Timestamp(start).date())},
            "current_window": {"start": str(pd.Timestamp(start).date()),
                               "end": str(pd.Timestamp(periods[-1]).date())},
            "data_drift": drift,
            "performance": performance,
            "retrain_recommended": retrain_recommended,
            "retrained": False,
        }  # fmt: skip
        logger.info(
            "Monitoreo: drift=%s (%.0f%% variables) | degradación=%s | reentrenar=%s",
            drift["dataset_drift"],
            drift["drift_share"] * 100,
            performance["degradation"],
            retrain_recommended,
        )
        if retrain_recommended and ctx.options.get("retrain"):
            from sis_mlops.pipelines.training_pipeline import build_training_pipeline

            logger.warning("Se dispara el reentrenamiento por monitoreo")
            retrain = build_training_pipeline(prepare=False, register=True)
            retrain.run(ctx)
            report["retrained"] = True
        ctx.store.save_report("monitoring", report)
        return report
