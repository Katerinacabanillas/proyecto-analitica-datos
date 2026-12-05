"""Pruebas de variables, partición temporal, estrategias, métricas, registro y drift."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.exceptions import ConfigurationError, ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.monitoring.data_drift import population_stability_index
from sis_mlops.monitoring.model_performance import metric_degradation
from sis_mlops.persistence.model_registry import LocalModelRegistry, should_promote
from sis_mlops.settings import FeaturesConfig, HyperparametersConfig
from sis_mlops.training.evaluator import add_baselines, compute_metrics, is_better
from sis_mlops.training.split import expanding_window_folds, temporal_split
from sis_mlops.training.trainer import ModelFactory


@pytest.fixture
def monthly() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    periods = pd.date_range("2019-01-01", periods=48, freq="MS")
    frames = []
    for region, level in [("LIMA", 1000.0), ("CUSCO", 300.0)]:
        values = level * (1 + 0.01 * np.arange(48)) * rng.normal(1, 0.02, 48)
        frames.append(pd.DataFrame({PERIOD_COLUMN: periods, "region": region,
                                    "nivel_eess": "I", "atenciones": values}))  # fmt: skip
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def engineer() -> FeatureEngineer:
    return FeatureEngineer(
        FeaturesConfig(), ["region", "nivel_eess"], "atenciones", ["region", "nivel_eess"]
    )


def test_features_have_no_leakage(monthly: pd.DataFrame, engineer: FeatureEngineer) -> None:
    features = engineer.fit_transform(monthly)
    lima = monthly[monthly["region"] == "LIMA"].set_index(PERIOD_COLUMN)["atenciones"]
    row = features[(features["region"] == "LIMA")].iloc[5]
    period = row[PERIOD_COLUMN]
    previous = lima.loc[: period - pd.DateOffset(months=1)]
    assert row["lag_1"] == pytest.approx(previous.iloc[-1])
    assert row["lag_12"] == pytest.approx(previous.iloc[-12])
    assert row["roll_mean_3"] == pytest.approx(previous.iloc[-3:].mean())
    assert row["expanding_mean"] == pytest.approx(previous.mean())


def test_features_drop_warmup_and_keep_categories(
    monthly: pd.DataFrame, engineer: FeatureEngineer
) -> None:
    features = engineer.fit_transform(monthly)
    assert features.groupby("region", observed=True).size().eq(48 - engineer.warmup_months).all()
    assert (
        not features[engineer.feature_names_]
        .drop(columns=["region", "nivel_eess"])
        .isna()
        .any()
        .any()
    )
    assert isinstance(features["region"].dtype, pd.CategoricalDtype)
    assert engineer.categories_["region"] == ["CUSCO", "LIMA"]


def test_temporal_split_is_ordered(monthly: pd.DataFrame, engineer: FeatureEngineer) -> None:
    features = engineer.fit_transform(monthly)
    split = temporal_split(features, validation_months=6, test_months=6)
    assert split.train[PERIOD_COLUMN].max() < split.validation[PERIOD_COLUMN].min()
    assert split.validation[PERIOD_COLUMN].max() < split.test[PERIOD_COLUMN].min()
    assert split.test[PERIOD_COLUMN].nunique() == 6


def test_expanding_window_folds(monthly: pd.DataFrame, engineer: FeatureEngineer) -> None:
    features = engineer.fit_transform(monthly)
    folds = expanding_window_folds(features, n_folds=3, fold_months=4)
    assert len(folds) == 3
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    for train, valid in folds:
        assert train[PERIOD_COLUMN].max() < valid[PERIOD_COLUMN].min()


def test_metrics() -> None:
    metrics = compute_metrics([100, 200, 0], [110, 190, 0])
    assert metrics["wape"] == pytest.approx(20 / 300, abs=1e-6)
    assert metrics["mae"] == pytest.approx(20 / 3, abs=1e-6)
    assert metrics["mape"] == pytest.approx(0.075)  # ignora el real = 0
    assert is_better(0.04, 0.05, "wape")
    assert not is_better(0.049, 0.05, "wape", tolerance=0.05)
    assert is_better(0.95, 0.9, "r2")


def test_promotion_rules() -> None:
    assert should_promote(0.08, None, "wape")
    assert should_promote(0.04, 0.05, "wape")
    assert not should_promote(0.06, 0.05, "wape")


def test_baselines(monthly: pd.DataFrame) -> None:
    holdout = monthly[monthly[PERIOD_COLUMN] >= "2022-07-01"][
        [PERIOD_COLUMN, "region", "nivel_eess"]
    ]
    result = add_baselines(holdout, monthly, ["region", "nivel_eess"], "atenciones")
    lima = monthly[monthly["region"] == "LIMA"].set_index(PERIOD_COLUMN)["atenciones"]
    first = result[result["region"] == "LIMA"].iloc[0]
    assert first["naive"] == pytest.approx(lima.loc["2022-06-01"])
    assert first["seasonal_naive"] == pytest.approx(lima.loc["2021-07-01"])


@pytest.mark.parametrize("algorithm", ["xgboost", "random_forest"])
def test_strategies_fit_and_predict(
    algorithm: str,
    monthly: pd.DataFrame,
    engineer: FeatureEngineer,
    hyperparameters: HyperparametersConfig,
    tmp_path: Path,
) -> None:
    features = engineer.fit_transform(monthly)
    split = temporal_split(features, 6, 6)
    params = hyperparameters.for_algorithm(algorithm).params
    strategy = ModelFactory.create(algorithm, params, early_stopping_rounds=10)
    strategy.fit(
        engineer.matrix(split.train), split.train["atenciones"],
        engineer.matrix(split.validation), split.validation["atenciones"],
    )  # fmt: skip
    predictions = strategy.predict(engineer.matrix(split.test))
    assert len(predictions) == len(split.test)
    assert (predictions >= 0).all()
    assert compute_metrics(split.test["atenciones"], predictions)["wape"] < 0.3
    assert set(strategy.feature_importance().index) == set(engineer.feature_names_)
    native = strategy.save_native(tmp_path / "model")
    assert (native is not None) == (algorithm == "xgboost")


def test_log1p_target_transform(monthly: pd.DataFrame, engineer: FeatureEngineer,
                                hyperparameters: HyperparametersConfig) -> None:  # fmt: skip
    features = engineer.fit_transform(monthly)
    strategy = ModelFactory.create(
        "xgboost", hyperparameters.for_algorithm("xgboost").params, target_transform="log1p"
    )
    strategy.fit(engineer.matrix(features), features["atenciones"])
    predictions = strategy.predict(engineer.matrix(features))
    assert predictions.mean() == pytest.approx(features["atenciones"].mean(), rel=0.2)


def test_factory_rejects_unknown_algorithm() -> None:
    with pytest.raises(ConfigurationError):
        ModelFactory.create("lightgbm", {})


def _fake_model_dir(root: Path, wape: float) -> Path:
    root.mkdir(parents=True)
    (root / "model.joblib").write_bytes(b"x")
    (root / "metadata.json").write_text(
        json.dumps({"algorithm": "xgboost", "test_metrics": {"wape": wape}}), encoding="utf-8"
    )
    return root


def test_local_registry_champion_challenger(tmp_path: Path) -> None:
    registry = LocalModelRegistry(tmp_path / "registry")
    with pytest.raises(ModelNotFoundError):
        registry.champion_dir()

    first = registry.register(_fake_model_dir(tmp_path / "m1", 0.05), "wape")
    worse = registry.register(_fake_model_dir(tmp_path / "m2", 0.07), "wape")
    better = registry.register(_fake_model_dir(tmp_path / "m3", 0.04), "wape")
    assert (first.version, first.promoted) == ("v0001", True)
    assert (worse.version, worse.promoted) == ("v0002", False)
    assert (better.version, better.promoted) == ("v0003", True)
    assert registry.champion == "v0003"

    assert registry.promote("2") == "v0002"
    statuses = {v["version"]: v["status"] for v in registry.list_versions()}
    assert statuses == {"v0001": "archived", "v0002": "champion", "v0003": "archived"}
    with pytest.raises(ModelNotFoundError):
        registry.promote("v0099")


def test_drift_metrics() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 5000)
    assert population_stability_index(reference, rng.normal(0, 1, 5000)) < 0.05
    assert population_stability_index(reference, rng.normal(2, 1, 5000)) > 0.2
    assert metric_degradation(0.06, 0.05, "wape") == pytest.approx(0.2)
    assert metric_degradation(0.8, 1.0, "r2") == pytest.approx(0.2)
