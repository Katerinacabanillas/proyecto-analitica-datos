"""Ingeniería de variables sin fuga de información (estilo scikit-learn: fit/transform).

Para el periodo *t* solo se usan valores observados hasta *t − horizonte*:

- ``lag_k``: valor de la serie en *t − k* (k ≥ horizonte).
- ``roll_mean_w`` / ``roll_std_w``: media y desvío móviles de *w* meses sobre la serie
  desplazada ``horizonte`` meses.
- ``ewm``: media exponencial; ``expanding_mean``: media histórica; ``momentum``:
  último valor / media móvil de 3 meses − 1.
- Calendario cíclico (seno/coseno del mes), año y mes.
- Grupos (región, nivel) como categóricas nativas, con categorías fijadas en ``fit``.

El transformador se persiste junto con el modelo: la inferencia usa exactamente las mismas
variables y categorías que el entrenamiento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import FeaturesConfig

logger = get_logger(__name__)

# Variables deterministas del calendario: cambian de distribución por construcción, así que
# no se usan para medir drift.
CALENDAR_FEATURES = ("month", "year", "month_sin", "month_cos")


class FeatureEngineer:
    """Construye la matriz de variables a partir de la serie mensual."""

    def __init__(
        self,
        config: FeaturesConfig,
        group_columns: list[str],
        target_column: str,
        categorical_columns: list[str] | None = None,
    ) -> None:
        self.config = config
        self.group_columns = list(group_columns)
        self.target_column = target_column
        self.categorical_columns = list(categorical_columns or [])
        self.feature_names_: list[str] = []
        self.categories_: dict[str, list[str]] = {}
        self.fitted_ = False

    # -------------------------------------------------------------------------
    @property
    def warmup_months(self) -> int:
        """Meses de historia necesarios para tener todas las variables."""
        windows = self.config.rolling_windows or [0]
        return max(*self.config.lags, self.config.horizon + max(windows) - 1)

    def fit(self, data: pd.DataFrame) -> FeatureEngineer:
        if self.config.include_group_features:
            self.categories_ = {
                col: sorted(data[col].astype(str).unique().tolist())
                for col in self.categorical_columns
            }
        self.feature_names_ = self._feature_columns()
        self.fitted_ = True
        logger.info("FeatureEngineer ajustado con %d variables", len(self.feature_names_))
        return self

    def transform(self, data: pd.DataFrame, drop_warmup: bool | None = None) -> pd.DataFrame:
        """Devuelve periodo, grupos, objetivo y variables, ordenado por serie y periodo."""
        if not self.fitted_:
            raise SisMlopsError("FeatureEngineer no está ajustado: llame primero a fit()")
        features = self._build(data)
        drop = self.config.drop_warmup if drop_warmup is None else drop_warmup
        if drop:
            features = features.loc[features["_n_obs"] >= self.warmup_months]
        features = features.drop(columns="_n_obs")
        return features.reset_index(drop=True)

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.fit(data).transform(data)

    def matrix(self, features: pd.DataFrame) -> pd.DataFrame:
        """Solo las columnas del modelo, en el orden del entrenamiento."""
        return features[self.feature_names_]

    # -------------------------------------------------------------------------
    def _feature_columns(self) -> list[str]:
        cfg = self.config
        names = [f"lag_{lag}" for lag in cfg.lags]
        for window in cfg.rolling_windows:
            names += [f"roll_mean_{window}", f"roll_std_{window}"]
        if cfg.ewm_alpha is not None:
            names.append("ewm")
        names.append("expanding_mean")
        if 3 in cfg.rolling_windows:
            names.append("momentum")
        if cfg.calendar_features:
            names += list(CALENDAR_FEATURES)
        if cfg.include_group_features:
            names += self.categorical_columns
        return names

    def _build(self, data: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        frame = (
            data[[PERIOD_COLUMN, *self.group_columns, self.target_column]]
            .sort_values([*self.group_columns, PERIOD_COLUMN])
            .reset_index(drop=True)
        )
        target = frame[self.target_column].astype(float)
        grouped = target.groupby([frame[c] for c in self.group_columns], sort=False)
        new: dict[str, pd.Series] = {}

        frame["_n_obs"] = grouped.cumcount()
        for lag in cfg.lags:
            new[f"lag_{lag}"] = grouped.shift(lag)

        base = grouped.shift(cfg.horizon)
        base_grouped = base.groupby([frame[c] for c in self.group_columns], sort=False)
        for window in cfg.rolling_windows:
            rolling = base_grouped.rolling(window, min_periods=1)
            new[f"roll_mean_{window}"] = rolling.mean().reset_index(
                level=list(range(len(self.group_columns))), drop=True
            )
            new[f"roll_std_{window}"] = rolling.std().reset_index(
                level=list(range(len(self.group_columns))), drop=True
            )
        if cfg.ewm_alpha is not None:
            new["ewm"] = base_grouped.transform(lambda s: s.ewm(alpha=cfg.ewm_alpha).mean())
        new["expanding_mean"] = base_grouped.transform(lambda s: s.expanding().mean())
        if 3 in cfg.rolling_windows:
            denom = new["roll_mean_3"].replace(0, np.nan)
            new["momentum"] = (base / denom - 1).fillna(0.0)

        if cfg.calendar_features:
            month = frame[PERIOD_COLUMN].dt.month
            new["month"] = month.astype(float)
            new["year"] = frame[PERIOD_COLUMN].dt.year.astype(float)
            new["month_sin"] = np.sin(2 * np.pi * month / 12)
            new["month_cos"] = np.cos(2 * np.pi * month / 12)

        frame = pd.concat([frame, pd.DataFrame(new, index=frame.index)], axis=1)
        if cfg.include_group_features:
            for col in self.categorical_columns:
                categories = self.categories_.get(col) or sorted(frame[col].astype(str).unique())
                frame[col] = pd.Categorical(frame[col].astype(str), categories=categories)
        return frame
