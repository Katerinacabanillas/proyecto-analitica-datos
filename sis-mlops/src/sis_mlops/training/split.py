"""Partición temporal train → validación → test y folds de ventana expansiva.

Nunca se parte al azar: en series de tiempo eso filtraría el futuro al entrenamiento.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, dict[str, str | int]]:
        def _info(frame: pd.DataFrame) -> dict[str, str | int]:
            return {
                "rows": len(frame),
                "start": str(frame[PERIOD_COLUMN].min().date()),
                "end": str(frame[PERIOD_COLUMN].max().date()),
            }

        return {
            "train": _info(self.train),
            "validation": _info(self.validation),
            "test": _info(self.test),
        }


def _periods(features: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(features[PERIOD_COLUMN].unique())


def temporal_split(
    features: pd.DataFrame, validation_months: int, test_months: int
) -> TemporalSplit:
    """Últimos ``test_months`` meses para test; los ``validation_months`` previos, validación."""
    periods = _periods(features)
    needed = validation_months + test_months + 1
    if len(periods) < needed:
        raise SisMlopsError(
            f"Hay {len(periods)} meses con variables; se necesitan al menos {needed} "
            "(entrenamiento + validación + test)"
        )
    test_start = periods[-test_months]
    val_start = periods[-(test_months + validation_months)]
    period = features[PERIOD_COLUMN]
    return TemporalSplit(
        train=features.loc[period < val_start],
        validation=features.loc[(period >= val_start) & (period < test_start)],
        test=features.loc[period >= test_start],
    )


def expanding_window_folds(
    features: pd.DataFrame, n_folds: int, fold_months: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Folds de ventana expansiva: el entrenamiento crece y se validan los meses siguientes."""
    periods = _periods(features)
    if len(periods) < n_folds * fold_months + fold_months:
        raise SisMlopsError(
            f"No hay meses suficientes ({len(periods)}) para {n_folds} folds de {fold_months}"
        )
    folds = []
    period = features[PERIOD_COLUMN]
    for fold in range(n_folds):
        end = len(periods) - (n_folds - fold - 1) * fold_months
        start = end - fold_months
        val_periods = periods[start:end]
        train = features.loc[period < val_periods[0]]
        validation = features.loc[(period >= val_periods[0]) & (period <= val_periods[-1])]
        folds.append((train, validation))
    return folds
