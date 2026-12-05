"""Preprocesamiento: de la ingesta agregada a una serie mensual limpia por grupo.

Pasos (en orden):

1. Normalizar texto de los grupos (mayúsculas, espacios, tildes; vacíos → ``unknown_label``).
2. Construir ``periodo`` con año + mes y descartar filas inválidas (se reportan).
3. Re-agregar por periodo y grupo (``ÁNCASH`` y ``ANCASH`` pasan a ser una sola serie).
4. Excluir valores configurados (``preprocessing.exclude_values``).
5. Descartar el último mes si está incompleto (total < ratio × mediana de 12 meses).
6. Completar meses faltantes de cada serie con 0.
7. Recortar outliers por serie con IQR.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

PERIOD_COLUMN = "periodo"
_NULL_TOKENS = {"", "NAN", "NONE", "NULL", "<NA>", "N/A", "NA", "-"}


def normalize_text(value: Any, unknown_label: str, strip_accents: bool = True) -> str:
    """Normaliza una etiqueta: mayúsculas, sin espacios extra y, opcionalmente, sin tildes.

    La Ñ se conserva (es una letra, no una tilde).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return unknown_label
    text = " ".join(str(value).strip().upper().split())
    if text in _NULL_TOKENS:
        return unknown_label
    if strip_accents:
        text = text.replace("Ñ", "\0")
        text = "".join(
            ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
        )
        text = text.replace("\0", "Ñ")
    return text


@dataclass
class PreprocessingReport:
    rows_input: int = 0
    rows_output: int = 0
    invalid_period_rows: int = 0
    invalid_target_rows: int = 0
    excluded_rows: int = 0
    dropped_incomplete_period: str | None = None
    filled_missing_months: int = 0
    clipped_outliers: int = 0
    n_series: int = 0
    period_min: str | None = None
    period_max: str | None = None
    labels_by_column: dict[str, list[str]] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


class Preprocessor:
    """Convierte el dataset ingerido en ``periodo × grupos → objetivo`` limpio."""

    def __init__(self, config: AppConfig) -> None:
        self.columns = config.data.columns
        self.options = config.preprocessing

    @property
    def groups(self) -> list[str]:
        return self.columns.group_columns

    @property
    def target(self) -> str:
        return self.columns.target_column

    def run(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
        report = PreprocessingReport(rows_input=len(raw))
        data = self._normalize(raw)
        data = self._build_period(data, report)
        data = self._aggregate(data)
        data = self._exclude(data, report)
        data = self._drop_incomplete_last_month(data, report)
        data = self._fill_missing_months(data, report)
        data = self._clip_outliers(data, report)

        data = data.sort_values([*self.groups, PERIOD_COLUMN]).reset_index(drop=True)
        report.rows_output = len(data)
        report.n_series = int(data.groupby(self.groups, observed=True).ngroups)
        report.period_min = str(data[PERIOD_COLUMN].min().date())
        report.period_max = str(data[PERIOD_COLUMN].max().date())
        report.labels_by_column = {
            col: sorted(data[col].astype(str).unique().tolist()) for col in self.groups
        }
        logger.info(
            "Preprocesamiento: %d → %d filas, %d series, %s a %s",
            report.rows_input,
            report.rows_output,
            report.n_series,
            report.period_min,
            report.period_max,
        )
        return data, report

    # -------------------------------------------------------------------------
    def _normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        data = raw.copy()
        for column in self.groups:
            uniques = data[column].astype("object").unique()
            mapping = {
                u: normalize_text(u, self.options.unknown_label, self.options.strip_accents)
                for u in uniques
            }
            data[column] = data[column].astype("object").map(mapping)
        return data

    def _build_period(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        years = pd.to_numeric(data[self.columns.year_column], errors="coerce")
        months = pd.to_numeric(data[self.columns.month_column], errors="coerce")
        valid_period = years.between(1990, 2100) & months.between(1, 12)
        report.invalid_period_rows = int((~valid_period).sum())

        target = pd.to_numeric(data[self.target], errors="coerce")
        valid_target = target.notna() & (target >= 0)
        report.invalid_target_rows = int((valid_period & ~valid_target).sum())

        keep = valid_period & valid_target
        if (~keep).any():
            logger.warning(
                "Se descartan %d filas inválidas (periodo: %d, objetivo: %d)",
                int((~keep).sum()),
                report.invalid_period_rows,
                report.invalid_target_rows,
            )
        data = data.loc[keep].copy()
        data[self.target] = target[keep].astype(float)
        data[PERIOD_COLUMN] = pd.to_datetime(
            {"year": years[keep].astype(int), "month": months[keep].astype(int), "day": 1}
        )
        return data

    def _aggregate(self, data: pd.DataFrame) -> pd.DataFrame:
        return (
            data.groupby([PERIOD_COLUMN, *self.groups], observed=True)[self.target]
            .sum()
            .reset_index()
        )

    def _exclude(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        mask = pd.Series(False, index=data.index)
        for column, values in self.options.exclude_values.items():
            if column in data.columns:
                normalized = {
                    normalize_text(v, self.options.unknown_label, self.options.strip_accents)
                    for v in values
                }
                mask |= data[column].isin(normalized)
        report.excluded_rows = int(mask.sum())
        return data.loc[~mask]

    def _drop_incomplete_last_month(
        self, data: pd.DataFrame, report: PreprocessingReport
    ) -> pd.DataFrame:
        if not self.options.drop_incomplete_last_month or data.empty:
            return data
        totals = data.groupby(PERIOD_COLUMN)[self.target].sum().sort_index()
        if len(totals) < 13:
            return data
        last_period, last_total = totals.index[-1], float(totals.iloc[-1])
        reference = float(totals.iloc[-13:-1].median())
        threshold = self.options.incomplete_month_ratio * reference
        if last_total < threshold:
            logger.warning(
                "Último mes %s incompleto (%.0f < %.0f%% de la mediana %.0f): se descarta",
                last_period.date(),
                last_total,
                self.options.incomplete_month_ratio * 100,
                reference,
            )
            report.dropped_incomplete_period = str(last_period.date())
            return data.loc[data[PERIOD_COLUMN] != last_period]
        return data

    def _fill_missing_months(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        if not self.options.fill_missing_months or data.empty:
            return data
        last = data[PERIOD_COLUMN].max()
        frames = []
        for keys, series in data.groupby(self.groups, observed=True, sort=False):
            index = pd.date_range(series[PERIOD_COLUMN].min(), last, freq="MS")
            filled = (
                series.set_index(PERIOD_COLUMN)[[self.target]]
                .reindex(index, fill_value=0.0)
                .rename_axis(PERIOD_COLUMN)
                .reset_index()
            )
            key_values = keys if isinstance(keys, tuple) else (keys,)
            for column, value in zip(self.groups, key_values, strict=True):
                filled[column] = value
            frames.append(filled)
        result = pd.concat(frames, ignore_index=True)[[PERIOD_COLUMN, *self.groups, self.target]]
        report.filled_missing_months = len(result) - len(data)
        if report.filled_missing_months:
            logger.info("Meses completados con 0: %d", report.filled_missing_months)
        return result

    def _clip_outliers(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        if self.options.outliers.method == "none" or data.empty:
            return data
        factor = self.options.outliers.factor
        grouped = data.groupby(self.groups, observed=True)[self.target]
        q1 = grouped.transform(lambda s: s.quantile(0.25))
        q3 = grouped.transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        lower = (q1 - factor * iqr).clip(lower=0)
        upper = q3 + factor * iqr
        clipped = data[self.target].clip(lower=lower, upper=upper)
        report.clipped_outliers = int((clipped != data[self.target]).sum())
        if report.clipped_outliers:
            logger.info("Outliers recortados (IQR × %.1f): %d", factor, report.clipped_outliers)
        data = data.copy()
        data[self.target] = clipped
        return data
