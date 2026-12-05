"""Validación de calidad de datos con reporte JSON.

Reglas: columnas requeridas, número mínimo de filas, proporción de nulos, objetivo numérico
y no negativo, duplicados por llave, periodos válidos, cobertura mínima de meses y
continuidad temporal. Las reglas de severidad ``error`` hacen fallar el pipeline si
``validation.fail_on_error`` es verdadero; las de severidad ``warning`` solo se reportan.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

Severity = Literal["error", "warning"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    detail: str
    value: Any = None


@dataclass
class ValidationReport:
    """Resultado de todas las reglas."""

    n_rows: int
    checks: list[CheckResult] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_errors": len(self.failed_checks),
            "n_warnings": len(self.warnings),
            "created_at": self.created_at,
            "checks": [asdict(c) for c in self.checks],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


class DataValidator:
    """Aplica las reglas de ``data.validation`` al dataset ingerido."""

    def __init__(self, config: AppConfig) -> None:
        self.columns = config.data.columns
        self.rules = config.data.validation

    def validate(self, data: pd.DataFrame) -> ValidationReport:
        report = ValidationReport(n_rows=len(data))
        add = report.checks.append
        cols = self.columns
        required = cols.source_columns

        missing = sorted(set(required) - set(data.columns))
        add(
            CheckResult(
                "columnas_requeridas",
                not missing,
                "error",
                f"Faltan: {missing}" if missing else "Todas presentes",
                missing,
            )
        )
        if missing:
            return report

        add(
            CheckResult(
                "filas_minimas",
                len(data) >= self.rules.min_rows,
                "error",
                f"{len(data)} filas (mínimo {self.rules.min_rows})",
                len(data),
            )
        )

        null_ratios = data[required].isna().mean().round(4).to_dict()
        too_many = {k: v for k, v in null_ratios.items() if v > self.rules.max_null_ratio}
        add(
            CheckResult(
                "proporcion_nulos",
                not too_many,
                "error",
                f"Columnas sobre {self.rules.max_null_ratio:.0%}: {too_many}"
                if too_many
                else "Dentro del límite",
                null_ratios,
            )
        )

        target = data[cols.target_column]
        numeric = pd.api.types.is_numeric_dtype(target)
        add(
            CheckResult(
                "objetivo_numerico", numeric, "error", f"dtype={target.dtype}", str(target.dtype)
            )
        )
        if numeric and not self.rules.allow_negative_target:
            negatives = int((target < 0).sum())
            add(
                CheckResult(
                    "objetivo_no_negativo",
                    negatives == 0,
                    "error",
                    f"{negatives} valores negativos",
                    negatives,
                )
            )

        keys = [cols.year_column, cols.month_column, *cols.group_columns]
        dup_ratio = float(data.duplicated(subset=keys).mean()) if len(data) else 0.0
        add(
            CheckResult(
                "duplicados",
                dup_ratio <= self.rules.max_duplicate_ratio,
                "error",
                f"{dup_ratio:.2%} de filas duplicadas por llave",
                round(dup_ratio, 6),
            )
        )

        years = pd.to_numeric(data[cols.year_column], errors="coerce")
        months = pd.to_numeric(data[cols.month_column], errors="coerce")
        bad_period = ~(years.between(1990, 2100) & months.between(1, 12))
        bad_ratio = float(bad_period.mean()) if len(data) else 0.0
        add(
            CheckResult(
                "periodos_validos",
                bad_ratio <= self.rules.max_null_ratio,
                "error",
                f"{int(bad_period.sum())} filas con año/mes inválido",
                int(bad_period.sum()),
            )
        )

        periods = pd.to_datetime(
            {"year": years[~bad_period], "month": months[~bad_period], "day": 1}
        ).dt.to_period("M")
        unique_periods = periods.drop_duplicates().sort_values()
        n_months = len(unique_periods)
        add(
            CheckResult(
                "cobertura_meses",
                n_months >= self.rules.min_months,
                "error",
                f"{n_months} meses (mínimo {self.rules.min_months})",
                n_months,
            )
        )

        if n_months:
            full = pd.period_range(unique_periods.min(), unique_periods.max(), freq="M")
            gaps = sorted(str(p) for p in set(full) - set(unique_periods))
            add(
                CheckResult(
                    "continuidad_temporal",
                    not gaps,
                    "warning",
                    f"Meses sin datos: {gaps}"
                    if gaps
                    else f"Continuo de {full.min()} a {full.max()}",
                    gaps,
                )
            )

        for check in report.checks:
            log = (
                logger.info
                if check.passed
                else (logger.error if check.severity == "error" else logger.warning)
            )
            log("  [%s] %s: %s", "OK" if check.passed else "FALLA", check.name, check.detail)
        return report

    def raise_if_failed(self, report: ValidationReport) -> None:
        if report.passed:
            return
        names = [c.name for c in report.failed_checks]
        if self.rules.fail_on_error:
            raise DataValidationError(f"La validación de datos falló: {names}", report.to_dict())
        logger.warning("La validación falló (%s) pero fail_on_error=false: se continúa", names)
