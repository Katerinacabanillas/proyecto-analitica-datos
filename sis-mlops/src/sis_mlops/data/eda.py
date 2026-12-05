"""Análisis exploratorio reproducible: resumen JSON, reporte Markdown y gráficos PNG.

Se ejecuta sobre el dataset ingerido (antes del preprocesamiento) para dejar evidencia de
los problemas de la fuente: variantes de escritura, vacíos, último mes incompleto y outliers.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN, normalize_text
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


class EdaAnalyzer:
    """Genera ``eda_summary.json``, ``eda_report.md`` y ``NN_<descripcion>.png``."""

    def __init__(self, config: AppConfig, output_dir: Path) -> None:
        self.columns = config.data.columns
        self.unknown = config.preprocessing.unknown_label
        self.output_dir = output_dir

    def run(self, raw: pd.DataFrame) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data = self._with_period(raw)
        target = self.columns.target_column
        groups = self.columns.group_columns

        monthly = data.groupby(PERIOD_COLUMN)[target].sum().sort_index()
        yearly = data.groupby(data[PERIOD_COLUMN].dt.year)[target].sum()
        spelling = {}
        for column in groups:
            labels = data[column].dropna().astype(str).unique()
            normalized: dict[str, list[str]] = {}
            for label in labels:
                normalized.setdefault(normalize_text(label, self.unknown), []).append(label)
            spelling[column] = {k: sorted(v) for k, v in normalized.items() if len(v) > 1}

        last_ratio = (
            float(monthly.iloc[-1] / monthly.iloc[-13:-1].median()) if len(monthly) > 12 else None
        )
        summary: dict[str, Any] = {
            "created_at": datetime.now(UTC).isoformat(),
            "n_rows": len(data),
            "period_min": str(monthly.index.min().date()),
            "period_max": str(monthly.index.max().date()),
            "n_months": len(monthly),
            "target_total": float(data[target].sum()),
            "target_by_year": {int(k): float(v) for k, v in yearly.items()},
            "n_unique_by_group": {c: int(data[c].nunique(dropna=False)) for c in groups},
            "target_by_group": {
                c: data.groupby(c, dropna=False)[target]
                .sum()
                .sort_values(ascending=False)
                .head(15)
                .round(0)
                .to_dict()
                for c in groups
            },
            "null_ratio": data[[*groups, target]].isna().mean().round(4).to_dict(),
            "spelling_variants": spelling,
            "last_month_ratio_vs_median": round(last_ratio, 3) if last_ratio else None,
            "monthly_describe": monthly.describe().round(2).to_dict(),
        }
        self._plots(data, monthly)
        (self.output_dir / "eda_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        (self.output_dir / "eda_report.md").write_text(self._markdown(summary), encoding="utf-8")
        logger.info("EDA generado en %s", self.output_dir)
        return summary

    def _with_period(self, raw: pd.DataFrame) -> pd.DataFrame:
        data = raw.copy()
        years = pd.to_numeric(data[self.columns.year_column], errors="coerce")
        months = pd.to_numeric(data[self.columns.month_column], errors="coerce")
        valid = years.between(1990, 2100) & months.between(1, 12)
        data = data.loc[valid].copy()
        data[PERIOD_COLUMN] = pd.to_datetime(
            {"year": years[valid].astype(int), "month": months[valid].astype(int), "day": 1}
        )
        data[self.columns.target_column] = pd.to_numeric(
            data[self.columns.target_column], errors="coerce"
        )
        return data

    def _plots(self, data: pd.DataFrame, monthly: pd.Series) -> None:
        target = self.columns.target_column
        out = self.output_dir

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(monthly.index, monthly.to_numpy() / 1e6, marker="o", markersize=3)
        ax.set_title("Atenciones mensuales totales")
        ax.set_ylabel("Millones de atenciones")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "01_tendencia_mensual.png", dpi=110)
        plt.close(fig)

        frame = monthly.to_frame("total")
        frame["anio"] = frame.index.year
        frame["mes"] = frame.index.month
        pivot = frame.pivot_table(index="mes", columns="anio", values="total")
        fig, ax = plt.subplots(figsize=(11, 4))
        (pivot / 1e6).plot(ax=ax, marker="o", markersize=3)
        ax.set_title("Estacionalidad: atenciones por mes y año")
        ax.set_xlabel("Mes")
        ax.set_ylabel("Millones")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "02_estacionalidad.png", dpi=110)
        plt.close(fig)

        for idx, column in enumerate(self.columns.group_columns, start=3):
            totals = data.groupby(column, dropna=False)[target].sum().sort_values().tail(25)
            fig, ax = plt.subplots(figsize=(9, max(3, 0.3 * len(totals))))
            (totals / 1e6).plot.barh(ax=ax, color="#3b6ea8")
            ax.set_title(f"Atenciones acumuladas por {column} (sin normalizar)")
            ax.set_xlabel("Millones")
            fig.tight_layout()
            fig.savefig(out / f"{idx:02d}_atenciones_por_{column}.png", dpi=110)
            plt.close(fig)

    @staticmethod
    def _markdown(summary: dict[str, Any]) -> str:
        lines = [
            "# Reporte de análisis exploratorio (EDA)",
            "",
            f"- Generado: {summary['created_at']}",
            f"- Filas (agregadas en la ingesta): {summary['n_rows']:,}",
            f"- Periodo: {summary['period_min']} a {summary['period_max']} "
            f"({summary['n_months']} meses)",
            f"- Total de atenciones: {summary['target_total']:,.0f}",
            "",
            "## Atenciones por año",
            "",
            "| Año | Atenciones |",
            "|---|---:|",
            *[f"| {y} | {v:,.0f} |" for y, v in summary["target_by_year"].items()],
            "",
            "## Calidad",
            "",
            f"- Proporción de nulos: `{summary['null_ratio']}`",
            f"- Último mes vs. mediana de 12 meses: {summary['last_month_ratio_vs_median']}"
            " (si es < 0,6 se considera incompleto y el preprocesamiento lo descarta)",
            "",
            "### Variantes de escritura detectadas",
            "",
        ]
        variants = summary["spelling_variants"]
        if any(variants.values()):
            for column, mapping in variants.items():
                for canonical, labels in mapping.items():
                    lines.append(f"- `{column}`: {labels} → `{canonical}`")
        else:
            lines.append("- Ninguna")
        lines += [
            "",
            "## Gráficos",
            "",
            "![Tendencia](01_tendencia_mensual.png)",
            "",
            "![Estacionalidad](02_estacionalidad.png)",
            "",
        ]
        return "\n".join(lines)
