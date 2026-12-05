"""Métricas de regresión, baselines y evaluación del holdout.

La métrica principal es WAPE = Σ|y − ŷ| / Σ|y|: robusta a la escala y a series pequeñas.
Se compara siempre contra dos baselines: *naive* (último valor conocido) y *seasonal naive*
(mismo mes del año anterior). Un modelo que no les gana no aporta valor.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

ACTUAL_COLUMN = "real"
PREDICTION_COLUMN = "prediccion"
NAIVE_COLUMN = "naive"
SEASONAL_NAIVE_COLUMN = "seasonal_naive"
HIGHER_IS_BETTER = {"r2"}


# =============================================================================
# Métricas
# =============================================================================
def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y: np.ndarray, p: np.ndarray) -> float:
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask]))) if mask.any() else float("nan")


def smape(y: np.ndarray, p: np.ndarray) -> float:
    denom = np.abs(y) + np.abs(p)
    mask = denom != 0
    return float(np.mean(2 * np.abs(y[mask] - p[mask]) / denom[mask])) if mask.any() else 0.0


def wape(y: np.ndarray, p: np.ndarray) -> float:
    total = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / total) if total else float("nan")


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot) if ss_tot else float("nan")


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "mae": mae, "rmse": rmse, "mape": mape, "smape": smape, "wape": wape, "r2": r2,
}  # fmt: skip


def compute_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = ~(np.isnan(y) | np.isnan(p))
    return {name: round(fn(y[mask], p[mask]), 6) for name, fn in METRICS.items()}


def is_better(new: float, current: float, metric: str, tolerance: float = 0.0) -> bool:
    """``True`` si ``new`` mejora a ``current`` al menos en ``tolerance`` (relativo)."""
    if np.isnan(new):
        return False
    if current is None or np.isnan(current):
        return True
    if metric in HIGHER_IS_BETTER:
        return new > current * (1 + tolerance) if current > 0 else new > current
    return new < current * (1 - tolerance)


# =============================================================================
# Baselines
# =============================================================================
def add_baselines(
    holdout: pd.DataFrame,
    monthly: pd.DataFrame,
    group_columns: list[str],
    target_column: str,
    horizon: int = 1,
) -> pd.DataFrame:
    """Agrega las predicciones *naive* y *seasonal naive* al holdout."""
    history = monthly[[PERIOD_COLUMN, *group_columns, target_column]].copy()
    for column in group_columns:
        history[column] = history[column].astype(str)
    shifted = []
    for name, months in ((NAIVE_COLUMN, horizon), (SEASONAL_NAIVE_COLUMN, 12)):
        frame = history.rename(columns={target_column: name})
        frame[PERIOD_COLUMN] = frame[PERIOD_COLUMN] + pd.DateOffset(months=months)
        shifted.append(frame)
    result = holdout.copy()
    for column in group_columns:
        result[column] = result[column].astype(str)
    for frame in shifted:
        result = result.merge(frame, on=[PERIOD_COLUMN, *group_columns], how="left")
    return result


# =============================================================================
# Evaluación
# =============================================================================
class ModelEvaluator:
    """Métricas globales, por grupo y contra baselines, más gráficos del holdout."""

    def __init__(self, group_columns: list[str], primary_metric: str, output_dir: Path) -> None:
        self.group_columns = group_columns
        self.primary_metric = primary_metric
        self.output_dir = output_dir

    def evaluate(
        self, holdout: pd.DataFrame, feature_importance: pd.Series | None = None
    ) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        y = holdout[ACTUAL_COLUMN]
        models = {"modelo": compute_metrics(y, holdout[PREDICTION_COLUMN])}
        for baseline in (NAIVE_COLUMN, SEASONAL_NAIVE_COLUMN):
            if baseline in holdout and holdout[baseline].notna().any():
                models[baseline] = compute_metrics(y, holdout[baseline])

        metric = self.primary_metric
        baseline_scores = {k: v[metric] for k, v in models.items() if k != "modelo"}
        best_baseline = (
            min(baseline_scores, key=lambda k: baseline_scores[k]) if baseline_scores else None
        )
        improvement = None
        if best_baseline and baseline_scores[best_baseline]:
            improvement = 1 - models["modelo"][metric] / baseline_scores[best_baseline]

        by_group = self.metrics_by_group(holdout)
        by_group.to_csv(self.output_dir / "metrics_by_group.csv", index=False)
        self._plots(holdout, feature_importance)

        report: dict[str, Any] = {
            "created_at": datetime.now(UTC).isoformat(),
            "primary_metric": metric,
            "test_rows": len(holdout),
            "test_start": str(holdout[PERIOD_COLUMN].min().date()),
            "test_end": str(holdout[PERIOD_COLUMN].max().date()),
            "metrics": models,
            "best_baseline": best_baseline,
            "improvement_vs_best_baseline": round(improvement, 4)
            if improvement is not None
            else None,
            "beats_baselines": improvement is not None and improvement > 0,
            "worst_groups": by_group.head(10).to_dict(orient="records"),
        }
        (self.output_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        logger.info(
            "Evaluación: %s modelo=%.4f | mejor baseline (%s)=%s | mejora=%s",
            metric,
            models["modelo"][metric],
            best_baseline,
            f"{baseline_scores[best_baseline]:.4f}" if best_baseline else "-",
            f"{improvement:.1%}" if improvement is not None else "-",
        )
        return report

    def metrics_by_group(self, holdout: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for keys, frame in holdout.groupby(self.group_columns, observed=True):
            key_values = keys if isinstance(keys, tuple) else (keys,)
            row: dict[str, Any] = dict(zip(self.group_columns, key_values, strict=True))
            row["total_real"] = float(frame[ACTUAL_COLUMN].sum())
            row.update(compute_metrics(frame[ACTUAL_COLUMN], frame[PREDICTION_COLUMN]))
            rows.append(row)
        table = pd.DataFrame(rows)
        ascending = self.primary_metric in HIGHER_IS_BETTER
        return table.sort_values(self.primary_metric, ascending=ascending).reset_index(drop=True)

    def _plots(self, holdout: pd.DataFrame, importance: pd.Series | None) -> None:
        out = self.output_dir
        totals = holdout.groupby(PERIOD_COLUMN)[
            [
                c
                for c in (ACTUAL_COLUMN, PREDICTION_COLUMN, NAIVE_COLUMN, SEASONAL_NAIVE_COLUMN)
                if c in holdout
            ]
        ].sum(min_count=1)
        fig, ax = plt.subplots(figsize=(10, 4))
        for column, style in zip(totals.columns, ["-o", "-s", ":", "--"], strict=False):
            ax.plot(totals.index, totals[column] / 1e6, style, label=column, markersize=4)
        ax.set_title("Test: atenciones totales reales vs. predichas")
        ax.set_ylabel("Millones")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "real_vs_predicho.png", dpi=110)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(holdout[ACTUAL_COLUMN], holdout[PREDICTION_COLUMN], s=8, alpha=0.5)
        limit = float(max(holdout[ACTUAL_COLUMN].max(), holdout[PREDICTION_COLUMN].max()))
        ax.plot([0, limit], [0, limit], "r--", linewidth=1)
        ax.set_xlabel("Real")
        ax.set_ylabel("Predicho")
        ax.set_title("Dispersión por serie y mes (test)")
        fig.tight_layout()
        fig.savefig(out / "dispersion_real_predicho.png", dpi=110)
        plt.close(fig)

        if importance is not None and not importance.empty:
            top = importance.sort_values().tail(20)
            fig, ax = plt.subplots(figsize=(8, 6))
            top.plot.barh(ax=ax, color="#3b6ea8")
            ax.set_title("Importancia de variables")
            fig.tight_layout()
            fig.savefig(out / "importancia_variables.png", dpi=110)
            plt.close(fig)
