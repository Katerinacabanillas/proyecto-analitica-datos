"""Degradación del modelo: compara la métrica en la ventana reciente contra la de test.

Degradación relativa = (actual − referencia) / referencia (al revés si la métrica es
"mayor es mejor"). Si supera ``max_metric_degradation``, se recomienda reentrenar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sis_mlops.training.evaluator import HIGHER_IS_BETTER


def metric_degradation(current: float, reference: float, metric: str) -> float:
    if np.isnan(current) or np.isnan(reference) or reference == 0:
        return float("nan")
    if metric in HIGHER_IS_BETTER:
        return (reference - current) / abs(reference)
    return (current - reference) / abs(reference)


def assess_performance(
    current_metrics: dict[str, float],
    reference_metrics: dict[str, float],
    metric: str,
    max_degradation: float,
) -> dict[str, Any]:
    current = float(current_metrics.get(metric, float("nan")))
    reference = float(reference_metrics.get(metric, float("nan")))
    degradation = metric_degradation(current, reference, metric)
    return {
        "metric": metric,
        "reference_value": reference,
        "current_value": current,
        "degradation": None if np.isnan(degradation) else round(degradation, 4),
        "threshold": max_degradation,
        "degraded": bool(not np.isnan(degradation) and degradation > max_degradation),
        "current_metrics": current_metrics,
    }
