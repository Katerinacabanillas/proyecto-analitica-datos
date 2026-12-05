"""Drift de datos: PSI (Population Stability Index) + prueba de Kolmogorov-Smirnov.

Una variable tiene drift si PSI > ``psi_threshold`` **y** p-valor KS < ``ks_pvalue_threshold``.
Se exigen ambas: con miles de filas el KS declara significativas diferencias mínimas, y el
PSI aporta el tamaño del cambio.
El dataset tiene drift si la proporción de variables con drift supera
``drift_share_threshold``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sis_mlops.settings import MonitoringConfig


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI con cortes por cuantiles de la referencia."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    eps = 1e-6
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drift: bool


class DataDriftDetector:
    def __init__(self, config: MonitoringConfig) -> None:
        self.config = config

    def detect(
        self, reference: pd.DataFrame, current: pd.DataFrame, features: list[str]
    ) -> dict[str, Any]:
        results: list[FeatureDrift] = []
        for feature in features:
            if feature not in reference or not pd.api.types.is_numeric_dtype(reference[feature]):
                continue
            ref = reference[feature].to_numpy(dtype=float)
            cur = current[feature].to_numpy(dtype=float)
            psi = population_stability_index(ref, cur)
            ref_clean, cur_clean = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
            if len(ref_clean) and len(cur_clean):
                ks = stats.ks_2samp(ref_clean, cur_clean)
                ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
            else:
                ks_stat, ks_p = float("nan"), 1.0
            drift = bool(
                not np.isnan(psi)
                and psi > self.config.psi_threshold
                and ks_p < self.config.ks_pvalue_threshold
            )
            results.append(FeatureDrift(feature, round(psi, 4), round(ks_stat, 4), ks_p, drift))
        share = float(np.mean([r.drift for r in results])) if results else 0.0
        return {
            "n_features": len(results),
            "n_drifted": sum(r.drift for r in results),
            "drift_share": round(share, 4),
            "dataset_drift": share > self.config.drift_share_threshold,
            "features": [asdict(r) for r in results],
        }
