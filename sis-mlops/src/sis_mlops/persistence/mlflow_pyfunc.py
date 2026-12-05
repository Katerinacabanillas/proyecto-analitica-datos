"""Envoltura ``mlflow.pyfunc`` del bundle: permite servir el modelo con ``mlflow models serve``.

Entrada: DataFrame con una columna ``horizon`` (se usa el máximo). Salida: pronóstico por
serie y mes, igual que la API.
"""

from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import pandas as pd


class SisForecastPyfunc(mlflow.pyfunc.PythonModel):  # type: ignore[name-defined]
    def load_context(self, context: Any) -> None:
        from pathlib import Path

        from sis_mlops.inference.predictor import Predictor
        from sis_mlops.persistence.joblib_manager import load_bundle

        self.predictor = Predictor(load_bundle(Path(context.artifacts["bundle"])))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        horizon = int(model_input["horizon"].max()) if "horizon" in model_input else 1
        return self.predictor.forecast(horizon=horizon)
