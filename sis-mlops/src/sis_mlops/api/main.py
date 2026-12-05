"""API REST de pronóstico (FastAPI).

Endpoints: ``GET /health``, ``GET /model/info``, ``POST /predict`` y ``POST /model/reload``.
Si ``API_KEY`` está definida, ``/model/reload`` exige el encabezado ``X-API-Key``.

Este módulo NO usa ``from __future__ import annotations``: FastAPI necesita evaluar las
anotaciones de las dependencias en tiempo de ejecución.
"""

import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, HTTPException, status

from sis_mlops import __version__
from sis_mlops.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from sis_mlops.data.preprocessing import PERIOD_COLUMN
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.inference.predictor import FORECAST_COLUMN, Predictor
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings, get_config, get_settings

logger = get_logger(__name__)

HTTP_422 = 422  # el nombre de la constante cambió entre versiones de Starlette


class ModelService:
    """Mantiene el predictor cargado en memoria; permite recargarlo sin reiniciar."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._predictor: Predictor | None = None
        self._lock = threading.Lock()
        self.last_error: str | None = None

    def load(self) -> bool:
        with self._lock:
            try:
                self._predictor = Predictor.from_config(self.config)
                self.last_error = None
                logger.info("Modelo cargado: %s", self.version)
                return True
            except SisMlopsError as exc:
                self.last_error = str(exc)
                logger.warning("No se pudo cargar el modelo: %s", exc)
                return False

    @property
    def loaded(self) -> bool:
        return self._predictor is not None

    @property
    def version(self) -> str | None:
        if self._predictor is None:
            return None
        return self._predictor.bundle.metadata.get("registry_version") or "sin-registro"

    @property
    def predictor(self) -> Predictor:
        if self._predictor is None:
            raise ModelNotFoundError(self.last_error or "No hay un modelo cargado")
        return self._predictor


def create_app(
    config: AppConfig | None = None,
    settings: EnvSettings | None = None,
) -> FastAPI:
    config = config or get_config()
    settings = settings or get_settings()
    service = ModelService(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.load()
        yield

    app = FastAPI(
        title=config.api.title,
        version=__version__,
        description="Pronóstico recursivo de atenciones mensuales del SIS por región y nivel.",
        lifespan=lifespan,
    )
    app.state.model_service = service

    def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = settings.api_key.get_secret_value() if settings.api_key else None
        if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key inválida o ausente")

    def require_model() -> Predictor:
        try:
            return service.predictor
        except ModelNotFoundError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    @app.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if service.loaded else "degraded",
            model_loaded=service.loaded,
            model_version=service.version,
            environment=settings.sis_env,
            version=__version__,
        )

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["modelo"])
    def model_info(predictor: Predictor = Depends(require_model)) -> ModelInfoResponse:
        return ModelInfoResponse(**predictor.info())

    @app.post("/predict", response_model=PredictResponse, tags=["prediccion"])
    def predict(
        request: PredictRequest, predictor: Predictor = Depends(require_model)
    ) -> PredictResponse:
        horizon = request.horizon or config.inference.default_horizon
        if horizon > config.inference.max_horizon:
            raise HTTPException(
                HTTP_422,
                f"El horizonte máximo es {config.inference.max_horizon}",
            )
        unknown = set(request.filters or {}) - set(predictor.group_columns)
        if unknown:
            raise HTTPException(
                HTTP_422,
                f"Filtros desconocidos: {sorted(unknown)}. Válidos: {predictor.group_columns}",
            )
        forecast = predictor.forecast(horizon, filters=request.filters)
        totals = forecast.groupby(PERIOD_COLUMN)[FORECAST_COLUMN].sum()
        forecast[PERIOD_COLUMN] = forecast[PERIOD_COLUMN].dt.strftime("%Y-%m")
        items = [PredictionItem(**row) for row in forecast.to_dict(orient="records")]
        return PredictResponse(
            model_version=service.version,
            horizon=horizon,
            generated_at=datetime.now(UTC).isoformat(),
            n_rows=len(items),
            totals_by_period={f"{k:%Y-%m}": float(v) for k, v in totals.items()},
            predictions=items,
        )

    @app.post(
        "/model/reload",
        response_model=ReloadResponse,
        tags=["modelo"],
        dependencies=[Depends(verify_api_key)],
    )
    def reload_model() -> ReloadResponse:
        ok = service.load()
        return ReloadResponse(
            reloaded=ok,
            model_version=service.version,
            detail="Modelo recargado" if ok else (service.last_error or "Error al recargar"),
        )

    return app


def __getattr__(name: str) -> FastAPI:
    """``uvicorn sis_mlops.api.main:app`` crea la app de forma perezosa."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
