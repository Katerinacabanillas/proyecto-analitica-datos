"""Esquemas Pydantic de la API (``...Request`` / ``...Response``)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = Field(description="ok si hay un modelo cargado; degraded si no")
    model_loaded: bool
    model_version: str | None = None
    environment: str
    version: str


class ModelInfoResponse(BaseModel):
    registry_version: str | None = None
    algorithm: str | None = None
    trained_at: str | None = None
    primary_metric: str
    test_metrics: dict[str, float]
    features: list[str]
    group_columns: list[str]
    history_end: str
    n_series: int
    groups: dict[str, list[str]]
    excluded_from_output: dict[str, list[str]]


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"horizon": 3, "filters": {"region": ["LIMA", "CUSCO"], "nivel_eess": ["I"]}}
        }
    )

    horizon: int | None = Field(default=None, ge=1, description="Meses a pronosticar")
    filters: dict[str, list[str]] | None = Field(
        default=None, description="Valores por columna de grupo (región, nivel_eess)"
    )


class PredictionItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    periodo: str
    prediccion: float
    paso: int


class PredictResponse(BaseModel):
    model_version: str | None
    horizon: int
    generated_at: str
    n_rows: int
    totals_by_period: dict[str, float]
    predictions: list[PredictionItem]


class ReloadResponse(BaseModel):
    reloaded: bool
    model_version: str | None
    detail: str


class ErrorResponse(BaseModel):
    detail: str
    extra: dict[str, Any] | None = None
