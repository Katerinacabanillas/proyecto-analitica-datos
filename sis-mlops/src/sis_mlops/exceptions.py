"""Jerarquía de excepciones de dominio del proyecto.

La CLI captura ``SisMlopsError``, registra el mensaje y termina con código 1 sin traza.
Al envolver un error externo siempre se usa ``raise ... from exc``.
"""

from __future__ import annotations

from typing import Any


class SisMlopsError(Exception):
    """Base de todas las excepciones del proyecto."""


class ConfigurationError(SisMlopsError):
    """Configuración inválida o incompleta (YAML, .env)."""


class DataSourceError(SisMlopsError):
    """No se pudo leer la fuente de datos (MinIO o disco local)."""


class DataValidationError(SisMlopsError):
    """Los datos no cumplen las reglas de calidad. Lleva el reporte de validación."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


class ModelNotFoundError(SisMlopsError):
    """No existe un modelo entrenado o la versión solicitada del registro."""


class PipelineError(SisMlopsError):
    """Falla de una etapa del pipeline. Conserva la etapa y la excepción original."""

    def __init__(self, step: str, original: BaseException) -> None:
        super().__init__(f"Falló la etapa '{step}': {original}")
        self.step = step
        self.original = original
