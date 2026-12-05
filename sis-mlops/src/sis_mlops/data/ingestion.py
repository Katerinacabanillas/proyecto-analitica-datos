"""Ingesta escalable desde la capa Silver (patrones Repository + Factory).

La capa Silver tiene decenas de millones de filas, todas en texto. Para no cargarlas en
memoria, cada Parquet se lee con **proyección de columnas** (solo año, mes, grupos y
objetivo) y se **pre-agrega por mes** antes de concatenar. El resultado (~decenas de miles
de filas) se vuelve a agregar al final porque un mismo mes puede estar en varios archivos.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings

logger = get_logger(__name__)

PARQUET_SUFFIX = ".parquet"


# =============================================================================
# Repository
# =============================================================================
class DataRepository(Protocol):
    """Contrato de una fuente de archivos Parquet."""

    description: str

    def list_files(self) -> list[str]: ...

    def read_file(self, name: str, columns: list[str] | None) -> pd.DataFrame: ...


class LocalParquetRepository:
    """Parquet en disco local (simula la capa Silver para desarrollo y pruebas)."""

    def __init__(self, root: Path, pattern: str = "**/*.parquet") -> None:
        self.root = root
        self.pattern = pattern
        self.description = f"local:{root}"

    def list_files(self) -> list[str]:
        if not self.root.is_dir():
            raise DataSourceError(
                f"No existe la carpeta de origen {self.root}. Ejecute primero: python main.py seed"
            )
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.glob(self.pattern)
            if p.is_file() and p.suffix == PARQUET_SUFFIX
        )

    def read_file(self, name: str, columns: list[str] | None) -> pd.DataFrame:
        try:
            return pd.read_parquet(self.root / name, columns=columns)
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer {name}: {exc}") from exc


class MinioParquetRepository:
    """Parquet en MinIO (bucket/prefijo de la capa Silver)."""

    def __init__(self, storage: MinioStorage, bucket: str, prefix: str) -> None:
        self.storage = storage
        self.bucket = bucket
        self.prefix = prefix
        self.description = f"minio:{bucket}/{prefix}"

    def list_files(self) -> list[str]:
        return sorted(self.storage.list_objects(self.bucket, self.prefix, PARQUET_SUFFIX))

    def read_file(self, name: str, columns: list[str] | None) -> pd.DataFrame:
        data = self.storage.read_bytes(self.bucket, name)
        try:
            return pd.read_parquet(io.BytesIO(data), columns=columns)
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer {name}: {exc}") from exc


def build_repository(config: AppConfig, settings: EnvSettings) -> DataRepository:
    """Factory: crea el repositorio según ``data.source``."""
    if config.data.source == "minio":
        storage = MinioStorage(settings)
        return MinioParquetRepository(storage, config.data.minio.bucket, config.data.minio.prefix)
    return LocalParquetRepository(config.paths.source, config.data.local.pattern)


# =============================================================================
# Ingesta
# =============================================================================
@dataclass
class IngestionReport:
    """Resumen serializable de la ingesta."""

    source: str
    n_files: int = 0
    rows_read: int = 0
    rows_output: int = 0
    invalid_target_rows: int = 0
    columns: list[str] = field(default_factory=list)
    period_min: str | None = None
    period_max: str | None = None
    duration_seconds: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


class DataIngestor:
    """Lee todos los Parquet del repositorio con proyección y pre-agregación."""

    def __init__(self, config: AppConfig, repository: DataRepository) -> None:
        self.columns = config.data.columns
        self.ingestion = config.data.ingestion
        self.repository = repository

    @property
    def _keys(self) -> list[str]:
        return [self.columns.year_column, self.columns.month_column, *self.columns.group_columns]

    def run(self) -> tuple[pd.DataFrame, IngestionReport]:
        start = time.perf_counter()
        report = IngestionReport(source=self.repository.description)
        files = self.repository.list_files()
        if not files:
            raise DataSourceError(f"No hay archivos Parquet en {self.repository.description}")
        logger.info("Ingesta de %d archivos desde %s", len(files), self.repository.description)

        wanted = self.columns.source_columns if self.ingestion.select_columns else None
        parts: list[pd.DataFrame] = []
        for index, name in enumerate(files, start=1):
            frame = self.repository.read_file(name, wanted)
            self._check_columns(frame, name)
            report.rows_read += len(frame)
            frame, invalid = self._prepare(frame)
            report.invalid_target_rows += invalid
            parts.append(self._aggregate(frame) if self.ingestion.aggregate_on_read else frame)
            if index % 50 == 0 or index == len(files):
                logger.info(
                    "  %d/%d archivos leídos (%d filas)", index, len(files), report.rows_read
                )

        data = pd.concat(parts, ignore_index=True)
        data = self._aggregate(data) if self.ingestion.aggregate_on_read else data
        report.n_files = len(files)
        report.rows_output = len(data)
        report.columns = list(data.columns)
        periods = (
            data[self.columns.year_column].astype(str)
            + "-"
            + data[self.columns.month_column].astype(str).str.zfill(2)
        )
        report.period_min, report.period_max = str(periods.min()), str(periods.max())
        report.duration_seconds = round(time.perf_counter() - start, 2)
        logger.info(
            "Ingesta completa: %d filas leídas → %d filas agregadas (%d objetivos inválidos)",
            report.rows_read,
            report.rows_output,
            report.invalid_target_rows,
        )
        return data, report

    def _check_columns(self, frame: pd.DataFrame, name: str) -> None:
        missing = set(self.columns.source_columns) - set(frame.columns)
        if missing:
            raise DataSourceError(f"Al archivo {name} le faltan columnas: {sorted(missing)}")

    def _prepare(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Convierte el objetivo (texto en Silver) a número y descarta los inválidos."""
        frame = frame[self.columns.source_columns].copy()
        target = self.columns.target_column
        frame[target] = pd.to_numeric(frame[target], errors="coerce")
        invalid = int(frame[target].isna().sum())
        frame = frame.dropna(subset=[target])
        for column in self._keys:
            frame[column] = frame[column].astype("object").where(frame[column].notna(), None)
        frame[self.ingestion.count_column] = 1
        return frame, invalid

    def _aggregate(self, frame: pd.DataFrame) -> pd.DataFrame:
        return (
            frame.groupby(self._keys, dropna=False, sort=False, observed=True)
            .agg(
                **{
                    self.columns.target_column: (self.columns.target_column, "sum"),
                    self.ingestion.count_column: (self.ingestion.count_column, "sum"),
                }
            )
            .reset_index()
        )
