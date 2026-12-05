"""Adapter sobre el SDK de MinIO.

Aísla el resto del código del cliente ``minio``: listar objetos, leer bytes y subir
archivos o carpetas. Se crea solo cuando la fuente es MinIO o hay que subir artefactos.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

from sis_mlops.exceptions import ConfigurationError, DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import EnvSettings

logger = get_logger(__name__)


class MinioStorage:
    """Operaciones mínimas sobre MinIO que necesita el proyecto."""

    def __init__(self, settings: EnvSettings) -> None:
        if not settings.minio_configured:
            raise ConfigurationError(
                "Faltan MINIO_ACCESS_KEY / MINIO_SECRET_KEY en .env para usar MinIO"
            )
        from minio import Minio

        assert settings.minio_access_key is not None
        assert settings.minio_secret_key is not None
        self._client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key.get_secret_value(),
            secret_key=settings.minio_secret_key.get_secret_value(),
            secure=settings.minio_secure,
        )
        self.endpoint = settings.minio_endpoint

    def list_objects(self, bucket: str, prefix: str, suffix: str = "") -> Iterator[str]:
        """Lista recursivamente los objetos del prefijo que terminan en ``suffix``."""
        try:
            if not self._client.bucket_exists(bucket):
                raise DataSourceError(f"No existe el bucket '{bucket}' en {self.endpoint}")
            for obj in self._client.list_objects(bucket, prefix=prefix, recursive=True):
                name = obj.object_name or ""
                if not obj.is_dir and name.endswith(suffix):
                    yield name
        except DataSourceError:
            raise
        except Exception as exc:
            raise DataSourceError(f"No se pudo listar {bucket}/{prefix}: {exc}") from exc

    def read_bytes(self, bucket: str, name: str) -> bytes:
        try:
            response = self._client.get_object(bucket, name)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer {bucket}/{name}: {exc}") from exc

    def ensure_bucket(self, bucket: str) -> None:
        if not self._client.bucket_exists(bucket):
            self._client.make_bucket(bucket)
            logger.info("Bucket creado: %s", bucket)

    def upload_file(self, bucket: str, name: str, path: Path) -> None:
        self._client.fput_object(bucket, name, str(path))

    def upload_bytes(self, bucket: str, name: str, data: bytes) -> None:
        self._client.put_object(bucket, name, io.BytesIO(data), length=len(data))

    def upload_dir(self, bucket: str, prefix: str, folder: Path) -> int:
        """Sube todos los archivos de ``folder`` bajo ``prefix``. Devuelve cuántos subió."""
        self.ensure_bucket(bucket)
        count = 0
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            name = f"{prefix.rstrip('/')}/{path.relative_to(folder).as_posix()}"
            self.upload_file(bucket, name, path)
            count += 1
        logger.info("Subidos %d archivos a s3://%s/%s", count, bucket, prefix)
        return count
