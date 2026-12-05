"""Logging centralizado: consola (stderr) + archivo rotativo en ``logs/sis_mlops.log``."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_FILE_NAME = "sis_mlops.log"
NOISY_LOGGERS = ("urllib3", "botocore", "matplotlib", "alembic", "PIL", "git", "httpx")

_HANDLER_MARK = "_sis_mlops_handler"


def setup_logging(log_dir: Path | None = None, level: str = "INFO") -> None:
    """Configura el logger raíz. Es idempotente: reemplaza los handlers propios previos."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    setattr(console, _HANDLER_MARK, True)
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / LOG_FILE_NAME, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARK, True)
        root.addHandler(file_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)


def get_logger(name: str) -> logging.Logger:
    """Devuelve el logger del módulo (``logger = get_logger(__name__)``)."""
    return logging.getLogger(name)
