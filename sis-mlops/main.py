"""Punto de entrada único: ``python main.py <comando>``.

Funciona con o sin ``pip install -e .``: si el paquete no está instalado, agrega ``src/``
al ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import sis_mlops  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sis_mlops.cli import app

if __name__ == "__main__":
    app()
