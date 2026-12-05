"""Generador de datos sintéticos con el MISMO esquema de la capa Silver del SIS.

Permite desarrollar, probar y ejecutar la CI sin acceso a MinIO. Reproduce los problemas
conocidos de la fuente real:

- 21 columnas, todas de tipo texto (``mes`` con cero a la izquierda: ``"04"``).
- Tildes inconsistentes en ``region`` (``ÁNCASH`` / ``ANCASH``) y vacíos en provincia/distrito.
- Algunos valores no numéricos en ``atenciones``.
- Último mes incompleto, caída por COVID-19 (2020) y picos aislados (errores de carga).
- Particiones ``anio=YYYY/semestre=S/atenciones_sis_YYYY/part-SSS-NNNNN.parquet`` y
  archivos ``_SUCCESS.json`` que la ingesta debe ignorar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

SILVER_COLUMNS = [
    "ano", "mes", "region", "provincia", "ubigeo_distrito", "distrito",
    "cod_unidad_ejecutora", "desc_unidad_ejecutora", "cod_ipress", "ipress", "nivel_eess",
    "plan_seguro", "cod_servicio", "desc_servicio", "sexo", "grupo_edad", "atenciones",
    "_anio_origen", "_semestre_origen", "_archivo_origen", "_archivo_interno",
]  # fmt: skip

# (nombre canónico, variantes de escritura, volumen base mensual de nivel I)
REGIONS: list[tuple[str, list[str], float]] = [
    ("AMAZONAS", ["AMAZONAS"], 90_000),
    ("ÁNCASH", ["ÁNCASH", "ANCASH"], 160_000),
    ("APURÍMAC", ["APURÍMAC", "APURIMAC"], 110_000),
    ("AREQUIPA", ["AREQUIPA"], 140_000),
    ("AYACUCHO", ["AYACUCHO"], 150_000),
    ("CAJAMARCA", ["CAJAMARCA"], 260_000),
    ("CALLAO", ["CALLAO"], 90_000),
    ("CUSCO", ["CUSCO"], 210_000),
    ("HUANCAVELICA", ["HUANCAVELICA"], 100_000),
    ("HUÁNUCO", ["HUÁNUCO", "HUANUCO"], 140_000),
    ("ICA", ["ICA"], 70_000),
    ("JUNÍN", ["JUNÍN", "JUNIN"], 190_000),
    ("LA LIBERTAD", ["LA LIBERTAD", "LA  LIBERTAD"], 230_000),
    ("LAMBAYEQUE", ["LAMBAYEQUE"], 130_000),
    ("LIMA", ["LIMA"], 700_000),
    ("LORETO", ["LORETO"], 170_000),
    ("MADRE DE DIOS", ["MADRE DE DIOS"], 25_000),
    ("MOQUEGUA", ["MOQUEGUA"], 20_000),
    ("PASCO", ["PASCO"], 40_000),
    ("PIURA", ["PIURA"], 280_000),
    ("PUNO", ["PUNO"], 200_000),
    ("SAN MARTÍN", ["SAN MARTÍN", "SAN MARTIN"], 150_000),
    ("TACNA", ["TACNA"], 35_000),
    ("TUMBES", ["TUMBES"], 30_000),
    ("UCAYALI", ["UCAYALI"], 80_000),
]

# El nivel 0 es ínfimo y ruidoso (como en la fuente real).
LEVELS: dict[str, tuple[float, float]] = {  # nivel: (factor de volumen, ruido relativo)
    "0": (0.004, 0.35),
    "I": (1.0, 0.04),
    "II": (0.45, 0.05),
    "III": (0.22, 0.06),
}

SEASONALITY = np.array([0.92, 0.95, 1.04, 1.02, 1.05, 1.01, 1.0, 1.03, 1.02, 1.04, 0.99, 0.88])
SERVICES = [
    ("001", "CONSULTA EXTERNA"),
    ("002", "EMERGENCIA"),
    ("003", "HOSPITALIZACIÓN"),
    ("004", "ODONTOLOGÍA"),
    ("005", "CONTROL PRENATAL"),
    ("006", "INMUNIZACIONES"),
]
AGE_GROUPS = ["00-04", "05-11", "12-17", "18-29", "30-59", "60+"]
PLANS = ["SIS GRATUITO", "SIS PARA TODOS", "SIS EMPRENDEDOR", "SIS MICROEMPRESAS"]


@dataclass
class SyntheticDataGenerator:
    """Genera la capa Silver sintética en una carpeta local."""

    start_year: int = 2019
    end_year: int = 2025
    end_month: int = 12
    rows_per_series_month: int = 6
    rows_per_file: int = 20_000
    regions: list[str] | None = None
    incomplete_last_month: bool = True
    seed: int = 42
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _selected_regions(self) -> list[tuple[str, list[str], float]]:
        if not self.regions:
            return REGIONS
        wanted = {r.upper() for r in self.regions}
        return [r for r in REGIONS if r[0] in wanted or any(v in wanted for v in r[1])]

    def generate(self) -> pd.DataFrame:
        """Devuelve el DataFrame completo (todas las columnas como texto)."""
        rng = self._rng
        periods = pd.period_range(
            f"{self.start_year}-01", f"{self.end_year}-{self.end_month:02d}", freq="M"
        )
        n_periods = len(periods)
        t = np.arange(n_periods)
        covid = np.ones(n_periods)
        for i, p in enumerate(periods):
            if p.year == 2020 and 3 <= p.month <= 8:
                covid[i] = [0.55, 0.35, 0.40, 0.55, 0.70, 0.85][p.month - 3]

        frames: list[pd.DataFrame] = []
        for r_idx, (region, variants, base) in enumerate(self._selected_regions()):
            growth = 1 + rng.uniform(0.01, 0.05)  # crecimiento anual
            for nivel, (factor, noise) in LEVELS.items():
                level = base * factor
                trend = growth ** (t / 12)
                season = SEASONALITY[periods.month.to_numpy() - 1]
                values = level * trend * season * covid
                values *= rng.normal(1.0, noise, n_periods).clip(0.2, None)
                if rng.random() < 0.08:  # pico aislado (error de carga)
                    values[rng.integers(12, n_periods)] *= 6
                if self.incomplete_last_month:
                    values[-1] *= 0.35
                totals = np.maximum(np.round(values), 0).astype(int)
                frames.append(self._explode(region, r_idx, variants, nivel, periods, totals))

        data = pd.concat(frames, ignore_index=True)
        invalid = rng.random(len(data)) < 0.0005
        data.loc[invalid, "atenciones"] = rng.choice(["", "N/A", "s/d"], int(invalid.sum()))
        blank = rng.random(len(data)) < 0.02
        data.loc[blank, ["provincia", "distrito"]] = ""
        return data[SILVER_COLUMNS[:17]]

    def _explode(
        self,
        region: str,
        r_idx: int,
        variants: list[str],
        nivel: str,
        periods: pd.PeriodIndex,
        totals: np.ndarray,
    ) -> pd.DataFrame:
        """Reparte el total mensual de una serie en varias filas de detalle."""
        rng = self._rng
        k = self.rows_per_series_month
        n = len(periods) * k
        shares = rng.dirichlet(np.ones(k), size=len(periods))
        amounts = np.floor(shares * totals[:, None]).astype(int)
        amounts[:, 0] += totals - amounts.sum(axis=1)  # conservar el total exacto
        service_idx = rng.integers(0, len(SERVICES), n)
        ipress_idx = rng.integers(1, 40, n)
        ubigeo = [f"{r_idx + 1:02d}{p:02d}{d:02d}" for p, d in
                  zip(rng.integers(1, 8, n), rng.integers(1, 15, n), strict=True)]  # fmt: skip
        return pd.DataFrame(
            {
                "ano": np.repeat(periods.year.astype(str), k),
                "mes": np.repeat([f"{m:02d}" for m in periods.month], k),
                "region": rng.choice(variants, n),
                "provincia": [f"PROVINCIA {u[2:4]}" for u in ubigeo],
                "ubigeo_distrito": ubigeo,
                "distrito": [f"DISTRITO {u[2:]}" for u in ubigeo],
                "cod_unidad_ejecutora": [f"{r_idx + 1:02d}{i % 5:03d}" for i in ipress_idx],
                "desc_unidad_ejecutora": [f"UE {region} {i % 5}" for i in ipress_idx],
                "cod_ipress": [f"{r_idx + 1:02d}{i:06d}" for i in ipress_idx],
                "ipress": [f"IPRESS {region} {i:03d}" for i in ipress_idx],
                "nivel_eess": nivel,
                "plan_seguro": rng.choice(PLANS, n),
                "cod_servicio": [SERVICES[i][0] for i in service_idx],
                "desc_servicio": [SERVICES[i][1] for i in service_idx],
                "sexo": rng.choice(["M", "F"], n),
                "grupo_edad": rng.choice(AGE_GROUPS, n),
                "atenciones": amounts.reshape(-1).astype(str),
            }
        )

    def write(self, root: Path) -> dict[str, int]:
        """Escribe la capa Silver particionada en ``root``. Devuelve archivos y filas."""
        data = self.generate()
        root.mkdir(parents=True, exist_ok=True)
        n_files = 0
        data["_semestre"] = np.where(data["mes"].astype(int) <= 6, "1", "2")
        for (year, semester), group in data.groupby(["ano", "_semestre"], sort=True):
            folder = root / f"anio={year}" / f"semestre={semester}" / f"atenciones_sis_{year}"
            folder.mkdir(parents=True, exist_ok=True)
            part = group.drop(columns="_semestre").reset_index(drop=True)
            for chunk_idx, start in enumerate(range(0, len(part), self.rows_per_file), start=1):
                chunk = part.iloc[start : start + self.rows_per_file].copy()
                file_name = f"part-{int(semester):03d}-{chunk_idx:05d}.parquet"
                chunk["_anio_origen"] = str(year)
                chunk["_semestre_origen"] = str(semester)
                chunk["_archivo_origen"] = f"atenciones_sis_{year}_s{semester}.zip"
                chunk["_archivo_interno"] = f"atenciones_{year}_{semester}.csv"
                chunk = chunk[SILVER_COLUMNS].astype(str)
                chunk.to_parquet(folder / file_name, index=False)
                n_files += 1
            (root / f"anio={year}" / "_SUCCESS.json").write_text(
                json.dumps({"status": "ok", "anio": str(year)}), encoding="utf-8"
            )
        logger.info("Datos sintéticos: %d archivos, %d filas en %s", n_files, len(data), root)
        return {"files": n_files, "rows": len(data)}
