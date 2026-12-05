# syntax=docker/dockerfile:1.7
# =============================================================================
# sis-mlops · imagen de la API y del trainer (multi-stage, usuario no root)
# =============================================================================
ARG PYTHON_VERSION=3.12

# ---------- builder: construye las ruedas del paquete y dependencias ----------
FROM python:${PYTHON_VERSION}-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels .

# ---------- runtime ----------
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG VERSION=1.0.0
LABEL org.opencontainers.image.title="sis-mlops" \
      org.opencontainers.image.description="Pronóstico de atenciones mensuales del SIS (XGBoost + FastAPI)" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="Propietario"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SIS_PROJECT_ROOT=/app \
    SIS_ENV=production

# libgomp1: OpenMP para XGBoost · curl: healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 appuser && useradd --uid 1000 --gid 1000 --create-home appuser

WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels

COPY --chown=appuser:appuser main.py ./
COPY --chown=appuser:appuser config ./config
RUN mkdir -p datasets/source datasets/raw datasets/interim datasets/processed \
             models experiments reports logs \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["python", "main.py"]
CMD ["serve"]
