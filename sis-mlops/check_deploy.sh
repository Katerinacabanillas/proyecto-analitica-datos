#!/usr/bin/env bash
# =============================================================================
# sis-mlops · verificación del servidor ANTES del primer entrenamiento.
# SOLO LEE: no modifica archivos, contenedores ni configuración.
# Uso: ./check_deploy.sh [ruta_del_proyecto]   (por defecto, la carpeta del script)
# =============================================================================
set -uo pipefail

PROJECT_DIR="${1:-$(cd "$(dirname "$0")" && pwd)}"
OK=0; WARN=0; FAIL=0
ok()   { echo "  [OK]    $*"; OK=$((OK + 1)); }
warn() { echo "  [AVISO] $*"; WARN=$((WARN + 1)); }
fail() { echo "  [FALLA] $*"; FAIL=$((FAIL + 1)); }
section() { echo; echo "== $* =="; }

cd "$PROJECT_DIR" || { echo "No existe $PROJECT_DIR"; exit 1; }
echo "Verificando $PROJECT_DIR"

section "Archivos del proyecto"
for f in main.py pyproject.toml Dockerfile docker-compose.yml config/config.yaml \
         config/hyperparameters.yaml .env.example; do
  [ -f "$f" ] && ok "$f" || fail "falta $f"
done
case "$PROJECT_DIR" in
  *minio*|*/data/*) warn "el proyecto parece estar dentro de la carpeta de datos de MinIO" ;;
esac

section "Restos copiados desde Windows o desde otro entorno"
[ -d .venv ] && warn ".venv presente: no se usa en Docker (desplegar por Git, no copiando)"
n_pycache=$(find . -name __pycache__ -type d -not -path './.venv/*' 2>/dev/null | wc -l)
[ "$n_pycache" -gt 0 ] && warn "$n_pycache carpetas __pycache__" || ok "sin __pycache__"
if grep -rlI $'\r' --include='*.py' --include='*.sh' --include='*.yml' --include='*.yaml' \
     --exclude-dir=.venv . >/dev/null 2>&1; then
  fail "archivos con finales de línea CRLF (Windows)"
else
  ok "finales de línea LF"
fi
if [ -f models/registry/registry.json ]; then
  warn "ya existe models/registry: respáldelo si el champion se entrenó en otro entorno"
fi

section ".env"
if [ -f .env ]; then
  ok ".env existe"
  perms=$(stat -c '%a' .env 2>/dev/null || stat -f '%Lp' .env)
  [ "${perms: -1}" = "0" ] && ok "permisos de .env: $perms" || warn ".env legible por otros ($perms): chmod 600 .env"
  for var in SIS_ENV SIS_DATA_SOURCE MINIO_ENDPOINT MINIO_ACCESS_KEY MINIO_SECRET_KEY API_PORT; do
    grep -qE "^${var}=" .env && ok "$var definida" || fail "$var no definida en .env"
  done
  grep -qE '^MINIO_(ACCESS|SECRET)_KEY=cambiar' .env && fail "credenciales de MinIO sin cambiar"
  grep -qE '^API_KEY=.+' .env && ok "API_KEY definida" || warn "API_KEY vacía: /model/reload queda abierto"
  grep -qE '^MINIO_ENDPOINT=host.docker.internal' .env \
    || warn "MINIO_ENDPOINT no es host.docker.internal:9000 (necesario desde Docker)"
else
  fail "falta .env (cp .env.example .env y completar)"
fi

section "Permisos de carpetas (UID 1000 del contenedor)"
for d in datasets models reports experiments logs; do
  if [ -d "$d" ]; then
    owner=$(stat -c '%u' "$d" 2>/dev/null || stat -f '%u' "$d")
    [ "$owner" = "1000" ] && ok "$d (uid $owner)" || warn "$d pertenece a uid $owner: sudo chown -R 1000:1000 $d"
  else
    fail "falta la carpeta $d"
  fi
done

section "Docker"
if command -v docker >/dev/null 2>&1; then
  ok "$(docker --version)"
  docker compose version >/dev/null 2>&1 && ok "docker compose disponible" || fail "falta docker compose"
  docker info >/dev/null 2>&1 && ok "el usuario puede usar Docker" || fail "sin acceso a Docker (grupo docker)"
else
  fail "Docker no está instalado"
fi

section "Puertos"
API_PORT=$(grep -E '^API_PORT=' .env 2>/dev/null | cut -d= -f2 | cut -d' ' -f1)
for port in "${API_PORT:-8010}" 5000 8080; do
  if ss -tlnH "sport = :$port" 2>/dev/null | grep -q .; then
    warn "puerto $port ocupado: $(ss -tlnpH "sport = :$port" 2>/dev/null | awk '{print $NF}' | head -1)"
  else
    ok "puerto $port libre"
  fi
done

section "MinIO"
if ss -tlnH 'sport = :9000' 2>/dev/null | grep -q '0.0.0.0:9000\|\*:9000\|\[::\]:9000'; then
  ok "MinIO escucha en todas las interfaces (alcanzable desde Docker)"
elif ss -tlnH 'sport = :9000' 2>/dev/null | grep -q '127.0.0.1:9000'; then
  fail "MinIO escucha solo en 127.0.0.1: los contenedores no lo alcanzan"
else
  warn "no se detecta MinIO en el puerto 9000"
fi
if command -v ufw >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  sudo -n ufw status | grep -q '9000.*172.16.0.0/12' && ok "ufw permite 9000 desde Docker" \
    || warn "no hay regla ufw para 9000 desde 172.16.0.0/12"
fi

section "Conexión contenedor → MinIO"
if command -v docker >/dev/null 2>&1 && [ -f .env ] && docker image inspect sis-mlops:latest >/dev/null 2>&1; then
  if docker run --rm --env-file .env --add-host host.docker.internal:host-gateway \
       --entrypoint python sis-mlops:latest -c "
from sis_mlops.settings import EnvSettings, get_config
from sis_mlops.data.minio_client import MinioStorage
c = get_config(); s = EnvSettings()
files = list(MinioStorage(s).list_objects(c.data.minio.bucket, c.data.minio.prefix, '.parquet'))
print(f'{len(files)} archivos Parquet en {c.data.minio.bucket}/{c.data.minio.prefix}')
" 2>&1; then
    ok "el contenedor lee el bucket"
  else
    fail "el contenedor no pudo leer el bucket"
  fi
else
  warn "se omite: falta la imagen sis-mlops:latest (docker compose build)"
fi

echo
echo "Resumen: $OK OK · $WARN avisos · $FAIL fallas"
[ "$FAIL" -eq 0 ] || exit 1
