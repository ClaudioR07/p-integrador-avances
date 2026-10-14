#!/usr/bin/env bash
# Registro técnico automático; código en Git, sin copiar dependencias.
set -euo pipefail
script="$1"
shift
: "${PROJECT_PYTHON:?Definir con el intérprete confirmado en PyCharm}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONPATH="$PWD"
exec "$PROJECT_PYTHON" -m utils.provenance "$script" "$@"
