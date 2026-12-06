#!/usr/bin/env bash
# Pipeline completo (GPU): extração -> SAEs -> knockout combinado -> simulador.
# Uso: bash pipeline/rodar_tudo.sh [python]   (cada etapa é retomável)
set -euo pipefail
cd "$(dirname "$0")"
PY=${1:-python}
mkdir -p logs
"$PY" -u extrair.py          > logs/extrair.log 2>&1
"$PY" -u saes.py             > logs/saes.log 2>&1
"$PY" -u knockout_linear.py  > logs/knockout.log 2>&1
"$PY" -u simulador.py        > logs/simulador.log 2>&1
echo "pipeline completo"
