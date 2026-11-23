#!/bin/bash
# Lanza el piloto S45 (hypatia/s45.sbatch). Desde la raiz del repo en Hypatia:
#     bash hypatia/lanzar_s45.sh                  # piloto: 20 epocas como maximo (parada temprana 4), 3 h
#     EPOCAS=2 TIEMPO=0-00:30:00 bash hypatia/lanzar_s45.sh     # prueba corta del job
# Requisitos: la corrida A45 s0 en localizacion/corridas/hypatia_celula45fijo_b45_cerca_s0_20261118-075106/
# (su mejor.pt se comprueba con hypatia/s45_inicializacion.sha256) y el venv de hypatia/instalar_entorno.sh.
# Una sola semilla (entrenamiento.semilla 0 de la config): no lanzar otras sin decidirlo antes.

EPOCAS=${EPOCAS:-20}
TIEMPO=${TIEMPO:-0-03:00:00}                      # ~6 min por epoca estimados (A45: 5.5 min con 12 emisores)
MEMORIA=${MEMORIA:-24G}
CPUS=${CPUS:-8}                                   # = workers del DataLoader
CONFIG=${CONFIG:-localizacion/configs/s45_single.yaml}
VENV=${VENV:-$HOME/envs/tracking}
NOMBRE=${NOMBRE:-hypatia_s45_single_b45_cerca_s0}
EXTRA_SET=${EXTRA_SET:-}                          # overrides extra (sin comas)

if [ ! -f hypatia/s45.sbatch ]; then
    echo "Lanzar desde la raiz del repo" >&2
    exit 1
fi
sha256sum -c --strict --quiet hypatia/s45_inicializacion.sha256 || { echo "falta o no coincide el checkpoint inicial de A45" >&2; exit 1; }
mkdir -p hypatia/logs
sbatch --job-name="$NOMBRE" --time="$TIEMPO" --mem="$MEMORIA" --cpus-per-task="$CPUS" \
    --export=ALL,EPOCAS="$EPOCAS",CONFIG="$CONFIG",VENV="$VENV",NOMBRE="$NOMBRE",EXTRA_SET="$EXTRA_SET" \
    hypatia/s45.sbatch
