#!/bin/bash
# Piloto S45 (Single Particle 3D): fine-tuning de A45 en escenas de una particula
# (localizacion/configs/s45_single.yaml). No se lanza directo: hypatia/lanzar_s45.sh fija tiempo,
# memoria y CPUs y llama a sbatch con este archivo.
#
# Pasos del job (desde la raiz del repo):
#   1. comprueba el checkpoint inicial (A45 s0 mejor.pt) contra hypatia/s45_inicializacion.sha256;
#      si falta o no coincide, el job termina sin entrenar
#   2. entrena con s45_single.yaml (datos on-the-fly, train nuevo cada epoca, val fija seed_val = 13);
#      train.py copia el checkpoint inicial a la carpeta de la corrida (inicializacion.pt + sha256) y
#      elige mejor.pt solo por la perdida de validacion; parada temprana de la config
# La evaluacion (test independiente, semilla 14, frente a A45 / P3) se hace localmente con
# figuras/s45_evaluacion.py despues de traer la corrida (rsync): no se usa el test en el cluster.

# ###### Zona de Parametros de solicitud de recursos a SLURM ############################
#SBATCH --job-name=s45_single
#SBATCH -p gpu                             #Particion con GPU (Quadro RTX 6000)
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=0-03:00:00
#SBATCH --mail-user=de.cardenasc@uniandes.edu.co
#SBATCH --mail-type=ALL
#SBATCH -o hypatia/logs/s45.o%j
#SBATCH -e hypatia/logs/s45.e%j
########################################################################################

EPOCAS=${EPOCAS:-20}
CONFIG=${CONFIG:-localizacion/configs/s45_single.yaml}
VENV=${VENV:-$HOME/envs/tracking}
NOMBRE=${NOMBRE:-hypatia_s45_single_b45_cerca_s0}
EXTRA_SET=${EXTRA_SET:-}

module purge
module load python/3.11
source "$VENV/bin/activate" || exit 1

cd "$SLURM_SUBMIT_DIR"
if [ ! -f localizacion/train.py ]; then
    echo "Lanzar desde la raiz del repo (no se encontro localizacion/train.py en $PWD)" >&2
    exit 1
fi
set -e
WORKERS=${SLURM_CPUS_PER_TASK:-8}
echo "Corri en la maquina: $(/bin/hostname)  el: $(/bin/date)"
echo "config $CONFIG, $EPOCAS epocas como maximo, $WORKERS workers -> corrida $NOMBRE"
nvidia-smi

# 1. checkpoint inicial: el A45 s0 exacto (no se modifica: train.py trabaja sobre una copia)
sha256sum -c --strict hypatia/s45_inicializacion.sha256 || { echo "el checkpoint inicial no coincide con hypatia/s45_inicializacion.sha256" >&2; exit 1; }

# 2. entrenamiento: carpeta localizacion/corridas/<NOMBRE>_<fecha-hora>/ (config.yaml, log.csv, log_iter.csv,
#    curvas.png, inicializacion.pt/.yaml, mejor.pt, ultimo.pt)
python -u localizacion/train.py --config "$CONFIG" \
    --set entrenamiento.epocas=$EPOCAS entrenamiento.workers=$WORKERS entrenamiento.nombre=$NOMBRE $EXTRA_SET
CORRIDA=$(ls -td localizacion/corridas/${NOMBRE}_*/ | head -1)
sha256sum "$CORRIDA/mejor.pt" "$CORRIDA/inicializacion.pt" > "$CORRIDA/sha256.txt"
echo "Termino el: $(/bin/date)  -> $CORRIDA"
