#!/bin/bash
#SBATCH --job-name=ablation
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/ablation_logs/%x-%j.log
set -euo pipefail

# Run one step of scripts/ablation/ inside the pinned container:
#
#   sbatch <resources> scripts/slurm/ablation.sbatch STEP [arguments for the step]
#
# STEP is a script name without .py: score_units, pilot or make_variants from
# scripts/ablation, or a path under scripts/ such as finetune/train. The defaults above
# are deliberately small. Give each step its partition, account, GPU, memory and time on the
# sbatch line, sized from its last smoke run (scripts/ablation/README.md). Set ABL_REPO if
# the feature/ablation checkout is not ~/gdp/ablation.
#
# By default the step runs in the pinned container. Set ABL_PYTHON to a venv's python to run
# without it (e.g. before the container is set up); PY_MODULE is the Python module it needs.
STEP=${1:?usage: ablation.sbatch STEP [args]}
shift
SCR=/scratch/$USER
REPO=${ABL_REPO:-$HOME/gdp/ablation}
BOX=${BOX:-$SCR/vllm_sandbox}
VENV=${VENV:-$SCR/ctr-venv}
LOGS=$SCR/ablation_logs

NV=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NV=(--nv)
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  # GPU use every 30 s, one line per GPU, because Slurm records none for these jobs.
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "$LOGS/gpu-$SLURM_JOB_ID.csv" &
  SMI=$!
  trap 'kill "$SMI" 2>/dev/null || true' EXIT
fi

echo "job $SLURM_JOB_ID on $(hostname): $STEP $*"
cd "$REPO"
SCRIPT=scripts/ablation/$STEP.py
[ -f "$SCRIPT" ] || SCRIPT=scripts/$STEP.py
if [ -n "${ABL_PYTHON:-}" ]; then
  module load "${PY_MODULE:-python/3.12.6}"
  PYTHONPATH="$REPO/src" PYTHONUNBUFFERED=1 HF_HOME="$SCR/hf_cache" HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 "$ABL_PYTHON" "$SCRIPT" "$@"
  sstat -n -j "$SLURM_JOB_ID.batch" --format=MaxRSS,AveCPU 2>/dev/null || true
  exit 0
fi
module load apptainer
apptainer exec "${NV[@]}" --cleanenv --bind /scratch \
  --env PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env PYTHONPATH="$REPO/src" --env PYTHONUNBUFFERED=1 \
  --env HF_HOME="$SCR/hf_cache" --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
  --env XDG_CACHE_HOME="$SCR/.cache" \
  --env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  "$BOX" "$VENV/bin/python" "$SCRIPT" "$@"

# Peak memory and CPU time so far, to size the next run; `seff <jobid>` has the rest.
sstat -n -j "$SLURM_JOB_ID.batch" --format=MaxRSS,AveCPU 2>/dev/null || true
