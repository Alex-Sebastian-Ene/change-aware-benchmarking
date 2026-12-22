#!/bin/bash
# Submit evaluation jobs (scripts/finetune/evaluate.py), or training jobs, and resubmit any
# that stopped early.
#
#   scripts/finetune/eval_jobs.sh submit NAME TIME [arguments of the STEP script]
#   scripts/finetune/eval_jobs.sh chain N NAME TIME [arguments of the STEP script]
#   scripts/finetune/eval_jobs.sh resubmit [--dry-run]
#   scripts/finetune/eval_jobs.sh status
#
# `submit` sends one job and records it in /scratch/$USER/evals/jobs.tsv. ACCOUNT and
# PARTITIONS say where it may run (default: account student on l4 and scavenger_l4, both
# L4s; Slurm starts it on whichever can start it first). Keep one GPU type for all models that
# are compared: bf16 rounding differs between types and flips near-tied answers. Under account
# student these partitions' own per-user limits apply, not the ecsstudents account's 2 GPUs.
# Scavenger jobs are cancelled (not requeued) when the owners need the GPU.
# The scripts skip finished work, so `resubmit` sends again, with the same arguments, step and
# size, every job whose latest run was pre-empted, cancelled, timed out or failed, and the run
# carries on (train.py needs --resume for that). MEM (default 8G), CPUS (default 1) and GPUS
# (default 1) size each job (scripts/finetune/README.md). STEP (default finetune/evaluate) is
# the script ablation.sbatch runs, e.g. ablation/testbed_score or finetune/train; TABLE
# (default /scratch/$USER/evals/jobs.tsv) keeps one study's jobs apart.
#
# AFTER=<job id> starts a job only once that one has completed (afterok). `chain` sends N jobs,
# each waiting for the one before, for a training run longer than one job may last: give
# train.py --resume and --stop-after a little under TIME, so each job saves its state and
# stops in time and the next carries on; jobs left once the run is complete do nothing. Use a
# chain only where jobs aren't pre-empted (a100, l4): if a link fails or is cancelled, the
# links after it wait for ever. Cancel them, fix the cause and send the rest again.
set -euo pipefail

TABLE=${TABLE:-/scratch/$USER/evals/jobs.tsv}
STEP=${STEP:-finetune/evaluate}
ACCOUNT=${ACCOUNT:-student}
PARTITIONS=${PARTITIONS:-l4,scavenger_l4}
REPO=${ABL_REPO:-$HOME/gdp/ablation}
mkdir -p "$(dirname "$TABLE")" "/scratch/$USER/ablation_logs"

send() {  # NAME TIME ACCOUNT PARTITIONS ARGS..., with STEP, MEM, CPUS, GPUS and AFTER from
  # the environment; sets LAST_ID
  local name=$1 time=$2 account=$3 partitions=$4
  shift 4
  local id after=()
  if [ -n "${AFTER:-}" ]; then
    after=(--dependency="afterok:$AFTER")
  fi
  id=$(cd "$REPO" && sbatch --parsable -A "$account" -p "$partitions" \
    --gres="gpu:${GPUS:-1}" -c "${CPUS:-1}" --mem="${MEM:-8G}" --time="$time" -J "$name" \
    "${after[@]}" --export=ALL,ABL_PYTHON="$HOME/venvs/ablation-venv/bin/python" \
    scripts/slurm/ablation.sbatch "$STEP" "$@")
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$id" "$time" "$account" "$partitions" \
    "STEP=$STEP MEM=${MEM:-8G} CPUS=${CPUS:-1} GPUS=${GPUS:-1} $*" >> "$TABLE"
  echo "$name: job $id ($partitions, $time, ${MEM:-8G}, ${GPUS:-1} GPU${AFTER:+, after $AFTER})"
  LAST_ID=$id
}

latest() {  # the last row of each job name
  awk -F'\t' '{last[$1] = $0} END {for (n in last) print last[n]}' "$TABLE" | sort
}

case "${1:-}" in
  submit)
    [ $# -ge 3 ] || { echo "usage: eval_jobs.sh submit NAME TIME [evaluate.py arguments]"; exit 1; }
    name=$2 time=$3
    shift 3
    send "$name" "$time" "$ACCOUNT" "$PARTITIONS" "$@"
    ;;
  chain)
    [ $# -ge 4 ] || { echo "usage: eval_jobs.sh chain N NAME TIME [train.py arguments]"; exit 1; }
    n=$2 name=$3 time=$4
    shift 4
    for _ in $(seq "$n"); do
      send "$name" "$time" "$ACCOUNT" "$PARTITIONS" "$@"
      AFTER=$LAST_ID
    done
    ;;
  resubmit)
    latest | while IFS=$'\t' read -r name id time account partitions args; do
      state=$(sacct -j "$id" -X -n -P --format=State | head -1)
      case "$state" in
        PREEMPTED*|CANCELLED*|TIMEOUT*|FAILED*|NODE_FAIL*|OUT_OF_ME*|DEADLINE*)
          if [ "${2:-}" = "--dry-run" ]; then
            echo "$name: job $id $state; would resubmit"
          else
            # Leading STEP=, MEM=, CPUS= and GPUS= words give the job's step and size (rows
            # written before they were recorded ran finetune/evaluate at the defaults). A
            # resubmitted job waits for nothing.
            read -r -a words <<< "$args"
            step=finetune/evaluate mem=8G cpus=1 gpus=1 rest=()
            for w in "${words[@]}"; do
              case "$w" in
                STEP=*) step=${w#STEP=} ;;
                MEM=*) mem=${w#MEM=} ;;
                CPUS=*) cpus=${w#CPUS=} ;;
                GPUS=*) gpus=${w#GPUS=} ;;
                *) rest+=("$w") ;;
              esac
            done
            AFTER='' STEP=$step MEM=$mem CPUS=$cpus GPUS=$gpus send "$name" "$time" \
              "$account" "$partitions" "${rest[@]}"
          fi ;;
      esac
    done
    ;;
  status)
    latest | while IFS=$'\t' read -r name id _rest; do
      printf '%-34s %s %s\n' "$name" "$id" \
        "$(sacct -j "$id" -X -n -P --format=State,Partition,NodeList,Start,Elapsed | head -1)"
    done
    ;;
  *)
    awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0"  # the comment block above
    exit 1
    ;;
esac
