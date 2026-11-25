#!/bin/bash
# Submit the pinned MMLU-Pro evaluation once per ablated variant in a lineage table.
#
#   scripts/ablation/submit_evals.sh LINEAGE_CSV HARNESS_CONFIG TIME MEM [CPUS]
#
# e.g. scripts/ablation/submit_evals.sh /scratch/$USER/ablation/variants/lineage.csv \
#        configs/harness/mmlu_pro_hf-1dbe94b6372c.yaml 03:30:00 12G 4
#
# TIME and MEM have no defaults: set them from a timed run of the base model (README step 6)
# plus a modest margin. It only prints the sbatch lines; set SUBMIT=1 to submit. Submitted
# variants go into <lineage folder>/submitted.csv and are skipped next time (FORCE=1 resubmits).
# PARTITION (default a100) and ACCOUNT (default ecsstudents) can be overridden.
#
# EVAL_REPO is a checkout of the evaluation pipeline whose eval.sbatch takes MODEL_PATH: Joe's
# feature/own-runs with local-checkpoint support (default ~/gdp/change-aware-benchmarking).
set -euo pipefail

LINEAGE=${1:?usage: submit_evals.sh LINEAGE_CSV HARNESS_CONFIG TIME MEM [CPUS]}
CONFIG=${2:?harness config, relative to EVAL_REPO}
TIME=${3:?time limit, e.g. 03:30:00}
MEM=${4:?memory, e.g. 12G}
CPUS=${5:-4}
EVAL_REPO=${EVAL_REPO:-$HOME/gdp/change-aware-benchmarking}
PARTITION=${PARTITION:-a100}
ACCOUNT=${ACCOUNT:-ecsstudents}
DONE="$(dirname "$LINEAGE")/submitted.csv"
SBATCH_FILE="$EVAL_REPO/scripts/slurm/eval.sbatch"

[ -f "$EVAL_REPO/$CONFIG" ] || { echo "no $EVAL_REPO/$CONFIG"; exit 1; }
grep -q MODEL_PATH "$SBATCH_FILE" || { echo "$SBATCH_FILE can't load local checkpoints"; exit 1; }
[ "$(head -n1 "$LINEAGE" | cut -d, -f1-4)" = "variant,model_repo,model_id,path" ] \
  || { echo "$LINEAGE is not a lineage table"; exit 1; }
[ -f "$DONE" ] || echo "variant,job_id,config,submitted_utc" > "$DONE"

tail -n +2 "$LINEAGE" | tr -d '\r' | while IFS=, read -r variant repo model_id path _; do
  [ -z "$variant" ] && continue
  if [ -z "${FORCE:-}" ] && awk -F, -v v="$variant" -v c="$CONFIG" \
       '$1 == v && $3 == c {found = 1} END {exit !found}' "$DONE"; then
    echo "$variant: already submitted"
    continue
  fi
  cmd=(sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT" --gres=gpu:1
       --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" --job-name="eval-$variant"
       --export="ALL,REPO=$EVAL_REPO,MODEL_REPO=$repo,MODEL_SHA=$model_id,MODEL_PATH=$path,CONFIG=$CONFIG"
       "$SBATCH_FILE")
  if [ -n "${SUBMIT:-}" ]; then
    job=$("${cmd[@]}")
    echo "$variant,$job,$CONFIG,$(date -u +%FT%TZ)" >> "$DONE"
    echo "$variant: job $job"
  else
    echo "${cmd[*]}"
  fi
done
