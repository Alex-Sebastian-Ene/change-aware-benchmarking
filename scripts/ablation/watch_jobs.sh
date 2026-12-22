#!/bin/bash
# Wait until a set of jobs needs a look, then print their state and progress.
#
#   scripts/ablation/watch_jobs.sh JOBID[,JOBID...] [MINUTES]
#
# Returns as soon as any job fails (failed, out of memory, timed out, cancelled, preempted),
# when all have left the queue, or after MINUTES (default 15), whichever comes first. Then
# prints each job's state, its last progress lines and its GPU use from the nvidia-smi log
# the job scripts write.
set -uo pipefail

JOBS=${1:?usage: watch_jobs.sh JOBID[,JOBID...] [MINUTES]}
END=$((SECONDS + 60 * ${2:-15}))
LOGS=/scratch/$USER/ablation_logs
why="check-in"
while [ "$SECONDS" -lt "$END" ]; do
  if sacct -j "$JOBS" -X -n -P --format=State | grep -q -E "FAIL|OUT_OF_ME|TIMEOUT|CANCEL|PREEMPT"; then
    why="failure"
    break
  fi
  if ! squeue -h -j "$JOBS" 2>/dev/null | grep -q .; then
    why="all finished"
    break
  fi
  sleep 60
done

echo "=== $why at $(date +%H:%M)"
sacct -j "$JOBS" -X -P --format=JobID,State,Elapsed,Timelimit,NodeList
for j in ${JOBS//,/ }; do
  echo "--- $j"
  log=$(ls "$LOGS"/*-"$j".log 2>/dev/null | head -1)
  [ -n "$log" ] && grep -E "answers:|attribution:|units, accuracy|zeroed, model_id|peak memory|Error|Traceback|Killed|oom_kill|^\{" "$log" | tail -3
  # Columns found by name: logs from before the GPU index was recorded have no index column.
  [ -f "$LOGS/gpu-$j.csv" ] && awk -F', ' '
    NR == 1 {for (i = 1; i <= NF; i++) {if ($i == "index") g = i; if ($i ~ /^utilization/) u = i
                                        if ($i ~ /^memory.used/) m = i}; next}
    {k = g ? $g : 0; x = $u + 0; s[k] += x; n[k]++; if (x > top[k]) top[k] = x
     if ($m + 0 > mem[k]) mem[k] = $m + 0}
    END {for (k in n) printf "GPU %s use: mean %.0f%%, max %d%% over %d samples; up to %d MiB\n",
                             k, s[k] / n[k], top[k], n[k], mem[k]}' "$LOGS/gpu-$j.csv"
done
