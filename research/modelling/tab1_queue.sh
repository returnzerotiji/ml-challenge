#!/usr/bin/env bash
# Tab-1 GPU queue. Usage: bash research/modelling/tab1_queue.sh <queue file>
# Each non-empty line of the queue file is "exp_id|<r2_seqnet2 cv arguments>". Runs are strictly sequential, one GPU
# process at a time (the process exit releases every CUDA allocation; train_predict also calls empty_cache per fold).
# A run's log goes to artifacts/tab1_gpu/logs/<exp_id>.log; on success its OOF/test probabilities are exported to
# artifacts/tab1_gpu/ (tab1_export); a failed or out-of-memory run is logged as FAILED and the queue moves on.
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python.exe
LOGS=artifacts/tab1_gpu/logs
mkdir -p "$LOGS"
while IFS='|' read -r exp args; do
  [ -z "$exp" ] && continue
  case "$exp" in \#*) continue ;; esac
  echo "$(date +%H:%M:%S) START $exp"
  if eval "$PY -W ignore -m src.models.r2_seqnet2 cv $exp $args" > "$LOGS/$exp.log" 2>&1; then
    $PY -W ignore -m research.modelling.tab1_export "$exp" >> "$LOGS/$exp.log" 2>&1
    echo "$(date +%H:%M:%S) DONE $exp | $(grep 'OOF macro-F1' "$LOGS/$exp.log" | tail -1 | sed 's/.*INFO | //')"
  else
    rc=$?
    echo "$(date +%H:%M:%S) FAILED $exp (exit $rc) | $(tail -n 2 "$LOGS/$exp.log" | tr '\n' ' ')"
  fi
done < "$1"
echo "$(date +%H:%M:%S) QUEUE EMPTY"
