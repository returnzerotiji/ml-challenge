#!/usr/bin/env bash
# Tab-1 gate watcher. Usage: bash research/modelling/tab1_gate_watch.sh <blend_id>:<model_exp> [...]
# For each pair, waits until the GPU queue has exported the model (artifacts/tab1_gpu/<model>_test.npy) or logged it as
# FAILED in a queue*.out file, then runs the nested tab1 gate. Gates run strictly one at a time.
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python.exe
for pair in "$@"; do
  blend="${pair%%:*}"; exp="${pair#*:}"
  until [ -f "artifacts/tab1_gpu/${exp}_test.npy" ] || grep -qs "FAILED $exp" artifacts/tab1_gpu/logs/queue*.out; do
    sleep 30
  done
  if [ ! -f "artifacts/tab1_gpu/${exp}_test.npy" ]; then
    echo "$(date +%H:%M:%S) SKIP $blend: $exp failed on the GPU"
    continue
  fi
  echo "$(date +%H:%M:%S) gate $blend <- $exp"
  $PY -W ignore -m research.modelling.tab1_gate "$blend" 0.1 "$exp" 2>&1 | grep -E "RESULT|GATE|WROTE|kept|Error|error"
done
echo "$(date +%H:%M:%S) WATCH DONE"
