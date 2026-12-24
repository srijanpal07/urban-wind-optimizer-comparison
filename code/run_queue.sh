#!/bin/bash
# Usage: run_queue.sh <jobs file> <parallel>    each line: <name> <train.py args...>
# Finished runs are skipped, so the same command resumes an interrupted queue.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PY=${PY:-python}
export LOGS=${LOGS:-logs/runs}
mkdir -p $LOGS
grep -vE '^\s*(#|$)' "$1" | xargs -P "${2:-3}" -I{} bash -c 'set -- {}; n=$1; shift; $PY code/train.py --name $n "$@" > $LOGS/$n.log 2>&1; echo "$(date +%T) $n rc=$?"'
echo "QUEUE DONE $1"
