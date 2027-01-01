#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
D=$(cd ../../../.. && pwd)
PY=$D/envs/revbatch-cu128/bin/python
export PYTHONPATH="$PWD/src:$PWD/protocol" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in Q E L; do
  while ! test -f formal/$m.sealed; do sleep 5; done
done
for m in Q E L; do
  echo SCORING "$m" "$(date -Is)"
  "$PY" -B src/offline.py "$m" "$1"
done
"$PY" -B src/export16.py "$1" "private/$1"
echo FINISHED "$1" "$(date -Is)"
