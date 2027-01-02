#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
D=$(cd ../../../.. && pwd)
PY=$D/envs/revbatch-cu128/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for tag in Q E L; do while ! test -f "formal/$tag.sealed";do sleep 20;done;done
echo "$(date -Is) primary"
"$PY" -Bu src/report17.py "$1" primary
for tag in Q E L; do while ! test -f "formal/strength_$tag.json";do sleep 20;done;done
echo "$(date -Is) supplementary"
"$PY" -Bu src/report17.py "$1-extra" supp
echo "$(date -Is) end"
