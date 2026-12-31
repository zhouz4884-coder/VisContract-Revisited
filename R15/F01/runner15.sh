#!/usr/bin/env bash
set -euo pipefail
umask 077
Z=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$Z/../.." && pwd)
D=$(cd "$ROOT/../.." && pwd)
A=$ROOT/R11/A01
PY=$D/envs/revbatch-cu128/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DISK="$D" PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=$1
shift
script=$1; shift
lib=timm_lib
if [[ $1 == B || $1 == E ]];then lib=tf_new;fi
export PYTHONPATH="$Z:$ROOT/R14/Pilot01:$ROOT/R13/F01:$ROOT/R12/F01:$A:$A/deps:$A/$lib:$A/kit"
cd "$A"
echo "BEGIN $(date -Is) $CUDA_VISIBLE_DEVICES $script $*"
"$PY" -Bu "$Z/$script.py" "$@"
echo "DONE $(date -Is) $CUDA_VISIBLE_DEVICES $script $*"
