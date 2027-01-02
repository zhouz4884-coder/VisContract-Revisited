#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=$1
shift
A=$(cd ../../R11/A01 && pwd); D=$(cd ../../../.. && pwd)
lib=$A/timm_lib
if [[ $1 == E ]]; then lib=$A/tf_new; fi
export PYTHONPATH="$PWD/src:$PWD/protocol:$lib"
export M_E="$A/models/google__gemma-4-E4B-it"
export M_Q="$D/VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5"
model=$1; shift
exec "$D/envs/revbatch-cu128/bin/python" -Bu "src/$1.py" "$model" "${@:2}"
