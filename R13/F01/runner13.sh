set -euo pipefail
Z=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$Z/../.." && pwd)
D=$(cd "$ROOT/../.." && pwd)
A=$ROOT/R11/A01
Q=$ROOT/R12/F01
PY=$D/envs/revbatch-cu128/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DISK="$D" PYTHONUNBUFFERED=1
umask 077
card=$1; shift
export CUDA_VISIBLE_DEVICES=$card
cd "$A"
for job in "$@"; do
 IFS=, read -a p <<< "$job"
 tag=${p[1]}
 lib=timm_lib
 if [[ "$tag" == "B" || "$tag" == "E" ]]; then lib=tf_new;fi
 export PYTHONPATH="$Z:$Q:$A:$A/deps:$A/$lib:$A/kit"
 echo "BEGIN $(date -Is) $card $job"
 "$PY" -Bu "$Z/${p[0]}.py" "${p[@]:1}"
 echo "DONE $(date -Is) $card $job"
done
echo "END $(date -Is) $card"
