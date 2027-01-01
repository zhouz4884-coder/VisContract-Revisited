#!/usr/bin/env bash
# Run the offline evidence checks without models, credentials, network or private task files.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON=${PYTHON:-python3}
"$PYTHON" -B protocol/verify.py
"$PYTHON" -B recompute.py
"$PYTHON" -B check_release.py
if [[ ${1:-} == --plots ]]; then
    "$PYTHON" -B figures16.py
fi
