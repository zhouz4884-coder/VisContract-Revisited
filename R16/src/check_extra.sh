#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
while ! test -f formal/E.sealed;do sleep 8; done
for t in E Q L;do
  while ! test -f out/formal_$t/dev_text/core.complete;do sleep 10; done
  for _ in $(seq 1 150);do
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    if ((free>22600)); then break;fi
    sleep 5
  done
  ((free>22600)) || exit 58
  echo START "$t" "$(date -Is)"
  bash src/env.sh 1 "$t" instrument
  echo END "$t" "$(date -Is)"
done
