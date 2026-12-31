#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
card=$1
tag=$2
while ! grep -q "^DONE .*fullcap14 $tag capA 2 12" "logs/x$card"; do
 if grep -q '^Traceback' "logs/x$card"; then exit 3;fi
 sleep 3
done
bash runner14.sh "$card" train14 "$tag" fitA
bash runner14.sh "$card" evaluate14 "$tag" fitA evalA
