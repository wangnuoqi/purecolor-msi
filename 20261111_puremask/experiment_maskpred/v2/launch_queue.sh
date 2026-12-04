#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo 'Usage: bash launch_queue.sh {0,1|2,3}' >&2
  exit 2
fi

case "$1" in
  0,1) experiments=(linear_bilateral linear linear_grayworld_bilateral) ;;
  2,3) experiments=(grayworld_gamma_bilateral gamma_bilateral) ;;
  *) echo 'Usage: bash launch_queue.sh {0,1|2,3}' >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for experiment in "${experiments[@]}"; do
  bash launch_ddp.sh "$experiment"
done
