#!/usr/bin/env bash
# Training schedule on a single GPU (at most $PAR runs share it).
#   bash experiments/run_training.sh seed0        # Day 2: five variants, seed 0
#   bash experiments/run_training.sh rest         # Day 3: seeds 1-2
#   bash experiments/run_finetunes.sh             # NCPA fine-tunes of M5a / M5b, slotted in as base runs finish
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PAR="${PAR:-6}"
STEPS="${STEPS:-3000}"

base() {   # variant seed
  python -m src.train --variant "$1" --seed "$2" --steps "$STEPS" > "logs/stdout_${1}_s${2}.log" 2>&1
}
export -f base
export STEPS

case "${1:-}" in
  seed0)
    printf '%s 0\n' M3 M4 M5a M5b M6 | xargs -P "$PAR" -L 1 bash -c 'base "$0" "$1"' ;;
  rest)
    for s in 1 2; do for v in M5b M5a M6 M4 M3; do echo "$v $s"; done; done | xargs -P "$PAR" -L 1 bash -c 'base "$0" "$1"' ;;
  *) echo "usage: $0 seed0|rest"; exit 1 ;;
esac
echo "training schedule '$1' finished"
