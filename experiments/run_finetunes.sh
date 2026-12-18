#!/usr/bin/env bash
# NCPA fine-tunes of M5a / M5b for every seed, slotted in as soon as (i) the base run of that seed has finished and
# (ii) fewer than $PAR training processes share the GPU.   bash experiments/run_finetunes.sh
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PAR="${PAR:-6}"
running() { pgrep -f "python -m src.train" | wc -l; }
for job in "M5b 0" "M5a 0" "M5b 1" "M5a 1" "M5b 2" "M5a 2"; do
  set -- $job
  until grep -q "done best" "logs/stdout_${1}_s${2}.log" 2>/dev/null; do sleep 20; done
  while :; do
    if [ "$(running)" -lt "$PAR" ]; then sleep 8; [ "$(running)" -lt "$PAR" ] && break; fi
    sleep 15
  done
  python -m src.train --variant "$1" --seed "$2" --steps 900 --lr 5e-4 --ncpa 30 --tag _ncpa \
    --init "ckpt/${1}_s${2}.pt" > "logs/stdout_${1}_ncpa_s${2}.log" 2>&1 &
  echo "$(date +%H:%M:%S) started fine-tune $1 seed $2"
  sleep 30
done
wait
echo "$(date +%H:%M:%S) all fine-tunes finished"
