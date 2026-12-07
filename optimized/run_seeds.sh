#!/bin/bash
# bash run_seeds.sh <seed_shift> <out_subdir> : chạy 4 mạng của v9 ở 4 mốc cắt của v9
cd "$(dirname "$0")"
for f in 2017-06-29 2017-07-15 2017-07-31 test; do
  SEED_SHIFT=$1 OUT_ROOT=../artifacts/backtests/$2 PYTHONPATH=$HOME/pylib python3 run_fold.py $f hurdle hurdle_matched factor graph 2>&1 | grep --line-buffered -v updates
done
