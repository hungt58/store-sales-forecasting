#!/bin/bash
# Chạy lần lượt các fold; dừng an toàn khi hết thời gian (mô hình đang chạy dở sẽ chạy lại lần sau).
cd "$(dirname "$0")"
for f in "$@"; do
  PYTHONPATH=$HOME/pylib:$PYTHONPATH python3 run_fold.py "$f" 2>&1 | grep --line-buffered -v updates
done
