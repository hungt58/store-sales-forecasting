#!/usr/bin/env bash
# Tái tạo submission V6b (Public LB 0,36584) từ cache 22 nhánh. Chạy từ thư mục này:  DATA_DIR=/duong/dan/data bash run_v6b.sh
set -euo pipefail
: "${DATA_DIR:?Hãy đặt DATA_DIR = thư mục chứa train.csv, test.csv, stores.csv, holidays_events.csv, transactions.csv, oil.csv, sample_submission.csv}"
for f in train.csv test.csv stores.csv holidays_events.csv transactions.csv sample_submission.csv; do [ -f "$DATA_DIR/$f" ] || { echo "Thiếu $DATA_DIR/$f"; exit 1; }; done
ln -sfn "$DATA_DIR" data
export REF_SUB=inputs/submission_v18d_H2_amp28_p16_non_school.csv OUT_DIR=outputs
mkdir -p outputs pp/ml/out pp/hier/out
step() { echo; echo "=== $1  ($(date +%H:%M:%S))"; }
step "1/6 Dự báo nền 22 nhánh cho các kỳ + kiểm tra khớp bản 0,36634";  [ -f pp/frames.pkl ] || python pp/pp_data.py
step "2/6 Dự báo nền sạch cho học máy tầng 2";                           [ -f pp/ml/frames_ml.pkl ] || python pp/ml/build.py
step "3/6 Mô hình hình dạng độc lập (~1 giờ, 10 mốc kiểm soát)";          python pp/hier/shape2.py s2
step "4/6 V3c: học sai số hình dạng (~30–40 phút)";                       ML_V3=1 python pp/ml/finalize_v3_min.py
step "5/6 V6: V3 + đặc trưng hình dạng, xuất V6a, V6b (~30–40 phút)";     ML_V3=1 ML_SHAPEX=1 python pp/ml/finalize_v6.py
step "6/6 Đối chiếu với bản đã nộp";                                      python verify.py
