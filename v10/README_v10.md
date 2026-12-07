# v10 — 7 mạng neural (rouaanaim, Apache-2.0) + GBDT theo nhóm hàng

Nguồn mạng: notebook Kaggle `rouaanaim/store-sales-neural-demand-forecasts` (12 file .py, giữ nguyên).
Công thức cuối (`submission_v10.csv`):
  neural = trọng số cố định 33x7 (frozen_w.npy) trên trung bình 2 seed của 7 mạng, nhân xác suất mở cửa (trong log)
  final  = 0.8 * neural + 0.2 * GBDT (2Y_ByFam_Rec_LGBM, cấu hình C2 không rò rỉ)

Đo cục bộ (RMSLE, mốc cắt chạy lại bằng bt.py / bt2.py; GBDT từ src/backtest.py):
| Cửa sổ | 7 mạng 1 seed | 2 seed | 2 seed + 0.2 GBDT |
|---|---|---|---|
| A4 (cắt 2017-07-04) | 0.36776 | 0.36699 | 0.36643 |
| H  (cắt 2017-07-25) | 0.37948 | 0.37989 | 0.37991 |
Trộn thêm GBDT (a=0.2), bỏ lần lượt từng cửa sổ A1..A4,H: 0.37888 -> 0.37820.
Chưa đo được trên Kaggle. Không đo được phần ngày 16/8 vì mọi cửa sổ cục bộ kết thúc trước đó.
Trọng số cố định do tác giả gốc fit sẵn nên có thể đã nhìn thấy các cửa sổ này; cải thiện đo được rất nhỏ.

Chạy: python bt.py K ; python bt2.py K (seed 2) ; python blend3.py
