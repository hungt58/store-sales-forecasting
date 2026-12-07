# Hướng dẫn chạy mô hình ghép 3 (Nhật)

Dự đoán doanh số 54 cửa hàng × 33 nhóm hàng (1.782 chuỗi) cho 16 ngày 16–31/08/2017, thước đo RMSLE.
Ghép 3 mô hình trên thang `log1p(sales)`: tuyến tính (theo nhóm hàng và theo cửa hàng) 20,7% + LightGBM 66,8% + Prophet 12,5%.

## Các file liên quan
```
store-sales-forecasting/
├── main.py                              chạy cả 3 chế độ trên máy (nằm ở thư mục gốc)
├── src/prophet_split.py                 Prophet riêng trên bộ split
├── notebooks/blend3_nhat.ipynb          notebook 11 cell (Kaggle hoặc VS Code), có công tắc MODE
├── outputs/
│   ├── validate/  scores.json, pred.csv     dự đoán 15–30/07
│   ├── test/      scores.json, pred.csv     dự đoán 31/07–15/08
│   └── submission/submission.csv            file nộp Kaggle (16–31/08)
└── data/split/  train_split.csv, validate_split.xlsx, test_split.xlsx
```
`outputs/` do `main.py` tạo ra, các file trong đó là kết quả của lần chạy thử; chạy lại sẽ ghi đè.

## Cách chạy
```
pip install numpy pandas scipy lightgbm prophet joblib openpyxl     # Mac: brew install libomp nếu LightGBM báo thiếu
python main.py              # lần lượt validate, test, final (~20 phút), in bảng tóm tắt
python main.py validate     # học đến 14/07, dự đoán 15–30/07, chấm bằng validate_split
python main.py test         # học đến 30/07, dự đoán 31/07–15/08, chấm bằng test_split
python main.py final        # học đến 15/08, dự đoán 16–31/08, ghi outputs/submission/submission.csv
```
Thư mục gốc mặc định là `/Users/nguyenminhnhat/Documents/store-sales-forecasting/`; đổi bằng biến môi trường `PROJECT_DIR` (kết thúc bằng dấu `/`).
Trong notebook, đổi `MODE` ở Cell 1 rồi chạy lại từ Cell 1 đến Cell 11; ở máy cá nhân hãy sửa 3 dòng đường dẫn `DATA`, `SPLIT`, `OUT` ở Cell 1.

## Kết quả đã đo (RMSLE, thấp hơn là tốt hơn)
| Chế độ | Tuyến tính | LightGBM | Prophet | Ghép 3 mô hình |
|---|---|---|---|---|
| validate (15–30/07/2017) | 0,3912 | 0,3878 | 0,4168 | **0,3862** |
| test (31/07–15/08/2017) | 0,4104 | 0,4030 | 0,4412 | **0,4013** |

Điểm Kaggle đã nộp: mô hình tuyến tính chung 0,40150; theo nhóm hàng và cửa hàng 0,40054; bản ghép 3 mô hình (notebook cũ) 0,40672.

## Ghi chú
- Mô hình dự đoán độ lệch so với mức trung bình 28 ngày gần nhất; các ngày cắt dùng để học có cùng thứ trong tuần với ngày cắt dự đoán.
- Chưa dùng `oil.csv`, `transactions.csv` và cột `cluster` của `stores.csv`.
- `.gitignore` của repo đã bỏ qua `data/` và mọi file `.csv`, nên `pred.csv` và `submission.csv` không bị đẩy lên git; `scores.json` thì có.
