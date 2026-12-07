# Bộ khung chung cho nhóm: Store Sales Time Series Forecasting

Mục tiêu: ba người làm ba họ mô hình khác nhau, nhưng đo điểm giống hệt nhau để ghép lại cho điểm cao nhất.

## Cách chạy (cần Python 3, numpy, pandas, scipy)
```
pip install numpy pandas scipy
export DATA_DIR=/duong/dan/den/thu/muc/chua/train.csv      # trên Kaggle code tự tìm trong /kaggle/input
python baselines.py        # tạo 2 baseline vào preds/
python score.py            # bảng điểm mọi mô hình trong preds/
python blend.py            # ghép mô hình, ghi submission_blend.csv (chỉ ghép nếu thật sự tốt hơn)
```
Trên Kaggle: tải cả thư mục lên làm Dataset, hoặc dán `common.py` vào notebook rồi `import common as C`.

## Quy ước (cả nhóm phải theo, nếu không điểm không so được)
1. **Bài toán:** đứng tại ngày cắt (thứ Ba), dự đoán 16 ngày sau. Test thật: ngày cắt 15/8/2017, dự đoán 16/8–31/8/2017.
2. **Thước đo:** RMSLE. Mô hình dự đoán `log1p(sales)`, sai số là căn của trung bình bình phương chênh lệch trên thang log.
3. **Cửa sổ kiểm định:** ngày cắt `2016-08-16, 2017-05-23, 2017-06-13, 2017-07-04, 2017-07-25`. **Điểm chính = MEAN4**, trung bình 4 cửa sổ 2017. Cửa sổ 2016-08-16 vẫn tính nhưng bị nhiễu (cửa hàng 18, 25 đóng cửa).
4. **Không rò rỉ:** khi dự đoán cửa sổ ngày cắt c0, chỉ dùng sales và khuyến mãi của các ngày ≤ c0. Lịch, ngày lễ, khuyến mãi của chính các ngày cần dự đoán thì biết trước nên được dùng. Mẫu huấn luyện lấy bằng `common.train_cutoffs(d, c0)`, chỉ giữ độ trễ h ≤ hmax.
5. **Định dạng dự đoán:** `preds/<tên_mô_hình>/valid_<ngày cắt>.npy` (5 file) và `test.npy`, mỗi file là mảng `(16, 1782)` float32 = `log1p(sales)` dự đoán. Thứ tự chuỗi: cửa hàng tăng dần × nhóm hàng A–Z (chính là `d.series`). Đặt tên `tên_mô_tả`, ví dụ `lgbm_direct`, `mlp_emb`, `linear_fam_sto`.
6. **Chọn cấu hình theo kiểm định**, không theo điểm bảng xếp hạng Kaggle. Dùng bảng xếp hạng chỉ để kiểm tra lại.

## Cắm mô hình của bạn vào
Sao chép `template_model.py`, viết hàm `fit_predict(d, c0)` trả về mảng (16, 1782), đổi `MODEL`, chạy file. `score.py` sẽ tự hiện điểm.

## Phân công gợi ý
| Người | Họ mô hình | Việc |
|---|---|---|
| A | Cây tăng cường (LightGBM / XGBoost / CatBoost) | Đặc trưng lag và cùng thứ, mô hình theo nhóm hàng hoặc theo h, thử chỉ dùng dữ liệu gần đây |
| B | Tuyến tính + dữ liệu | Mốc `linear_fam_sto` có sẵn; thêm cột theo chuỗi, thứ × cửa hàng, giao dịch, dầu; làm sạch |
| C | Deep learning + ghép | MLP embedding, N-HiTS/TCN; chạy `blend.py`, chọn trọng số |

## Điểm tham chiếu đã đo (validation, RMSLE, thấp hơn là tốt hơn)
| Mô hình | 05-23 | 06-13 | 07-04 | 07-25 | MEAN4 |
|---|---|---|---|---|---|
| A1_m28 (TB 28 ngày) | 0,4908 | 0,4538 | 0,4324 | 0,5190 | 0,4740 |
| A2_dow4 (cùng thứ 4 tuần) | 0,4777 | 0,4294 | 0,4132 | 0,5079 | 0,4570 |
| linear_fam_sto (TB mô hình theo nhóm hàng và theo cửa hàng) | 0,4014 | 0,3916 | 0,3781 | 0,4042 | 0,3939 |

Điểm Kaggle đã nộp của nhóm: mô hình tuyến tính chung 0,40150; mô hình theo nhóm hàng và cửa hàng 0,40054. Mô hình ghép chỉ nên nộp khi `blend.py` báo CV leave-one-window-out tốt hơn mô hình đơn tốt nhất.
