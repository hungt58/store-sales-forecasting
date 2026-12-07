# Tái tạo submission V6b (Public LB 0,36584)

Gói này tạo lại bản tốt nhất hiện tại từ **cache dự báo của 22 nhánh**, nên không cần huấn luyện lại các nhánh, việc đó mất nhiều giờ. Cả quy trình chạy khoảng 2–2,5 giờ trên CPU 2 lõi, không cần GPU.

## Cách chạy
```bash
pip install -r requirements.txt
DATA_DIR=/duong/dan/toi/thu/muc/data bash run_v6b.sh
```
`DATA_DIR` là thư mục chứa dữ liệu gốc của cuộc thi: `train.csv`, `test.csv`, `stores.csv`, `holidays_events.csv`, `transactions.csv`, `oil.csv`, `sample_submission.csv`.

Phải chạy từ chính thư mục gói. Kết quả nằm trong `outputs/`:

| File | Ý nghĩa |
|---|---|
| `submission_v18d_ml_V6b_V6plusV3c_a060.csv` | **Bản chính, 0,36584** |
| `submission_v18d_ml_V3c_top5_a060.csv` | V3c, 0,36585 |
| `submission_v18d_ml_V6a_shapefeat_a060.csv` | V6a, 0,36586 |

Bước cuối (`verify.py`) so file vừa tạo với bản đã nộp trong `inputs/` và in ra mức chênh.

**Chạy tiếp khi bị ngắt:** chạy lại đúng lệnh trên. Các bước đã xong sẽ được bỏ qua, gồm `pp/frames.pkl`, `pp/ml/frames_ml.pkl`, từng `shape_s2_*.npy` và từng `adjk_*_cfg*.npy`.

## Các bước
1. `pp/pp_data.py`: ghép 22 nhánh cho các kỳ có nhãn và kỳ Kaggle, theo đúng công thức của bản 0,36634 (blend H2 + d28). Bước này tự kiểm tra kỳ Kaggle khớp bản 0,36634.
2. `pp/ml/build.py`: tạo dự báo nền "sạch". Trọng số blend không dùng kỳ cần đánh giá và không dùng kỳ test.
3. `pp/hier/shape2.py s2`: mô hình hình dạng độc lập. Mô hình học `log1p(sales) − trung bình 16 ngày` từ các mốc cắt trong lịch sử. Mỗi kỳ chỉ dùng dữ liệu trước mốc cắt của kỳ đó.
4. `pp/ml/finalize_v3_min.py` (cần `ML_V3=1`): học sai số hình dạng (V3c). Đây là trung bình 5 cấu hình LightGBM × 2 seed, học trên 8 kỳ có nhãn, α = 0,6.
5. `pp/ml/finalize_v6.py` (cần `ML_V3=1 ML_SHAPEX=1`): như bước 4, thêm đặc trưng từ mô hình hình dạng. Xuất V6a, sau đó lấy trung bình V6 với V3c để ra V6b.
6. `verify.py`: đối chiếu với bản đã nộp.

## Nội dung gói
| Thành phần | Vai trò |
|---|---|
| `br_*.npz`, `meta_*.csv`, `oof_*.csv`, `branches.json` | 22 nhánh cho val1, val2, test |
| `submissions/cache_p16a…p17h2/` | 22 nhánh cho 5 kỳ lịch sử |
| `repro_cache.pkl` | 22 nhánh cho kỳ Kaggle và id |
| `inputs/submission_v18d_H2_amp28_p16_non_school.csv` | Bản nền 0,36634. Các điều chỉnh được cộng lên bản này |
| `pp/ml/out/search_trials_v2.csv` | Kết quả Optuna dùng để chọn top-5 cấu hình (không chạy lại Optuna) |

## Lưu ý
- Gói dùng `num_threads=2` và seed cố định, nên chạy lại trên cùng phiên bản thư viện sẽ cho kết quả trùng hoặc gần như trùng. Khác phiên bản LightGBM hoặc pandas có thể làm số lẻ lệch nhẹ. `verify.py` sẽ báo mức chênh.
- Không có bước nào dùng nhãn của kỳ Kaggle. Mọi mục tiêu học đều kết thúc trước mốc cắt của kỳ được dự báo.
- Muốn tạo lại cache 22 nhánh từ đầu thì dùng các script `train_v9…v18` và `run_extra_window.py` của dự án gốc. Việc này mất vài giờ cho mỗi kỳ và không nằm trong gói.
