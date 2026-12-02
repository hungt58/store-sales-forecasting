# Store Sales - Time Series Forecasting

Nhóm: Nhật, Dũng, Thịnh

Cuộc thi: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
Metric: RMSLE (huấn luyện trên log1p(sales))

## Cấu trúc
- `src/` : code dùng chung (metrics, features, models)
- `notebooks/` : notebook của từng người (đặt tên `<viec>_<ten>.ipynb`)
- `submissions/` : file submission đã nộp kèm điểm (ghi trong `scores.md`)

## Dữ liệu
Không đưa dữ liệu lên repo. Dữ liệu cuộc thi đặt trực tiếp tại thư mục local `data/` (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`, cùng các file split `train_split.csv`, `validate_split.csv`, `test_split.csv`).

## Quy ước làm việc
- Mỗi người một nhánh: `nhat`, `dung`, `thinh`. Không push thẳng vào `main`.
- Gộp vào `main` bằng Pull Request, có ít nhất 1 người xem.
- Ghi điểm validation và điểm Kaggle vào `submissions/scores.md` sau mỗi lần nộp.

## Ghi chú
- **Môi trường huấn luyện (Local CPU):** Tiếp tục huấn luyện và thử nghiệm hoàn toàn tại **local** (CPU đa nhân, RAM ~25 GB), **không cần đẩy notebook hay `src/` lên Kaggle Notebook** nữa. Giữ cấu hình CPU mặc định (`n_jobs=-1` / `thread_count=-1`, không bật `device="cuda"` hay `task_type="GPU"` trong `src/models.py`).
