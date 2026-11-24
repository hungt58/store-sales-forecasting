# Store Sales - Time Series Forecasting

Nhóm: Nhật, Dũng, Thịnh

Cuộc thi: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
Metric: RMSLE (huấn luyện trên log1p(sales))

## Cấu trúc
- `src/` : code dùng chung (metrics, features, models)
- `notebooks/` : notebook của từng người (đặt tên `<viec>_<ten>.ipynb`)
- `submissions/` : file submission đã nộp kèm điểm (ghi trong `scores.md`)

## Dữ liệu
Không đưa dữ liệu lên repo. Trong Kaggle Notebook, thêm input cuộc thi,
dữ liệu nằm ở `/kaggle/input/store-sales-time-series-forecasting/`.

## Quy ước làm việc
- Mỗi người một nhánh: `nhat`, `dung`, `thinh`. Không push thẳng vào `main`.
- Gộp vào `main` bằng Pull Request, có ít nhất 1 người xem.
- Ghi điểm validation và điểm Kaggle vào `submissions/scores.md` sau mỗi lần nộp.
