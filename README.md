# Store Sales - Time Series Forecasting

Nhóm: Nhật, Dũng, Thịnh

Cuộc thi: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
Metric: RMSLE (huấn luyện trên log1p(sales))

Nhánh này dự báo doanh số bằng GRU, MLP và TCN.

## Cấu trúc
- `src/` : code dùng chung (metrics, features, models)
- `notebooks/` : notebook của từng người (đặt tên `<viec>_<ten>.ipynb`)
- `submissions/` : file submission đã nộp kèm điểm (ghi trong `scores.md`)

## Dữ liệu
Ba tập dữ liệu đã lọc do người dùng cung cấp được lưu cục bộ trong `data/`:
- `train_split.csv`: sao chép từ `train_split (1).csv`.
- `validate_split.csv`: tập validation.
- `test_split.csv`: tập đánh giá cuối, có nhãn `sales`, khác với `test.csv` của cuộc thi.

Giữ nguyên 8 cột: `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion`,
`is_jan1`, `is_jan2`. Không chạy lọc hoặc chia lại các file này.
Thư mục `data/` và các CSV được bỏ qua bởi Git; không push dữ liệu.

Cài thư viện và kiểm tra dữ liệu từ thư mục gốc dự án:

```bash
python3 -m pip install -r requirements.txt
python3 -m src.data
```

Đọc các tập trong mã Python chạy từ thư mục gốc:

```python
from src.data import load_splits

train, validate, test = load_splits()
```

Hàm chuyển `date` sang kiểu ngày và kiểm tra các tập theo thứ tự thời gian,
không thay đổi các giá trị hay tính lại đặc trưng. Có thể truyền
`load_splits(data_dir="/duong/dan/den/thu_muc")` để dùng vị trí khác.
Trong Kaggle Notebook, thêm input chứa ba file đã chia rồi truyền thư mục input
cho hàm này. Dữ liệu gốc cuộc thi nằm ở
`/kaggle/input/store-sales-time-series-forecasting/`.

## Huấn luyện GRU

Mô hình GRU dùng chung cho các chuỗi `(store_nbr, family)`, với embedding cho
cửa hàng và nhóm hàng. Đầu vào gồm lịch sử 28 ngày, `log1p(sales)`, khuyến mãi,
chu kỳ tuần/năm và hai cờ đầu năm. Mô hình còn nhận khuyến mãi và lịch của ngày
cần dự báo. Mục tiêu là MSE trên `log1p(sales)`; báo cáo RMSLE trên lượng bán.
Chuẩn hóa chỉ được tính từ train.

Triển khai dùng [`torch.nn.GRU`](https://docs.pytorch.org/docs/2.2/generated/torch.nn.GRU.html).

Các ngày bị loại khỏi CSV được giữ dưới dạng khoảng trống trên lịch ngày, có
cờ thiếu dữ liệu; không coi chúng là bán bằng 0 hoặc ghép hai ngày xa nhau.
Mọi dòng validation/test đều được chấm điểm. Validation được dự báo đệ quy từ
cuối train, không lấy `sales` thật trong validation làm đầu vào. Khi dự báo test,
validation đã là lịch sử quan sát được, nhưng không dùng để cập nhật trọng số
hoặc bộ chuẩn hóa. Test không tham gia chọn epoch. Các đặc trưng lịch và
khuyến mãi trong thời gian dự báo được giả định là biết trước.

Tạo môi trường riêng. Trên Mac Intel đang dùng Python 3.14, có thể dùng Python
3.9 của hệ thống để cài bộ thư viện trong `requirements-gru.txt`:

```bash
/usr/bin/python3 -m venv .venv-gru
.venv-gru/bin/python -m pip install -r requirements-gru.txt
.venv-gru/bin/python -m unittest discover -s tests -v
.venv-gru/bin/python -m src.train_gru --epochs 5 --hidden-size 32 --batch-size 1024
```

Trên môi trường Python 3.9–3.12 khác, tạo venv bằng interpreter tương ứng.
PyTorch 2.2.2 được chọn để hỗ trợ Mac Intel; không cài bộ này bằng Python 3.14.
Nếu chạy trên GPU CUDA đã có PyTorch, dùng môi trường đó cùng NumPy/Pandas
tương thích rồi chạy `python -m src.train_gru`.

Mặc định dùng mọi cửa sổ train, chọn checkpoint theo validation RMSLE và dừng
sớm sau 3 epoch không cải thiện. Có thể dùng `--max-train-samples 20000 --epochs 1`
để kiểm tra nhanh; đây là huấn luyện trên mẫu, không phải toàn bộ train.

Mỗi lần chạy tạo thư mục riêng `outputs/gru_<thời điểm>/` chứa:
- `best_gru.pt`: trọng số epoch tốt nhất, cấu hình, thứ tự chuỗi và tham số chuẩn hóa.
- `metrics.json`: cấu hình chạy, loss từng epoch, RMSLE validation/test, baseline
  lặp lại lượng bán 7 ngày trước và mã SHA-256 của dữ liệu đầu vào.
- `validate_predictions.csv`, `test_predictions.csv`: lượng bán thật và dự báo,
  giữ thứ tự và `id` từ các file đầu vào.

Baseline cũng dự báo đệ quy và dùng cùng mốc lịch sử với GRU. Khi không có
lượng bán ở ngày lùi 7 ngày, dùng trung bình `log1p(sales)` của chuỗi trên train.
Kết quả trong `outputs/` và môi trường `.venv-gru/` được Git bỏ qua.

## Dataset dự báo trực tiếp 16 ngày

`src/dataset.py` cung cấp `SalesForecastDataset`, một PyTorch Dataset cho cửa sổ
quá khứ 90 ngày và đầu ra 16 ngày. `cutoff` là ngày cuối cùng được quan sát:
quá khứ `[cutoff-89, cutoff]`, tương lai `[cutoff+1, cutoff+16]`.
Không điền tiến hoặc điền lùi. Mọi ngày lịch đều có vị trí, kể cả 25/12;
ngày thiếu và padding bằng 0 có mask False, còn lượng bán bằng 0 thực sự có
mask True.

Mean và độ lệch chuẩn tổng thể (`ddof=0`) chỉ tính trên các ngày có lượng bán
quan sát được trong cửa sổ 90 ngày của chính mẫu. Padding/ngày thiếu không
tham gia thống kê. Lịch sử rỗng dùng mean=0, scale=1; lịch sử hằng số dùng
scale=1. Cả quá khứ và nhãn 16 ngày được chuẩn hóa bằng cùng cặp mean/scale đó.

```python
import pandas as pd
from torch.utils.data import DataLoader
from src.data import DATA_DIR, load_splits
from src.dataset import SalesForecastDataset, category_ids

train, validate, test = load_splits()
store_ids, family_ids = category_ids(train)

def make_dataset(frame, cutoffs=None):
    return SalesForecastDataset(
        frame,
        holidays_events=DATA_DIR / "holidays_events.csv",
        stores=DATA_DIR / "stores.csv",
        cutoffs=cutoffs,
        store_to_id=store_ids,
        family_to_id=family_ids,
    )

# Auto-cutoffs: toàn bộ 16 ngày nhãn nằm trong tập train.
train_dataset = make_dataset(train)
validation_dataset = make_dataset(
    pd.concat([train, validate], ignore_index=True), [train.date.max()]
)
test_dataset = make_dataset(
    pd.concat([train, validate, test], ignore_index=True), [validate.date.max()]
)
batch = next(iter(DataLoader(validation_dataset, batch_size=32)))
print(batch["past_sales"].shape)   # [32, 90, 1]
print(batch["future_known"].shape) # [32, 16, 11]
print(batch["target"].shape)       # [32, 16, 1]
```

`future_known` có thứ tự cột trong `FUTURE_FEATURE_NAMES`: log1p(onpromotion),
thứ trong tuần (0–6, thứ Hai=0), ngày trong tháng (1–31), ngày lương 15,
ngày lương cuối tháng, cờ ngày lễ tổng hợp/toàn quốc/tỉnh/thành phố,
ngày làm bù và `is_jan1`. Ngày lễ ghép theo `stores.csv`; bỏ ngày lễ gốc có
`transferred=True`, nhận ngày `Transfer`, `Bridge`, `Additional` và không coi
`Event` là ngày lễ. Khuyến mãi/lịch ngày lễ phải là thông tin biết trước tại
ngày cắt. Khuyến mãi thiếu nhận 0 kèm `future_known_mask=False` ở cột tương ứng;
các biến lịch vẫn được tính cho ngày không có dòng CSV.

`store_id`, `family_id` là số nguyên `torch.long`, liên tục từ 0; fit mapping
trên train rồi dùng lại. `past_mask`, `target_mask` là bool cùng shape với giá
trị tương ứng. Nhãn thiếu không tham gia loss; ví dụ loss chuẩn hóa:

```python
mask = batch["target_mask"]
loss = ((prediction - batch["target"]).square() * mask).sum() / mask.sum().clamp_min(1)
predicted_log_sales = prediction * batch["scale"][:, None, :] + batch["mean"][:, None, :]
```

`target_log_sales` giữ nhãn log1p chưa chuẩn hóa để chấm điểm bằng `target_mask`.
`past_days`, `future_days`, `cutoff_day` ghi ngày dưới dạng số ngày kể từ
01/01/1970 để kiểm tra ranh giới thời gian. Có thể truyền `sales=NaN` hoặc bỏ
cột `sales` cho dữ liệu chưa có nhãn; Dataset vẫn trả đầu vào và mask phù hợp.
Trainer `src/train_gru.py` ở trên dùng cửa sổ 28 ngày và dự báo đệ quy; Dataset
này cung cấp đầu vào cho mô hình có đầu ra trực tiếp 16 ngày.

Kiểm tra batch và chạy unit test:

```bash
.venv-gru/bin/python -m src.dataset --split validate --batch-size 32
.venv-gru/bin/python -m unittest discover -s tests -v
```

## Encoder–decoder GRU 90 → 16

`src/model.py` định nghĩa `EncoderDecoderGRU`: encoder đọc 90 ngày cùng mask
và embedding cửa hàng/nhóm hàng; hidden state cuối khởi tạo decoder. Decoder
nhận biến biết trước và mask của 16 ngày tương lai, trả tensor `[batch, 16, 1]`
ở thang log-sales đã chuẩn hóa theo mẫu. Không đưa nhãn tương lai vào forward
và không dùng teacher forcing. Dropout mặc định 0,15 áp dụng ở đầu vào và đầu ra;
khi GRU có nhiều lớp thì còn áp dụng giữa các lớp.

Huấn luyện bằng `src/train.py`:

```bash
.venv-gru/bin/python -m src.train --epochs 12 --hidden-size 48 --batch-size 512 --stride 7 --patience 3
```

Adam mặc định `lr=1e-3`, gradient clipping norm=1. Loss là MSE trên
`log1p(sales)` sau khi hoàn nguyên chuẩn hóa, chỉ tính trên nhãn có mask True.
Đây là MSE trong đơn vị log-sales gốc, không phải MSE trên giá trị chuẩn hóa.
Validation RMSLE được tính trên toàn bộ 24.310 dòng của `validate_split.csv`,
với mốc dự báo cố định tại ngày cuối train. Không đọc `test_split.csv` trong
trainer này. Early stopping sau 3 epoch không cải thiện validation RMSLE.

`--stride 7` chọn các mốc train cách nhau 7 ngày; các cửa sổ quá khứ 90 ngày
và nhãn 16 ngày vẫn chồng lấn. Dùng `--stride 1` để lấy mọi mốc train hằng ngày,
với thời gian huấn luyện dài hơn. Mọi mốc train có đủ 16 vị trí lịch trong
phạm vi train; các nhãn thiếu được loại khỏi loss bằng mask.

Baseline seasonal naive lấy 7 ngày lịch ngay trước/ngay tại ngày cắt và lặp
lại đến đủ 16 ngày. Nếu một vị trí trong tuần đó thiếu, thay bằng mean
log-sales chỉ từ quá khứ 90 ngày của mẫu (hoặc 0 nếu toàn bộ quá khứ thiếu).
GRU và baseline được chấm trên cùng những dòng validation có nhãn, cùng mốc
dự báo; không dùng lượng bán validation để cập nhật lịch sử.

Mỗi lần chạy tạo `models/gru_90x16_<thời điểm>/` chứa:
- `best_gru.pt`: checkpoint tốt nhất theo validation, cấu hình kiến trúc,
  optimizer, mapping embedding và quy tắc chuẩn hóa theo mẫu.
- `history.json`: train log RMSE và validation RMSLE từng epoch.
- `metrics.json`: kết quả so sánh GRU/baseline, điều kiện đạt, cấu hình và mã
  SHA-256 đầu vào; thêm thống kê lỗi theo nhóm hàng để chẩn đoán khi chưa đạt.
- `validate_predictions.csv`: dự báo GRU và baseline, lượng bán thật, ngày và
  ID gốc cho toàn bộ validation.

Script tải lại checkpoint để kiểm tra điểm số trước khi kết luận. Nếu RMSLE
GRU không nhỏ hơn seasonal naive, script lưu báo cáo, in `FAIL` rồi thoát với
mã 2; không đổi kiến trúc, không tự chạy lại với cấu hình khác. `PASS` chỉ được
in khi GRU tốt hơn baseline. Thư mục `models/` được Git bỏ qua.

Thử LR thấp hơn với ReduceLROnPlateau, giữ nguyên kiến trúc:

```bash
.venv-gru/bin/python -m src.train --stride 2 --patience 6 --learning-rate 5e-4 --lr-scheduler plateau --lr-patience 2 --lr-factor 0.5
```

Scheduler theo dõi validation RMSLE, giảm LR một nửa sau 3 epoch liên tiếp
không cải thiện (`lr-patience=2` theo quy ước PyTorch). `history.json` ghi
`train_loss_mse`, `learning_rate` dùng trong epoch, `next_learning_rate`
sau scheduler và thời gian epoch. Checkpoint lưu cả trạng thái scheduler.
`--stride 1` lấy mọi mốc ngày nếu đủ thời gian chạy. Các tùy chọn scheduler
không thay đổi kiến trúc encoder–decoder hoặc cách chuẩn hóa.

Đánh giá một CSV validation khác, chẳng hạn bản giữ cả sales=0, bằng cùng
lịch sử train và mốc cắt; không đọc test:

```bash
.venv-gru/bin/python -m src.evaluate_validation \
  --checkpoint models/<thu_muc_lan_chay>/best_gru.pt \
  --validation-file data/validate_split_with_zeros.csv
```

Kết quả được lưu trong thư mục riêng dưới checkpoint, gồm RMSLE tổng thể,
RMSLE riêng cho nhãn 0/nhãn dương và dự báo từng dòng. Khi cần dựng lại bản
`validate_split_with_zeros.csv` từ dữ liệu gốc, chỉ lấy đúng 16 ngày validation,
đối chiếu toàn bộ các dòng đã có theo `id` và lưu thông tin nguồn cùng mã hash;
không điền nhãn 0 cho một ngày không có bản ghi thực tế.

```python
import torch
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions

checkpoint = torch.load("models/<thu_muc_lan_chay>/best_gru.pt", map_location="cpu", weights_only=False)
model = EncoderDecoderGRU(**checkpoint["model_args"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
# batch cần dùng mapping store/family từ checkpoint và Dataset cùng cấu hình.
with torch.no_grad():
    normalized = predict_batch(model, batch)
    log_sales = log_predictions(normalized, batch).clamp_min(0)
    sales = torch.expm1(log_sales)
```

## Pipeline predict và file nộp bài

`src/predict.py` dùng lại `SalesForecastDataset` và `EncoderDecoderGRU`;
không dựng lại cửa sổ, chuẩn hóa hoặc biến ngày lễ. Tham số CLI:

```bash
# Kiểm tra replay bằng cùng hàm predict (không ghi file nộp):
.venv-gru/bin/python -m src.predict \
  --checkpoint models/gru_90x16_stride2_plateau_20261130 \
  --cutoff 2017-07-30

# Chế độ nộp mặc định, chỉ chạy tiếp khi replay đạt:
.venv-gru/bin/python -m src.predict \
  --checkpoint models/final --cutoff 2017-08-15 --output submission.csv
```

Trong chế độ nộp, lịch sử đọc từ `data/train_filtered.csv` và cắt tại cutoff. Tương lai
nộp bài đọc từ `data/raw/test.csv`; lịch ngày lễ và metadata cửa hàng cũng
dùng bản raw. `data/raw/` hiện tham chiếu các CSV gốc đã giải nén trong `data/`.
Mapping embedding lấy từ checkpoint, không fit lại. Kết quả được hoàn nguyên
sang log-sales, `expm1` rồi clip không âm. 57 chuỗi theo luật zero không vào
Dataset/model; submission được ghép chính xác theo thứ tự ID của
`data/raw/sample_submission.csv`.

Trước khi ghi submission, replay dùng checkpoint stride=2 cũ và cùng hàm
`predict_forecast`. Replay tái lập đúng nguồn lịch sử của thí nghiệm gốc:
`train_split.csv` đến 14/07 và validation gốc đủ 28.512 dòng đến 30/07.
Replay chạy GRU thuần cho cả 1.782 chuỗi để kiểm tra mốc 0,4381; luật 57
chuỗi gán 0 chỉ áp dụng khi nộp bài. Cửa sổ, đặc trưng, chuẩn hóa và forward
đều dùng cùng Dataset và hàm predictor, không dùng dự báo đã lưu để qua gate.
RMSLE cần khớp 0,4381 với sai số tối đa 1e-4. Nếu sai điểm, sai tập chuỗi,
thiếu checkpoint hoặc ID không khớp, chương trình dừng với mã 2 và không ghi
submission. Không có cờ bỏ qua kiểm tra. Báo cáo replay lưu tại
`models/gru_90x16_stride2_plateau_20261130/predict_pipeline_self_check.json`.

Mốc 0,4381 được giữ với sai số 1e-4. Checkpoint huấn luyện sau cutoff bị
từ chối khi replay, để tránh dùng mô hình final đã thấy nhãn test tự giữ.

## Kiểm tra submission

```bash
.venv-gru/bin/python -m src.check_submission
# Hoặc chỉ định file khác:
.venv-gru/bin/python -m src.check_submission /duong/dan/submission.csv
```

`src/check_submission.py` chỉ đọc dữ liệu và in kết quả, không gọi mô hình
hoặc sửa file. Lỗi cứng trả mã 1: sai 28.512 dòng/hai cột `id,sales`, ID thiếu,
thừa, trùng hoặc sai thứ tự so với mẫu raw; NaN/inf/âm hoặc sales không phải
số; vi phạm luật zero ở 57 chuỗi xác định từ lịch sử gốc kể từ 01/06/2015.
Phải có đủ 912 dòng zero của đúng nhóm này. Nhóm zero được xác định từ lịch
sử, không suy ra bằng cách đếm các chuỗi mà mô hình dự báo bằng 0.

Cảnh báo không thay đổi mã thoát: trung bình tổng bán/ngày theo nhóm hàng
lệch quá 50% so với 31/07–15/08/2017, hoặc tương quan Pearson của `log1p`
với seasonal naive dưới 0,8. Seasonal naive lặp lại lượng bán gốc ngày
09/08–15/08 đến đủ 16 ngày. Nếu lịch sử thiếu hoặc một vector hằng khiến
tương quan không xác định, chỉ in cảnh báo. Mốc nhóm hàng bằng 0 được xử lý
riêng, không chia cho 0.

Checker luôn thống kê max, mean, tỷ lệ zero và 10 dòng sales lớn nhất khi
ID và sales hợp lệ. Nếu chỉ có cảnh báo, vẫn in `SUBMISSION OK` và trả mã 0;
nếu có lỗi cứng thì liệt kê lỗi. Có thể đổi các nguồn tham chiếu bằng
`--sample`, `--test`, `--history`; mặc định dùng CSV gốc trong `data/raw/`.

## Huấn luyện mô hình cuối trên toàn bộ dữ liệu đã lọc

`data/train_filtered.csv` dùng cho refit cuối có đúng 1.321.107 dòng thuộc
1.725 chuỗi, từ 01/06/2015 đến hết 15/08/2017. Tập này gồm 1.265.907 dòng
`train_split` và hai khối validation/test gốc, mỗi khối 27.600 dòng của cùng
1.725 chuỗi, giữ cả sales=0. Bản cũ 1.397.319 dòng được giữ riêng ở
`data/train_filtered_legacy_1397319.csv`. Chi tiết nguồn và hash được ghi ở
`data/train_filtered_final.provenance.json`.

```bash
.venv-gru/bin/python -m src.train_final \
  --data-file data/train_filtered.csv --expected-rows 1321107 \
  --output-dir models/final
```

`src/train_final.py` khởi tạo trọng số từ đầu với seed=42, chạy cố định đúng
3 epoch, không early stopping và không đánh giá/chọn mô hình bằng holdout.
Giữ nguyên encoder–decoder GRU: hidden=48, embedding=8, một lớp, dropout=0,15;
lookback=90, horizon=16, stride=2, batch=512, Adam lr=5e-4 và clip norm=1.
Mapping embedding và cấu hình kiến trúc lấy từ checkpoint stride=2 đã chọn;
không nạp trọng số hoặc optimizer của checkpoint cũ để tiếp tục huấn luyện.

ReduceLROnPlateau giữ nguyên factor=0,5, patience=2, threshold=0/absolute,
min_lr=1e-6. Vì refit dùng toàn bộ dữ liệu nên monitor là train MSE thay vì
holdout. Trong đúng 3 epoch, scheduler chưa thể giảm LR; cả ba epoch dùng
5e-4 như lịch LR của ba epoch đã chọn trước đó.

Đầu ra `models/final/gru_final.pt` là checkpoint cuối epoch 3, gồm trọng số,
optimizer/scheduler state, mapping embedding, 1.725 khóa chuỗi huấn luyện,
quy tắc chuẩn hóa và trạng thái RNG. `models/final/metrics.json` ghi cấu hình,
hash đầu vào/mã mô hình, số dòng/cửa sổ và train MSE từng epoch. Thư mục đầu
ra đã tồn tại sẽ bị từ chối để tránh ghi đè lượt chạy trước.

## Thí nghiệm ensemble 5 seed, quyết định bằng validation

```bash
.venv-gru/bin/python -m src.train_ensemble --stage val
```

Huấn luyện seed 1–5, mỗi seed đúng 3 epoch, chỉ trên `train_split.csv`.
Giữ encoder–decoder GRU 48 hidden, embedding 8, một lớp, dropout 0,15,
lookback=90, horizon=16, stride=2, batch=512, Adam lr=5e-4, clip norm=1 và
ReduceLROnPlateau factor=0,5/patience=2/min_lr=1e-6. Dùng cùng recipe refit
3 epoch nên scheduler theo train MSE và LR giữ 5e-4 ở cả ba epoch. Chỉ seed
thay đổi; chạy hai tiến trình CPU, mỗi tiến trình hai luồng.

`models/ensemble_val/seed_<n>/` chứa checkpoint epoch 3, cấu hình, lịch sử
train và dự báo validation từng dòng. Validation lấy đủ 28.512 dòng gốc
15/07–30/07/2017, 57 chuỗi ngoài train gán 0 và không đưa qua mô hình.
`src/ensemble.py` dùng lại Dataset và GRU, hoàn nguyên về raw log-sales rồi
trung bình đều 5 mô hình. Chỉ sau phép trung bình mới `expm1` và clip không âm;
không trung bình lượng bán hoặc clip từng log trước khi lấy trung bình.

Quy tắc được chốt trước khi huấn luyện trong `manifest.json`: ensemble phải
giảm RMSLE ít nhất **1% tương đối so với seed tốt nhất** mới được coi là cải
thiện rõ rệt. `metrics.json` lưu bảng từng seed, ensemble và quyết định.
Trong giai đoạn này không mở test tự giữ, không sửa `predict.py` hoặc
submission hiện có; hash của các file này được kiểm tra khi tổng hợp.

```bash
# Bị chặn nếu báo cáo validation không đạt điều kiện 1%:
.venv-gru/bin/python -m src.train_ensemble --stage final
```

Giai đoạn final mới dùng `train_filtered.csv` và lưu 5 checkpoint riêng trong
`models/ensemble_final/`, cùng manifest `ensemble.json`. Không ghi đè các
thí nghiệm đã tồn tại. Việc cập nhật predictor nhận danh sách checkpoint chỉ
được thực hiện sau khi ngưỡng validation đạt, không thử lại kiến trúc hoặc
chọn subset seed để thay đổi kết luận.

## MLP direct và blend GRU chỉ trên validation

MLP dùng checkpoint từ các lượt GRU capacity. Sau khi tạo checkpoint GRU
cuối và `submission.csv` như trên, chạy:

```bash
.venv-gru/bin/python -m unittest tests.test_mlp tests.test_direct_features -v
.venv-gru/bin/python -m src.compare_gru_capacity
.venv-gru/bin/python -m src.train_mlp
```

`src/mlp.py` dùng embedding 8 chiều cho store, family và h, ghép với 32
feature số chuẩn hóa rồi qua 256–128–64, ReLU, dropout 0,2 và một đầu ra
log1p(sales). Mô-đun `src/direct_features.py` tạo các đặc trưng lag, trung
bình trượt, trung bình cùng thứ và lịch. H dùng embedding ID 0..15,
tương ứng h=1..16 trong feature gốc.

Mean/std (ddof=0) chỉ fit trên mọi mẫu direct của `train_split.csv`, nhãn
không muộn hơn 14/07/2017. Numeric thiếu được điền mean train, trở thành
0 sau chuẩn hóa. Validation không cập nhật scaler. Cache feature tạm giúp
huấn luyện đủ mẫu mỗi epoch; cache được xóa khi hoàn tất.

Cấu hình cố định: seed 42, batch 4096, Adam lr 1e-3, tối đa 20 epoch,
early stopping patience 3 theo RMSLE toàn bộ validation 28.512 dòng.
ReduceLROnPlateau có patience 1, factor 0,5, min_lr 1e-6. Cả MLP và GRU
áp dụng luật 0 cho 57 chuỗi ngoài train, không đưa chúng vào mô hình.

Checkpoint GRU được cố định trước khi fit MLP: checkpoint tốt nhất trong
các lượt GRU capacity đã hoàn tất; lượt GRU bị ngắt được ghi rõ trong
protocol, không xem như đã hoàn tất. Dự báo GRU raw log đã lưu được đối
chiếu ID/nhãn và RMSLE. Blend thử w_GRU=0;0,1;...;1 trên raw log của hai
mô hình, sau đó mới expm1/clip không âm. Không mở test tự giữ, không thay
đổi `predict.py`, checkpoint final hoặc `submission.csv`.

`models/mlp_val/` lưu scaler, protocol, checkpoint tốt nhất, lịch sử từng
epoch, dự báo validation và bảng blend. `--resume` tiếp tục từ epoch đã
lưu với đúng RNG, optimizer, scheduler và cấu hình, không chọn lại tham số.

Lượt MLP validation đã hoàn tất: best epoch 1, dừng sau 4 epoch, RMSLE
0,42428423. GRU tham chiếu là (b), hidden 128 một lớp, epoch 7, RMSLE
0,39296965; lượt GRU (c) trước đó bị ngắt. Blend tốt nhất trong lưới là
0,8*GRU+0,2*MLP, RMSLE 0,39190166 (giảm 0,2718% so với GRU).
Checkpoint và scaler đã được nạp lại để tái lập đúng từng dự báo validation;
`models/mlp_val/verification.json` ghi kết quả đối chiếu và kiểm tra hash.

## Kết hợp GRU, MLP và TCN

`src/train_tcn_blend.py` huấn luyện TCN và đánh giá tổ hợp trên hai cửa sổ 16
ngày. Sau khi có checkpoint GRU và MLP ở `models/` và dữ liệu gốc ở `data/raw/`,
chạy từ thư mục dự án:

```bash
.venv-gru/bin/python -m src.train_tcn_blend --reference-root . --output outputs/gru_mlp_tcn_raw
```

`src/refine_dl_blend.py` cập nhật MLP và TCN với lịch sử tại từng mốc dự báo.
Submission và kết quả đánh giá đã lưu nằm trong
`submissions/submission_gru_mlp_tcn.csv` và `submissions/gru_mlp_tcn_metrics.json`.

## Quy ước làm việc
- Mỗi người một nhánh: `nhat`, `dung`, `thinh`. Không push thẳng vào `main`.
- Gộp vào `main` bằng Pull Request, có ít nhất 1 người xem.
- Ghi điểm validation và điểm Kaggle vào `submissions/scores.md` sau mỗi lần nộp.
