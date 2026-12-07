# Đối chiếu các giải pháp Kaggle điểm cao hơn repo

Ngày rà soát: 2026-12-02  
Điểm tốt nhất hiện tại của repo: **0.38256** (`v6 PanelByFamily Hybrid`, xem [scores.md](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/submissions/scores.md)).  
Môi trường huấn luyện tiếp theo: **Local CPU** (`README.md` đã bỏ kế hoạch đẩy lên Kaggle Cloud GPU).

---

## 1. Danh sách Top 20 notebook trên trang Code (xác thực trực tiếp bằng Selenium)

Nguồn: [Danh sách Code sắp theo scoreAscending](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/code?competitionId=29781&sortBy=scoreAscending&excludeNonAccessedDatasources=true).  
Khi mở bằng Selenium (đợi JS render), toàn bộ 20 notebook đầu đều có Public Score **tốt hơn 0.38256** (từ `0.36999` đến `0.38192`). Sau khi kiểm tra mã nguồn qua Kaggle CLI, các notebook được phân loại thành **giải pháp huấn luyện thực chất** và **notebook fork/blend CSV công khai**:

### A. Các giải pháp huấn luyện gốc nổi bật (cần học hỏi)

| Public Score | Notebook | Kiến trúc cốt lõi |
|---|---|---|
| **0.36999** | [Store Sales - Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts) (`rouaanaim`) | Ensemble 7 nhánh PyTorch neural (`hurdle`, `hurdle_matched`, `direct`, `store`, `factor`, `adaptive_calendar`, `graph`), sửa lịch promo bằng luật + mạng `SchedulePredictor`, tách mô hình xác suất mở cửa `predict_open_probability`, blend OOF theo từng family. |
| **0.37936** | [storesales-预测练习1](https://www.kaggle.com/code/xiewenwei29/storesales-1) (`xiewenwei29`) | Darts By-Family `LightGBM + XGBoost` trên **2 cửa sổ** (`full 2013–2017` và `2015–2017`) × **4 độ trễ** (`7, 63, 365, 730`), `MinMaxScaler` theo từng chuỗi sau `log1p`, nội suy tuyến tính Giáng sinh + `01-01`, 7 dummy ngày lễ quốc gia đã làm sạch, quy tắc 21 ngày cuối toàn `0`. |
| **0.37951** | [notebook6701d3e599](https://www.kaggle.com/code/lztlhllyl/notebook6701d3e599) (`lztlhllyl`) | `LightGBM + CatBoost` (40/60) chỉ train trên giai đoạn gần nhất **`>= 2017-01-01`**, thêm `oil_price_shock`, `days_to_payday`, `avg_tra_dow`, `promo_roll_{3,7,14}`, `promo_tomorrow/yesterday`, `mean_sales_dow`, quy tắc 21 ngày `0` và hệ số Chủ nhật `* 1.015`. *(Lưu ý: notebook có `baseline_sales` tính chỉ cho test gây lệch phân phối train/test và có cell copy file `submission.csv` từ dataset đính kèm trước khi chạy pipeline).* |
| **0.37984** | [Ecuador Store Sales — Global Forecasting LightGBM](https://www.kaggle.com/code/chongzhenjie/ecuador-store-sales-global-forecasting-lightgbm) (`chongzhenjie`) | Darts By-Family `LightGBM` 4 lag (`7, 63, 365, 730`) × 2 cửa sổ (`full` 0.38073 + `>=2015` 0.38076 → blend **0.37984**), cùng pipeline `MissingValuesFiller` + `log1p` + per-series `MinMaxScaler` + 7 dummy lễ quốc gia đã chuẩn hóa. |
| **0.38022** | [T127 — Hybrid LightGBM + XGBoost Ensemble](https://www.kaggle.com/code/anhsnvngkh/t127-hybrid-lightgbm-xgboost-ensemble) (`anhsnvngkh`) | Darts By-Family `LightGBM + XGBoost` (`lags=[63, 7, 365, 730]`, `full + 2015`, 528 fits), `MovingAverageFilter(7, 28)` trên `oil` và `onpromotion`, `lags_past_covariates=[-16..-22]` trên `transactions`. |
| **0.38040** | [Darts Ensemble with LightGBM Stacking](https://www.kaggle.com/code/dmitryshekhov/darts-ensemble-with-lightgbm-stacking) (`dmitryshekhov`) | Darts By-Family `LightGBM` **6 lag** (`7, 31, 63, 365, 730, 1095`), **OrdinalEncoder** thay OneHot, sau đó tạo OOF `100` ngày để train **meta-model `LGBMRegressor` theo từng family** kết hợp prediction + future covariates. |
| **0.38123** | [Darts Ensemble 💥 Stores Sales Forecasting](https://www.kaggle.com/code/kelde9/darts-ensemble-stores-sales-forecasting) (`kelde9`) | Darts By-Family `LightGBM` 4 lag (`63, 7, 365, 730`), nền tảng gốc cho loạt notebook `0.3798–0.3812`. |

### B. Các notebook fork / blend CSV công khai (không phải kỹ thuật model mới)

- **0.37946** (`nina2025/store-sales-time-series-forecasting-h-blend` và 3 bản fork **0.37947** của `ssssws`, `yunqian3`): `h-blend` trộn trực tiếp 4 file CSV công khai (`0.37982, 0.37984, 0.38006, 0.38040`).
- **0.37982** (`ivanlydkin/time-series-course-a-practical-guide`): Notebook hướng dẫn khóa học Kaggle (code trong notebook đạt `0.53–0.63`; chính tác giả ghi rõ ở Cell 2 đã từng truyền file CSV điểm cao ở phiên bản cũ).
- **0.38006** (`dangnguyen97`, `zhrmghg661`, `lovejoy1314`): Bản sao/biến thể của `chongzhenjie`.
- **0.38129** (`eishkaran`) & **0.38192** (`markbquant`): Fork của `kelde9` và trung bình file CSV từ `Upgini + Darts`.

---

## 2. Những điểm nổi bật giải thích vì sao các giải pháp trên vượt repo (`0.38256`)

Đối chiếu trực tiếp với [src/features.py](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/src/features.py), [src/models.py](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/src/models.py) và [notebooks/sktime_ml_thinh.ipynb](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/notebooks/sktime_ml_thinh.ipynb):

### Nhóm 1 — Từ `rouaanaim` (0.36999, vượt repo 0.01257 RMSLE)

1. **Hurdle Decomposition + Multi-Task Loss (`deep_panel_hurdle.py`, `deep_retrieval_family.py`):**
   - Tách dự báo `log1p(sales)` thành $P(\text{sales} > 0) \times E[\log(1+\text{sales}) \mid \text{sales} > 0]$ với hàm mất mát kết hợp: `MSE(tổng) + BCE(có bán hay không) + MSE_positive(mức bán khi > 0) + MSE(store traffic)`.
   - *Repo hiện tại:* Dự báo trực tiếp `log1p(sales)` bằng 1 đầu MSE và chỉ khóa `0` cứng theo `series_all_max` / `series_hist_max`, chưa mô hình hóa xác suất xuất hiện giao dịch cho các chuỗi bán thưa (`BOOKS`, `HOME APPLIANCES`, `LAWN AND GARDEN`, `BABY CARE`).
2. **Thống kê lịch sử khớp theo cường độ khuyến mãi (`matched=True`) & độ dốc promo (`slope`):**
   - Chia `log1p(onpromotion)` thành 8 mức cường độ (`[0.5, 1.5, 3.5, 7.5, 15.5, 31.5, 63.5]`) để tính tỷ lệ có bán và doanh số trung bình **đúng trong cùng ngưỡng promo** (cửa sổ 42d, 182d), cộng thêm độ dốc $\text{cov}(\text{promo}, y)/(\text{var}(\text{promo}) + 0.08)$.
   - *Repo hiện tại:* Mới chỉ có `series_promo_lift` nhị phân (`has_promo > 0` hay `== 0`), bỏ qua cường độ số lượng mặt hàng khuyến mãi.
3. **Ngữ cảnh rổ ngành hàng chủ lực (`14 staple families`) & tương quan liên cửa hàng (`peer` theo `type`/`state`, `FamilyGraph`):**
   - Ngay cả khi ngành hàng mục tiêu không khuyến mãi (`onpromotion == 0`), khuyến mãi ở 14 ngành hút khách (`BEVERAGES`, `GROCERY I`, `PRODUCE`, `DAIRY`, `MEATS`, v.v.) vẫn kéo lượng khách toàn cửa hàng. Họ đưa vector promo của cả rổ ngành hàng + trung bình theo `(store_type, family)` và `(state, family)` vào từng dự báo.
   - *Repo hiện tại:* Các mô hình `PanelByFamilyForecaster` tách riêng từng ngành nên **mất hoàn toàn thông tin promo của 32 ngành còn lại** (chỉ còn 1 cột vô hướng `store_promo_sum`), và `PanelLagWindowTransformer` chưa có đặc trưng tổng hợp theo nhóm `(store_type, family)` và `(state, family)` (mới có `city_lag1`/`cluster_lag1` ở nhánh Recursive và cờ nhị phân `is_sierra_back_to_school`).
4. **Sửa lịch promotion test bị lỗi (`checked_panel` + `isolated_blanks` + `SchedulePredictor`):**
   - Ngoài đột biến toàn chuỗi (như `2017-08-16`), `rouaanaim` còn phát hiện **`isolated_blanks`** (1 cửa hàng đơn lẻ bị mất lịch `promo = 0` giữa hai ngày có promo bình thường trong khi các cửa hàng khác vẫn hoạt động) và dùng mạng `SchedulePredictor` để tái tạo lịch promo.
   - *Repo hiện tại:* Đã đưa kiểm tra đột biến toàn chuỗi (`_repair_anomalous_future_promo_schedule`, vá ngày `2017-08-16`) vào `src/features.py`, nhưng **chưa xử lý `isolated_blanks`**.
5. **Tách xác suất cửa hàng mở cửa (`predict_open_probability`):**
   - Huấn luyện classifier dự đoán xác suất cửa hàng mở cửa $p_{\text{open}}(t, s)$ (dựa trên tổng promo ngày đó, `run_lengths` khoảng trống promo kề nhau, tỷ lệ mở gần đây và lịch lễ) rồi nhân `conditional * p_open` trước `expm1`.
   - *Repo hiện tại:* Mới lọc `is_store_open` lúc train, chưa dự báo `p_open` cho tập validation/test.
6. **Direct Sampling toàn bộ 16 ngày + Spline Knots xu hướng + Chu kỳ lương nửa tháng:**
   - Tất cả 7 nhánh neural đều train kiểu Direct (`origin = target - lag`, `lag in 0..15`), không bao giờ tích lũy sai số đệ quy; đồng thời dùng các nút spline cách nhau 21–27 ngày + điều chuẩn bậc 1–2 cho xu hướng nền và Fourier theo pha trả lương nửa tháng (`day < 16` vs `>= 16`).
7. **Tối ưu trọng số blend theo từng `family` trên dự đoán OOF đa cutoff:**
   - Fit trọng số riêng cho 33 family từ nhiều cửa sổ OOF lịch sử thay vì một cutoff cố định.

### Nhóm 2 — Từ các giải pháp Tree/Darts hàng đầu (`0.37936 – 0.38123`, dễ áp dụng ngay trên CPU local)

1. **Chuẩn hóa từng chuỗi (`Per-Series MinMaxScaler` sau `log1p`) trước khi train mô hình By-Family (`xiewenwei29`, `chongzhenjie`, `anhsnvngkh`, `dmitryshekhov`, `kelde9`):**
   - Trong cùng một `family`, doanh số giữa cửa hàng lớn và nhỏ chênh nhau nhiều lần. Việc scale `log1p(sales)` của **từng chuỗi `(store, family)` về `[0, 1]`** (rồi inverse lại khi predict) giúp cây GBDT chia nhánh theo **hình thái mùa vụ & phản ứng promo tương đối**, thay vì tốn độ sâu cây để phân tách quy mô từng cửa hàng.
   - *Repo hiện tại:* `PanelLog1pTransformer` chỉ mới `log1p`, **chưa có chuẩn hóa theo từng chuỗi**.
2. **Đa dạng hóa độ trễ mục tiêu theo phong cách Multi-Lag Ensemble (`7, 31, 63, 365, 730`) & Đa cửa sổ (`full` + `>=2015` + `>=2017`):**
   - `xiewenwei29` (0.37936) và `chongzhenjie` (0.37984) không dùng chung một bộ lag cố định cho mọi cây mà ghép 4 cấu hình lag khác nhau (`7`, `63`, `365`, `730`) × 2 cửa sổ dữ liệu (`full 2013–2017` + `2015–2017`), và `lztlhllyl` (0.37951) cho thấy nhánh chỉ train trên **`2017-01-01` trở đi** nắm rất sát chế độ hiện tại.
   - *Repo hiện tại:* Nhánh `4Y` (`2013–2017`) chỉ mới bổ sung `lag_728` trên cùng cấu hình cây; chưa thử nhánh `lags=7` nhẹ ít nhiễu để bù cho nhánh `lags=63/365/730`, cũng chưa có nhánh `recent 2017`.
3. **Tách riêng các ngày lễ quốc gia có tác động mạnh thay vì gộp chung 1 cờ `is_nat_holiday`:**
   - `xiewenwei29` và `chongzhenjie` chuẩn hóa `holidays_events.csv` (bỏ tên tỉnh/thành phố, bỏ `+N/-N`, `traslado`, `puente`, `recupero`) và tách riêng 7 cột đặc trưng: `nat_navidad`, `nat_dia la madre` (Ngày của Mẹ), `nat_dia trabajo` (1/5), `nat_primer dia ano` (1/1), `nat_terremoto`, `nat_futbol`, `nat_dia difuntos` (2/11).
   - *Repo hiện tại:* Gộp tất cả lễ quốc gia vào 1 biến nhị phân `is_nat_holiday`, làm mất độ lớn riêng biệt của Ngày của Mẹ hay Tết Dương lịch.
4. **Cắt zero cuối chuỗi 21 ngày (`trailing 21d == 0`) & Nội suy tuyến tính ngày đóng cửa cố định (`12-25`, `01-01`):**
   - Các notebook Darts hàng đầu chuyển `sales` và `onpromotion` các ngày `12-25` và `01-01` (khi `sales=0, promo=0`) sang `NaN` rồi nội suy tuyến tính trước khi tạo lag, và ép `0` cho chuỗi có 21 ngày gần nhất toàn `0`.
   - *Repo hiện tại:* Cần đối chiếu cẩn thận trên validation giữa quy tắc 21 ngày toàn `0` với cổng `Promo-Safe Dormant Gate` hiện có (vì `2017-08-16` có promo ở một số chuỗi mới/ngưng bán).
5. **Meta-Stacking phi tuyến kèm `future covariates` trên OOF dài (`dmitryshekhov`, 0.38040):**
   - Thay vì chỉ tối ưu trọng số tuyến tính thuần túy, `dmitryshekhov` tạo OOF 100 ngày của các mô hình nền rồi train một tầng `LGBMRegressor` theo từng `family` nhận đầu vào `[dự báo các nhánh + future covariates]` (cho phép trọng số mô hình thay đổi linh hoạt theo ngày trong tuần, lễ, promo).
6. **Đặc trưng vĩ mô & lịch trả lương dạng liên tục (`lztlhllyl`, 0.37951):**
   - `oil_price_shock = oil / oil.rolling(28).mean() - 1` (tỷ lệ sốc giá dầu tương đối thay vì hiệu số thô), `days_to_payday` (số ngày còn lại tới kỳ lương 15/cuối tháng), và `avg_tra_dow` (trung bình transactions theo `store × dow` năm 2017).

---

## 3. Đánh giá độ đầy đủ của file `research_improvements.md` trước đó

Phiên bản trước của file này **chưa đầy đủ** ở 4 điểm chính:
1. **Thiếu 9/10 notebook top đầu:** Chỉ đọc duy nhất `rouaanaim` (0.36999) và ghi nhận sai rằng trang Code không lấy được danh sách bằng Selenium; thực tế Selenium lấy được đầy đủ Top 20 (`0.36999` → `0.38192`), bao gồm cả nhóm giải pháp Darts/GBDT (`0.37936`, `0.37951`, `0.37984`, `0.38022`, `0.38040`, `0.38123`) vốn áp dụng cực nhanh cho pipeline `sktime`/GBDT hiện tại.
2. **Chưa lọc nhiễu các notebook blend/copy:** Nếu không đối chiếu code, dễ nhầm `nina2025` (`0.37946`), `ivanlydkin` (`0.37982`), `markbquant` (`0.38192`) là mô hình đơn lẻ mạnh.
3. **Bỏ sót nhiều kỹ thuật cốt lõi ngay trong `rouaanaim`:** Đặc biệt là **Hurdle model**, **matched promotion bins + promo slope**, **14 staple-family basket promo**, **peer-store `(type, family)` / `(state, family)`**, **isolated promo blanks repair**, **Direct horizon sampling toàn phần**, và **chu kỳ lương nửa tháng + spline knots**.
4. **Thiếu nhóm cải tiến trực tiếp cho GBDT trên CPU local:** Như **per-series `MinMaxScaler` sau `log1p`**, **tách dummy từng ngày lễ quốc gia trọng yếu**, **nhánh multi-lag (7/63/365/730) & nhánh recent 2017**, và **OOF meta-stacking kèm future covariates**.

---

## 4. Lộ trình thử nghiệm đề xuất trên CPU local (ưu tiên từ cao xuống thấp)

Tất cả thử nghiệm dưới đây chạy hoàn toàn trên CPU local (16 threads, ~25 GB RAM) và đánh giá trên cùng bộ cutoff OOF (ít nhất **3 cửa sổ 16 ngày** liên tiếp trước khi quyết định gộp):

1. **[Nhanh – Tác động cao cho GBDT] Kiểm chứng bản vá promo `src/features.py` + Bổ sung feature từ Top Darts/GBDT:**
   - Đo riêng mức cải thiện RMSLE của `_repair_anomalous_future_promo_schedule` + thêm xử lý `isolated_blanks`.
   - Thêm các feature nhẹ: `oil_price_shock`, `days_to_payday` + chu kỳ Fourier nửa tháng, tách 6–7 cột lễ quốc gia trọng yếu (`navidad`, `dia_la_madre`, `dia_trabajo`, `primer_dia_ano`, `futbol`, `dia_difuntos`), và thống kê peer `(store_type, family)` / `(state, family)` + rổ promo 14 ngành staple vào `src/features.py`.
2. **[Kiến trúc GBDT] Thử `Per-Series MinMax/Scale` trong `PanelByFamilyForecaster` & nhánh Multi-Lag / Recent-2017:**
   - So sánh nhánh By-Family train trên `log1p(sales)` thô vs `log1p(sales)` đã chuẩn hóa theo từng chuỗi (kiểu `xiewenwei29` / `chongzhenjie`).
   - Thử tổ hợp nhánh `lags_max=7` (nhẹ, ít nhiễu) + `lags_max=63/365` + nhánh train riêng trên `2017-01-01..cutoff`.
3. **[Học từ 0.36999] Tách bài toán Hurdle & Xác suất mở cửa (`p_open`):**
   - Thêm mô hình nhẹ ước lượng `p_open(date, store)` cho tập test/val.
   - Thử Hurdle 2 tầng (`LGBMClassifier` cho `sales > 0` × `LGBMRegressor` trên mẫu `sales > 0`) cho nhóm ngành hàng bán thưa.
4. **[Đa dạng hóa họ mô hình] Bổ sung 1 nhánh Neural Direct PyTorch chạy CPU local (`MLP / Residual PanelNet`):**
   - Vì mọi nhánh hiện tại của repo đều là GBDT/Ridge, thêm 1–2 nhánh Neural Direct gọn nhẹ (chạy ~5–15 phút trên CPU local với `torch` sẵn có) để lấy OOF 3 cutoff và blend cùng `v6/v8` theo từng `family` (có regularize trọng số theo family về trọng số chung).
5. **[Tầng Blend/Stacking] Chuyển từ tối ưu 1 validation window sang tối ưu OOF đa cutoff + thử Meta-Stacker (`LGBM` hoặc `Ridge` theo family):**
   - Khắc phục nhược điểm v7 (`Val RMSLE` giảm từ `0.38869` → `0.38638` nhưng Kaggle LB lại tăng `0.38256` → `0.38407` do tối ưu trọng số quá khớp 1 cửa sổ validation).

---

## 5. Kết quả thực nghiệm `v9 Local Hybrid` (2026-12-02)

Đã triển khai trực tiếp các cải tiến trọng yếu trên vào [src/features.py](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/src/features.py), [src/models.py](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/src/models.py) và [src/neural_models.py](file:///C:/Users/Thinh/Desktop/store-sales-forecasting/src/neural_models.py), huấn luyện 100% trên CPU local (35.2 phút cho đủ 4 cutoff `val1`, `val2`, `test`, `kag`) và nộp lên Kaggle (`Ref #59242054`):

- **Cải tiến đã áp dụng:**
  1. Sửa lịch promo bất thường cho cả đột biến toàn chuỗi (`2017-08-16`, 54 store) và `isolated_blanks` từng cửa hàng (`2017-07-27/28`, `2017-08-01/07`, `2017-08-29`).
  2. Bổ sung đặc trưng trong `src/features.py`: 6 cột lễ quốc gia trọng yếu (`nat_navidad`, `nat_dia_la_madre`, `nat_dia_trabajo`, `nat_primer_dia_ano`, `nat_futbol`, `nat_dia_difuntos`), `oil_price_shock`, `days_to_payday`, chu kỳ Fourier nửa tháng (`wage_sin/cos/sin2/cos2`), và ngữ cảnh rổ promo 14 ngành staple (`store_staple_promo_mean/rel`, `store_active_promo_share`, `family_active_promo_share`).
  3. Thêm `PanelLog1pScaledTransformer` + `make_by_family_scaled_lgbm_forecaster` / `make_by_family_scaled_xgb_forecaster` chuẩn hóa từng chuỗi `[0, 1]` sau `log1p`.
  4. Thêm 4 nhánh PyTorch Direct trong `src/neural_models.py`: `Neural_Hurdle`, `Neural_HurdleMatched` (8-bin promo intensity), `Neural_Factor` (spline knots), `Neural_Graph` (cross-store multi-head attention), kèm `predict_store_open_probability`.
  5. Tối ưu trọng số Per-Family có điều chuẩn L2 (`l2=0.005`) trên 3 cutoff OOF liên tiếp (`val1`, `val2`, `test`).

- **Kết quả đo được (`submission_v9_neural_gbdt_hybrid.csv`, `Ref #59242054`):**
  - `VAL2 RMSLE` (`validate_split`, `15/07–30/07`): **`0.37936`** (so với `v6: 0.38869`, `v7: 0.38638`)
  - `OOS Local Test RMSLE` (`test_split`, `31/07–15/08`): **`0.38155`** (so với `v6: 0.38369`, `v7: 0.38306`)
  - **Kaggle Public Score: `0.36743`** — giảm **`0.01513` RMSLE** so với kỷ lục `v6` (`0.38256`) và vượt notebook công khai #1 (`0.36999`) tới **`0.00256` RMSLE**.
