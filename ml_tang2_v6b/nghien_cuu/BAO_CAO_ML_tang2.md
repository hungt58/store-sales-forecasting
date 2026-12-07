# Hệ thống học máy tầng 2 trên bản 0,36634 — kết quả và lựa chọn

## 1. Kiến trúc
1. **Tầng 0, dự báo gốc sạch** (`pp/ml/build.py`).
   - Công thức giống hệt bản 0,36634 (blend H2 22 nhánh + d28 a = 0,10).
   - Trọng số blend của mọi kỳ có nhãn không bao giờ thấy kỳ test, nên test là holdout đúng nghĩa.
   - pb ở kỳ test = 0,37721, khớp mốc.
2. **Tầng 1, đặc trưng** (`pp/ml/core.py`).
   - Danh tính: họ, cửa hàng, thành phố, loại, cụm.
   - Lịch: h, thứ, ngày trong tháng, lễ.
   - Chênh giữa dự báo và lịch sử: m7, m14, m28, m56, cùng thứ, năm trước, ngày cuối.
   - Khuyến mãi: mức, mức 28 ngày, độ nhảy.
   - Trạng thái chuỗi: tỷ lệ ngày 0, giao dịch.
   - Độ lệch của 22 nhánh so với pb (stacking theo ngữ cảnh), độ phân tán, neural − GBDT.
3. **Tầng 2, học sai số** trong không gian log1p, dự báo ngoài mẫu theo kỳ (LOWO).
4. **Tầng 3, Optuna** (`pp/ml/search.py`, 26 trial).
   - Không gian tìm: cấp căn giữa, cây, regularization, nhóm đặc trưng bỏ đi, α.
   - Mục tiêu: TB Δ + 0,25 × Δ xấu nhất, trên 7 kỳ trong (p16a, p16c, p16b, p17h2, p17h1, val1, val2).
   - Kỳ test để dành làm holdout cuối.
5. **Chọn và xuất** (`pp/ml/finalize.py`, `finalize2.py`, `cv_ens.py`). Mô hình cuối học trên cả 8 kỳ rồi áp vào kag.

## 2. Phát hiện chính
- **Học thẳng sai số làm xấu đi ở mọi kỳ** (α = 1: +0,001 đến +0,008). Lý do: phần lớn sai số là độ lệch chung của cả kỳ, và độ lệch này không chuyển được sang kỳ khác. Đây cũng là lý do các lần dịch mức trước đều thất bại trên LB.
- **Căn giữa mục tiêu theo (kỳ × chuỗi)** chỉ học hình dạng theo ngày bên trong từng chuỗi; trung bình 16 ngày của mỗi chuỗi giữ nguyên. Cách này cải thiện ổn định:
  - CV trung bình −0,00026, tốt hơn ở 6/7 kỳ (p16b luôn kém nhẹ).
  - Holdout test −0,00079. Riêng các ngày không lễ: −0,00028.
- **Căn giữa theo kỳ × họ** (học thêm chênh lệch giữa các cửa hàng): CV −0,00017; holdout xấu đi nếu tính SCHOOL, −0,00037 nếu bỏ SCHOOL.
- **Stacking tuyến tính theo ngữ cảnh** (ridge, trọng số theo họ/h/khuyến mãi/trạng thái/mức): tốt nhất chỉ −0,00002. Trọng số giữa các nhánh đã chạm trần.
- **CatBoost** cùng thiết lập: CV −0,00004 (3/7 kỳ), yếu hơn LightGBM.
- **Đặc trưng quan trọng** (gain): độ lệch nhánh 27%, cửa hàng 21%, họ 18%, ngày trong tháng 4%, h 3%, thứ 3%. Nghĩa là mô hình học nhánh nào đáng tin về nhịp ngày, cho từng cửa hàng và họ.
- **Thận trọng:** khoảng 65% mức cải thiện trên holdout đến từ cuối tuần lễ 12–13/8, mà kỳ Kaggle không có lễ quốc gia. Kỳ vọng thực tế cho Kaggle vì vậy là khoảng −0,0002 đến −0,0003 (CV và phần không lễ của holdout), không phải −0,0008.

## 3. Lựa chọn (thư mục `ml_subs/`)

| Ưu tiên | File | Cơ chế | CV 7 kỳ | Holdout test (ngày không lễ*) | Dòng đổi, RMS Δlog | Rủi ro chính |
|---|---|---|---|---|---|---|
| **1** | `submission_v18d_ml_R6_top5_winser_a030.csv` | TB 5 cấu hình LightGBM tốt nhất × 2 seed, căn giữa theo chuỗi, α = 0,3 | ≈ −0,00022, 6/7 (từng cấu hình) | −0,00059 (−0,00016) | 28.512, 0,0070 | Hình dạng theo ngày trong kỳ Kaggle khác các kỳ đã học |
| 2 | `submission_v18d_ml_R1_winser_a040.csv` | Cấu hình Optuna tốt nhất × 3 seed, α = 0,4 | −0,00025, 6/7 | −0,00079 (−0,00021) | 28.512, 0,0098 | Như trên; α lớn hơn nên chịu rủi ro cấu hình nhiều hơn |
| 3 | `submission_v18d_ml_R5_winser_a040_noSCH.csv` | R1 nhưng giữ SCHOOL như mốc | ≈ R1 | −0,00076 (−0,00020) | 27.648, 0,0096 | Mất phần lợi nhỏ ở SCHOOL; tránh rủi ro đợt tựu trường |
| 4 | `submission_v18d_ml_R7_lgb_cat_a040.csv` | TB LightGBM + CatBoost, α = 0,4 | −0,00018, 6/7 | −0,00073 (−0,00016) | 28.512, 0,0080 | CatBoost yếu hơn, làm loãng tín hiệu |
| 5 | `submission_v18d_ml_R3b_winfam_noSCH.csv` | Cơ chế khác: căn giữa theo kỳ × họ (học chênh lệch giữa cửa hàng và theo ngày), bỏ SCHOOL, α = 0,2 | −0,00017 (có SCHOOL) | −0,00037 (−0,00010) | 27.648, 0,0057 | Có thành phần mức theo cửa hàng, giống các lần chỉnh mức từng thất bại |

\* ΔMSE trên phần ngày không lễ quy đổi ra ΔRMSLE.

Các file khác: `R2_winser_a020` (R1 với α = 0,2, rất thận trọng), `R4_catboost_winser`, `R3_winfam` (gồm SCHOOL; không khuyến nghị).

## 4. Vì sao lần này khác các lần trước
- Các lần thất bại (L2, a = 0,15, p16b, B9, dịch lễ) đều là thay đổi mức hoặc trọng số chung, cỡ ≤ 1e-4 trên CV.
- Lần này điều chỉnh có trung bình bằng 0 trong mỗi chuỗi, nên tổng doanh số kỳ Kaggle gần như không đổi (+0,02%). Mô hình không thể "dịch nhầm mức".
- Mức cải thiện CV lớn gấp 2–3 lần trước đây, và cùng chiều ở 7/8 kỳ (gồm holdout chưa từng dùng khi tìm).
- Ước lượng chủ quan: khả năng R6 thấp hơn 0,36634 khoảng 65–75%.

## 5. Tái lập
```
python pp/ml/build.py          # dự báo gốc sạch
python pp/ml/search.py 26      # Optuna
python pp/ml/ctx_stack.py      # stacking tuyến tính (đối chứng)
python pp/ml/finalize.py       # holdout + xuất R1–R5 (đọc pp/ml/candidates.json)
python pp/ml/cv_ens.py         # CV LightGBM/CatBoost/trộn
python pp/ml/finalize2.py      # R6, R3b, R7
```

## 6. Kết quả Kaggle vòng 1 và vòng 2 (7/12/2026)
- R1 (`submission_v18d_ml_R1_winser_a040.csv`): **Public 0,36608**, tốt hơn 0,36634 là −0,00026, khớp CV (−0,00025). Đây là **mốc mới**.
- R6 (top5, α 0,3): 0,36614.
- **Vòng 2:** thêm đặc trưng hình dạng trong chuỗi, gồm pb đã căn giữa, nhịp thứ lịch sử, độ lệch so với nhịp lịch sử, năm trước đã căn giữa, khuyến mãi đã căn giữa, độ lệch 22 nhánh đã căn giữa, ngày lương. Optuna bỏ các đặc trưng mức thô.
  - CV tốt nhất: −0,00034 (vòng 1: −0,00025).
  - Holdout −0,00098; riêng ngày không lễ −0,00025 (R1: −0,00028).
- **Thứ tự nộp vòng 2:**
  1. V2d (TB top5 v2 + R1, α 0,4): holdout −0,00091, ngày không lễ −0,00028, tốt nhất trong các bản.
  2. V2a (top5 v2, α 0,4): CV tốt nhất.
  3. V2c (α 0,5).
  4. V2e (bỏ SCHOOL).
  5. V2b (một cấu hình).

## 7. Vòng 2–4: kết quả LB và đánh giá lại (7/12/2026)
- LB: V2a 0,36598; V2d 0,36601; **V3c (top5 v3, α 0,6) 0,36585 — mốc tốt nhất hiện tại**.
- Vòng 3 thêm đặc trưng hình dạng lịch sử dài (nhịp thứ 8 tuần theo chuỗi/họ/giao dịch, năm −2, xu hướng theo h).
- Thêm kỳ huấn luyện: p15b (cutoff 15/8/2015) giúp TB rất ít (−0,000013) và làm kém p17h1, val1 (gần Kaggle nhất) → dừng dựng p17j (giữ cache), bỏ p15c.
- Adaptive Alpha theo 9 tiêu chí (họ, h, thứ, mức, biên độ, tỷ lệ 0, lễ, khuyến mãi): không thắng α chung → loại. α chung: CV tối ưu 0,5, test 0,7–0,8; giữ 0,6.
- Trọng số theo độ gần thời gian: trên 7 kỳ cũ làm kém; thêm p15b + half-life 365: kỳ gần +0,000028, test −0,000026 → hòa. Xuất V4a, V4b làm dự phòng (khác V3c 0,003–0,005 RMS log).
- Nhận định: tầng học sai số đã gần trần (các hướng rẻ còn lại 1e-5–5e-5). 0,364xx cần nguồn tín hiệu mới ở tầng nền.

## 8. Chẩn đoán trần cải thiện (7/12/2026, chiều)
- Hướng phân cấp: mô hình trực tiếp cấp cửa hàng/họ kém hơn cộng dồn từ 22 nhánh ở 9/9 kỳ; reconciliation không có lợi.
- Oracle: chênh lệch trong mẫu lớn (chọn nhánh theo chuỗi −0,03), nhưng chọn ngoài mẫu kém đi ở 6/6 kỳ → nhiễu.
- Cơ hội lớn nhất về lý thuyết là mức 16 ngày của từng chuỗi (oracle −0,02), nhưng sai lệch mức không lặp lại giữa các kỳ (tương quan ≈ 0) và GBDT học mức từ đặc trưng làm kém đi ở mọi kỳ.
- Phần theo ngày: oracle mức + nhịp thứ thật của chuỗi không tốt hơn pb → phần còn lại chủ yếu là nhiễu ngày.
- Kết luận có bằng chứng: với dữ liệu hiện có, phần học được là hình dạng trong chuỗi (đã khai thác ở V3c). Chi tiết số liệu: pp/PREREG.md.

## 9. Vòng 5–6 (7/12/2026 tối)
- V5b (mô hình mức 16 ngày, chỉnh mức tương đối): LB 0,36606, kém V3c → dừng hướng chỉnh mức (cả 3 lần chỉnh mức đều thua LB; chỉnh hình dạng thắng cả 3 vòng).
- Quy trình đánh giá kiểu Kaggle: p16b, p16c, p17h1, p17h2, p15b có nền dựng giống hệt kag. Trên đó V3 co ~30% so với nền sạch; V5b không co.
- Mô hình hình dạng độc lập (pp/hier/shape2.py): học ly − TB16 trên ~4,5 triệu mẫu từ mốc cắt lịch sử. Trộn trực tiếp kém ở val2/test → không dùng.
  Làm ĐẶC TRƯNG cho V3: CV 7 kỳ −0,00038 → −0,00050 (6/7), test −0,00122 → −0,00124 → V6a (top5×2 seed, α0,6), V6b (TB với V3c).
