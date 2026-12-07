# Đăng ký trước (viết lúc 2026-12-05 ~23:55, trước khi có kết quả p16c)

## Quy tắc chấp nhận chung cho mọi phương pháp hậu xử lý
- Tham số chỉ học trên các kỳ khác (LOWO, 5 kỳ: p16a, p16b, val1, val2, test; p16c thêm khi có), chấm trên tập sạch
  (bỏ CH 18, 52 ở p16a; 18, 25, 52 ở p16b — đóng cửa/chưa mở).
- Giữ phương pháp nếu: (1) Δ trung bình LOWO ≤ −0,0002; (2) tốt hơn ở ≥ 4/5 kỳ; (3) kỳ test (chấm tiến thật sự) không xấu hơn.
- Vì bài học L2 = 0,02 và a = 0,15: mức −0,0001 không đủ.

## Giả thuyết mùa vụ của độ lệch cấp kỳ (H_season)
Quan sát: độ lệch TB log của baseline theo kỳ: p16a −0,027, test −0,025 (cùng lịch 31/7–15/8 hai năm);
p16b +0,033 (16–31/8/2016, cùng lịch với kag); val2 +0,015 (15–30/7/2017); val1 −0,002.
Dự đoán kiểm chứng: kỳ p16c (15–30/7/2016, cùng lịch val2) có độ lệch TB > 0 và ≥ +0,01 trên tập sạch.
- Nếu đúng (cùng dấu val2, |≥ 0,01|): xem xét dịch toàn cục kag bằng một nửa độ lệch của p16b (co rút 0,5), chỉ ngoài SCHOOL.
- Nếu sai: bác bỏ H_season, không dịch.

# Đăng ký trước lần 2 (2026-12-06, trước khi chạy p17h1, p17h2)

Bối cảnh: LB tính trên toàn bộ test. 28 ngày nền của kag chứa lễ Primer Grito (thứ Năm 10/8, nghỉ bù thứ Sáu 11/8/2017) và cuối tuần
12–13/8 yếu hơn 15–20%. Kỳ có nhãn duy nhất cùng cấu trúc là p16b (lễ 10/8/2016, bù 12/8) và nó bị dự báo thấp +0,033.
Giả thuyết H_hol: khi kỳ nền kết thúc ngay sau một cuối tuần lễ dài (lễ rơi vào 2–5 ngày trước cutoff), blend dự báo thấp cả kỳ.

Kiểm chứng: tạo 2 kỳ có cùng cấu trúc (lễ thứ Sáu + cuối tuần, cutoff thứ Ba sau đó):
- p17h1: cutoff 2017-05-30, dự báo 31/5–15/6/2017 (Batalla de Pichincha bù thứ Sáu 26/5)
- p17h2: cutoff 2017-04-18, dự báo 19/4–4/5/2017 (Viernes Santo 14/4)
Baseline giống bản 0,36634 (trọng số ngoài SCHOOL từ p16a+val1+val2+test, SCHOOL từ val1+val2+test, d28 a = 0,10).
Dự đoán: độ lệch TB ngoài SCHOOL (tập sạch) ≥ +0,01 ở CẢ HAI kỳ.
- Nếu đúng cả hai: xem xét dịch toàn cục kag lên bằng một nửa TB độ lệch của p16b, p17h1, p17h2 (ngoài SCHOOL), chấm LOWO trên các kỳ lễ.
- Nếu sai ở một kỳ trở lên: bác bỏ H_hol, không dịch.

## Kết quả H_hol (2026-12-06)
- Độ lệch TB ngoài SCHOOL (tập sạch): p17h1 +0,0117, p17h2 +0,0197 (bỏ CH 52) → ĐÚNG cả hai kỳ. p16b +0,0295.
- Dịch LOWO trên 3 kỳ lễ: p16b −0,00052, p17h1 −0,00018, p17h2 −0,00038; TB −0,00036; tốt hơn 3/3 → đạt quy tắc.
- Kỳ không lễ: 1/5 lệch dương (val2), nên tín hiệu gắn với cấu trúc lễ chứ không phải dịch chung.
- Độ bền: 10/32 họ dương ở cả 3 kỳ (4 âm cả 3); 67–80% cửa hàng lệch dương.
- Xuất bản thử nghiệm: kag ngoài SCHOOL +0,01016 log1p → submission_v18d_H2_amp28_p16_hol_shift_thu_nghiem.csv. Mốc 0,36634 giữ nguyên.
- Kèm theo: B9 (nền cùng thứ) xấu đi ở p17h1 +0,00027 và p17h2 +0,00028 — xác nhận độc lập vì sao B9 thua trên LB.

## Rà bất thường kỳ Kaggle (2026-12-06, sau H_hol)
- Lễ địa phương trong kag: chỉ Fundacion de Ambato 24/8 (66 dòng). Phần dư lễ địa phương trên 7 kỳ đổi dấu (−0,17 … +0,095) → bỏ.
- Ngày lương (1, 15, cuối tháng): đổi dấu giữa các kỳ → bỏ.
- Nền kag: không CH đóng cửa; chỉ 1 chuỗi hết hàng cuối nền (CH54 BEAUTY) → không đáng chỉnh.
- Dịch H_hol theo CH (β·độ hụt lễ của CH): corr âm 3/3 kỳ (−0,05; −0,51; −0,12) nhưng LOWO thêm so với dịch đều chỉ −0,00003 (0,5β) → không đạt ngưỡng, không áp.
- Dịch theo họ hàng: corr đổi dấu, LOWO không thêm → bỏ.

## Kết quả LB của dịch H_hol (2026-12-06)
- N1 (+0,0051 ngoài SCHOOL): 0,36636 (+0,00002 so với mốc). A1 (+0,0102): 0,36645 (+0,00011).
- Dịch lên làm xấu, càng dịch càng xấu → H_hol (3/3 kỳ lễ có nhãn, LOWO 3/3) KHÔNG chuyển sang kag. Dừng hướng dịch mức; không thử dịch xuống (sẽ là chọn theo LB).
- Mốc giữ nguyên 0,36634.

## Học máy tầng 2 (2026-12-07)
- R1 (LightGBM, căn giữa theo chuỗi, α 0,4): Public 0,36608 (−0,00026; CV dự đoán −0,00025). R6 (top5, α 0,3): 0,36614.
- Mốc mới: submission_v18d_ml_R1_winser_a040.csv = 0,36608.
- Vòng 2: V2a (top5 v2, α 0,4) Public 0,36598 (mốc mới); V2d 0,36601. Thứ tự LB khớp thứ tự CV 7 kỳ → chọn theo CV.

## 7/12/2026 16:20 — đánh giá lại kế hoạch (V3c = 0,36585, mốc mới)
- Dừng dựng p17j (cache từng stage giữ lại, có thể tiếp tục), bỏ p15c: thêm p15b chỉ −0,000013 TB, làm kém p17h1 và val1 (kỳ gần Kaggle).
- Thay bằng thí nghiệm rẻ trên điều chỉnh OOF đã có: (1) Adaptive Alpha theo nhóm (exp_alpha.py), (2) trọng số theo độ gần thời gian (exp_recency.py).
- Quy tắc chọn: CV 7 kỳ + nhóm kỳ gần (p17h1, val1, val2) + holdout test; LB chỉ dùng chọn hướng/mức α, không suy nhãn.
- KQ exp_alpha: α theo nhóm (9 tiêu chí) không thắng α chung → loại. α chung: CV tốt nhất 0,5; kỳ gần 0,5; test 0,7–0,8; giữ 0,6.
- KQ exp_recency (1 cấu hình, 1 seed): trọng số gần trên 7 kỳ cũ làm KÉM (kỳ gần −0,000346 → −0,000301 ở α 0,6).
  Thêm p15b + half-life 365: kỳ gần −0,000374 (tốt hơn 0,000028), test −0,001195 (kém 0,000026) → tín hiệu yếu, xuất V4a/V4b làm dự phòng.

## 7/12/2026 ~17:00 — nghiên cứu tín hiệu phân cấp (pp/hier/)
- Phân rã MSE của pb (9 kỳ): sai số riêng chuỗi×ngày 69–80%, mức chuỗi 12–17%, cửa hàng×ngày 4–6%, họ×ngày 2–3%, mức cửa hàng ~1%, mức họ 1–11%.
- Mô hình trực tiếp cấp cửa hàng/họ (LightGBM theo h, cutoff lịch sử mỗi 3–4 ngày, hier1.py) KÉM hơn tổng hợp bottom-up của pb ở MỌI kỳ
  (cửa hàng×ngày: test 0,113 vs 0,094; họ×ngày: 0,117 vs 0,088) → 22 nhánh (StoreDecomp/Factor/Graph/CrossFamily) đã khai thác cấu trúc phân cấp tốt hơn.
- Hoà giải top-down (λ học LOWO): cửa hàng ±0; họ CV −0,00013 nhưng test +0,00015..+0,00024, p15b +0,0012 → loại. Bản chỉ hình dạng: ~0.
- Nhánh thống kê (m7/m28/cùng thứ/năm trước) trộn với pb: làm kém CV (+0,0003..+0,0007) → loại.
- Sai số phân bố đều theo mức gián đoạn (liên tục 44%, 0–10% số 0: 24%, 10–50%: 24%) → không có vùng tập trung để khai thác rẻ.

## 7/12/2026 ~18:30 — chẩn đoán Oracle và khả năng học (pp/hier/diag_oracle.py, noise_floor.py, pp/ml/exp_center.py)
- Oracle trong mẫu so với pb: LS chung −0,0013..−0,0065; LS theo họ −0,014..−0,031; chọn nhánh/chuỗi −0,026..−0,043; theo dòng −0,08..−0,13.
- Chọn nhánh/chuỗi NGOÀI mẫu (từ các kỳ khác): kém ở 6/6 kỳ (+0,001..+0,026, kể cả bản co 50/50 và ngưỡng) → khoảng cách oracle là nhiễu.
- pb + mức chuỗi thật (oracle mức 16 ngày): −0,015..−0,025 ⇒ cơ hội nằm ở MỨC chuỗi. Oracle mức+nhịp thứ/chuỗi (không dùng nhánh) ≈ pb ⇒ phần theo ngày còn lại chủ yếu là nhiễu.
- Mức chuỗi (phần dư) giữa các kỳ: tương quan −0,21..+0,15, dấu lẫn lộn; TB 7 kỳ dự báo test: −0,07. Mang sang kỳ sau: 3/4 cặp −0,00034, val1→val2 +0,00106.
- Học mức chuỗi bằng GBDT (căn giữa win / win×cửa hàng / win×họ), phần mức riêng: xấu đi ở CV 7 kỳ, p15b và test ở mọi α (trừ winfam α0,2 ≈ 0).
  ⇒ Mức chuỗi KHÔNG dự báo được từ đặc trưng hiện có; chỉ hình dạng trong chuỗi học được (= V3c).

## 7/12/2026 ~19:30 — MÔ HÌNH MỨC 16 NGÀY (đề xuất của người dùng) — tín hiệu dương đầu tiên ở tầng nền
- 22 nhánh đều dự báo theo NGÀY; chưa nhánh nào học mục tiêu TB log1p 16 ngày → cách đặt bài toán mới.
- lvl1 (v1): LightGBM, ~420–600 nghìn mẫu (mốc cắt mỗi 7 ngày + lệch 3 ngày từ 2014-01, mục tiêu kết thúc <= mốc cắt kỳ đánh giá).
  RMSE mức kém pb mọi kỳ; tương quan (mới − pb) với sai số pb ≈ 0 → λ LOWO 0,01.
- lvl2 (v2): thêm EWMA 3/7/14, mức cùng thứ khớp 16 ngày tới; bỏ ngày/tháng lịch. Toàn bộ: CV +0,00018, test +0,00057 — phần hại ở test 100% do SCHOOL (18,0 SSE).
- Không áp SCHOOL (quy ước có sẵn của dự án: d28 và nhiều luật đều bỏ SCHOOL): λ LOWO 0,22; CV 7 kỳ −0,00027.
  Lưới (chồng lên V3 OOF α0,6, cắt ±0,3): λ0,2 CV −0,00029 (6/7), kỳ gần −0,00011, test −0,00056, p15b −0,00011.
  Căn giữa theo kỳ (chỉ mức tương đối): λ0,2 CV −0,00017 (6/7), test −0,00033, p15b −0,00026.
  Cộng dồn với V3 (Δ test trên pb ≈ trên pb+adj).
- Kag: TB x = +0,040 (lớn hơn mọi kỳ có nhãn; dấu TB x khớp dấu sai lệch thật 6/8 kỳ) → V5a mang dịch mức +0,8% tổng; V5b căn giữa (+0,01%).
- Lưu ý: quyết định bỏ SCHOOL được đưa ra sau khi thấy kết quả test (có thiên lệch chọn), nhưng CV 7 kỳ trong (không gồm test) cũng ủng hộ.
- lvl3 (v3: gấp đôi mốc cắt + mùa vụ cấp cửa hàng/họ): λ0,2 CV −0,00029, kỳ gần +0,00002, test −0,00030 → không hơn v2. TB v2+v3: test −0,00045, kỳ gần −0,00004.
  ⇒ Giữ V5 (v2, 3 seed). Biến thiên giữa các phiên bản mô hình mức (test −0,0003..−0,00056) cho thấy mức lợi thật nhiều khả năng ở cận dưới.
- LB: V5b (V3c + mức tương đối λ0,2) = 0,36606, KÉM V3c (0,36585) +0,00021, dù CV −0,00017 / test −0,00033 / p15b −0,00026.
  Kag: độ lệch x có sd 0,065 (các kỳ có nhãn ~0,05) → nằm ngoài phân phối. Bài học nhất quán: chỉnh MỨC (dịch chung N1/A1, mức tương đối V5b) không chuyển sang Kaggle; chỉ HÌNH DẠNG trong chuỗi (V3) chuyển được.
  Quyết định: không nộp V5a/V5c (chứa cùng thành phần + dịch mức), dừng hướng mô hình mức.

## 7/12/2026 ~19:00 — quy trình đánh giá kiểu Kaggle + phân rã hình dạng
- Nền kag: trọng số blend fit trên {p16a,val1,val2,test} (SCHOOL {val1,val2,test}). Nền "sạch" pb của kỳ w: {p16a,val1,val2}\{w}.
  Nền kiểu Kaggle p (= cột p trong frames, build_alt.py xác nhận): với p16b, p16c, p17h1, p17h2, p15b GIỐNG HỆT quy trình kag. Khác pb: RMS 0,01–0,05 log.
- Đánh giá lại trên p: V3 (α0,6) nhóm kiểu Kaggle −0,00027 (trên pb −0,00037: nền sạch phóng đại ~30%); V5b −0,00023 (không co) ⇒ khác biệt nền KHÔNG giải thích V5b thua.
  sd x của kag (0,065) nằm trong khoảng các kỳ kiểu Kaggle (0,050–0,078) ⇒ giải thích "ngoài phân phối" trước đó không đúng.
- Phân rã hình dạng thật (trong chuỗi, nền p): nhịp thứ ~40%, xu hướng trong kỳ ~8,5%, khuyến mãi ~1%, phần còn lại ~50%.
  V3 giảm được chỉ ~0,3–1% sai số nhịp thứ, ~0 các phần khác. α riêng theo thành phần (thứ 0,69, xu hướng 0,17, KM 0,5, còn lại 0,4): không lợi (−0,000392 vs −0,000399).
- Bước tiếp: mô hình HÌNH DẠNG độc lập học trên ~170 mốc cắt lịch sử (shape1.py), mục tiêu ly − TB16 (không phải phần dư), trộn với hình dạng của nền.
- shape1/shape2 (mô hình hình dạng độc lập, ~3–4,6 triệu mẫu, mốc cắt đúng từng kỳ): sai số hình dạng riêng kém nền (test 0,349 vs 0,341);
  trộn λ≈0,16 trên nền p + V3: TB 9 kỳ −0,00018 (7/9), kiểu Kaggle −0,00031, NHƯNG val2 +0,00026, test +0,00021 (2 kỳ gần Kaggle nhất).
  Tiêu chí đặt trước (val2 và test phải tốt hơn) KHÔNG đạt → không xuất. Đang thử dùng nó làm đặc trưng trong V3 (exp_shapex.py).
- exp_shapex (shn, shx làm ĐẶC TRƯNG trong V3, 1 cấu hình, 1 seed, nền pb): CV 7 kỳ α0,6 −0,00038 → −0,00050 (6/7 tốt hơn; val2 kém: −0,00036 → −0,00021);
  test −0,00122 → −0,00124. Các kỳ kiểu Kaggle đều tốt hơn (p16b +0,00024→+0,00008, p16c −0,00064→−0,00076, p17h1 −0,00020→−0,00041, p17h2 −0,00067→−0,00089).
  Đạt tiêu chí (CV + test tốt hơn) → xuất V6a (top5×2 seed, α0,6), V6b (TB V6 + V3c).

## 7/12/2026 ~20:00 — LB V6a 0,36586, V6b 0,36584 (mốc mới). Rà soát hướng mới: SCHOOL tựu trường (vùng sai số lớn nhất)
- SCHOOL chiếm 3% số dòng nhưng 6–10% SSE (p15b 8,5%, p16a 10,0%, test 7,6%); SCHOOL hoàn hảo = −0,012..−0,021 RMSLE ⇒ túi sai số lớn nhất còn lại.
- Bước nhảy 2–15/8 → 16–31/8 của SCHOOL vùng Sierra: thật +0,90 (2015), +0,93 (2016); nền dự báo +0,43, +0,73 (thiếu). Kag 2017 nền chỉ +0,345.
- NHƯNG đà tăng tới 15/8 năm 2017 ở Sierra = +2,35 (2015: +1,20; 2016: +1,17) ⇒ 2017 đã vào mùa sớm/mạnh hơn hẳn; năm 2013–2014 hầu như không có doanh số SCHOOL ⇒ chỉ 2 năm đối chiếu.
- Backtest đúng thời gian (p16b, bước nhảy 2015): λ0,25 −0,00011, λ≥0,5 xấu đi. Mức tương tự năm trước thuần (school_analog.py): test 2017 xấu +0,005..+0,044.
  ⇒ Không có cơ sở đủ vững để chỉnh SCHOOL cho kag; không xuất.
