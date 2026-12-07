# Kết hợp V23 (Thịnh) và V6b (tầng học sai số): báo cáo

Ngày 7/12/2026. Thư mục này không sửa source gốc hay submission gốc nào trong repo.

## 1. Hai hệ thống đầu vào

| | V23b (`submission_v23b_routed_nohub.csv`) | V6b (`ml_tang2_v6b/`) |
|---|---|---|
| Public LB | 0,36615 | 0,36584 |
| Nền | 72% v18 H2 + 6% V19.3 Top7 + 22% V21 Core5, rồi thêm BayesDiscreteCount (12%×tỷ lệ bán thấp), WaveNet91 (3%×…), V22 ByFam (6%) | v18 H2 (22 nhánh), trọng số ngoài SCHOOL học thêm từ p16a, cộng d28 (= bản 0,36634) |
| SCHOOL | Bể riêng: LinearTree V19, NeuralExtrap V20, DualAnchorNet V23, cộng 7 nhánh nền | H2 gốc |
| Hậu xử lý | amp28dow (a = 0,08, mũ 1,6, chặn 0,28) | Học sai số **hình dạng** trong chuỗi (LightGBM, top-5 cấu hình × 2 seed, căn giữa theo chuỗi), α = 0,6 |
| Kỳ có nhãn | val1, val2, test (cache v19–v23) | 8 kỳ: p16a, p16b, p16c, p17h1, p17h2, val1, val2, test |

Mình đã dựng lại V23b trên máy chủ và khớp đúng số của Thịnh: val2 0,37889, test 0,37465, file kag chênh tối đa 1e‑7. Để khớp, cần tạo `validate_split.csv` và `test_split.csv` theo thứ tự dòng gốc của `train.csv`; script `code/make_splits.py` làm việc này.

## 2. Hai phép điều chỉnh có trùng nhau không?
- **amp28dow (V23) và d28 (nền V6b)** cùng loại, đều kéo mức chuỗi về nền 28 ngày. Vì vậy mình **không** cộng thêm d28 lên V23.
- **Điều chỉnh hình dạng của V6b** thì có trùng một phần với những gì V23 đã sửa. Phần V23b khác nền cũ có tương quan +0,24 với điều chỉnh của V6b trên kỳ test. Kết quả là điều chỉnh chỉ còn giữ được khoảng 2/3 mức lợi trên nền V23b.
- **SCHOOL:** V23b có bể mô hình SCHOOL riêng. Áp điều chỉnh của V6b lên SCHOOL sẽ làm kém đi so với không áp, nên mình bỏ SCHOOL.

## 3. Thực nghiệm (val2, test; chênh RMSLE so với V23b)

Lưu ý: tỷ lệ trộn của V23b được chọn khi nhìn val2/test và LB, nên hai kỳ này đánh giá V23b hơi lạc quan. Điều chỉnh hình dạng là dự đoán ngoài mẫu thật, vì được học trên các kỳ khác.

| Phương án | val2 | test |
|---|---|---|
| V23b + điều chỉnh V3 (gồm SCHOOL), α 0,6 | −0,00022 | −0,00080 |
| Như trên, bỏ SCHOOL | −0,00035 | −0,00095 |
| Điều chỉnh V6, đặc trưng tính theo nền cũ, bỏ SCHOOL | −0,00023 | −0,00094 |
| Điều chỉnh V6, **đặc trưng tính theo nền V23b**, bỏ SCHOOL | **−0,00026** | **−0,00099** |
| Trộn 10/20/30% nền cũ vào V23b (chưa điều chỉnh) | +0,00003…+0,00014 | +0,00010…+0,00041 |
| Như trên, có điều chỉnh, bỏ SCHOOL | kém hơn không trộn | kém hơn không trộn |

## 4. Kết quả LB và ghép hai hệ thống
- **W1** = V23b + điều chỉnh V6b (đặc trưng nền cũ), bỏ SCHOOL: **0,36586**. So với V23b là −0,00029, khớp dự báo "khoảng 2/3".
- V6b (0,36584) và W1 (0,36586) gần như bằng điểm, nhưng khác nhau RMS 0,024 trên thang log. Với hai bản như vậy, MSE của bản trung bình tính chính xác được bằng đẳng thức: MSE(TB) = (MSE₁ + MSE₂)/2 − (chênh lệch)²/4. Đẳng thức chỉ dùng điểm đã nộp và độ chênh giữa chính hai file của mình, không suy ngược nhãn.
  - Kỳ vọng cho bản trung bình 50/50 là **khoảng 0,36565**. Sai số khoảng ±0,00005, vì Public LB chỉ chấm một phần số dòng.
- Thêm bản thứ ba của Thịnh (v20d, v21h, v22g) vào trung bình không cải thiện thêm (0,36569–0,36573). Các bản này quá giống V23b, RMS chênh chỉ 0,008–0,012.

## 5. Bản nộp (thư mục `submissions/`) và thứ tự ưu tiên

| # | File | Cách làm | Kỳ vọng LB |
|---|---|---|---|
| **1** | `submission_combo_E1_avg_V6b_W1.csv` | TB log 50/50 của V6b và W1. Cả hai thành phần đều đã có điểm LB | ~0,36565 |
| 2 | `submission_combo_E2_avg_V6b_W2.csv` | TB log 50/50 của V6b và W2 | ~0,36563–0,36568 |
| 3 | `submission_combo_W2_v23b_V6badj_v23feat_a060_noSCH.csv` | V23b + điều chỉnh V6b học lại với đặc trưng nền V23b, bỏ SCHOOL | ~0,36580–0,36586 |
| 4 | `submission_combo_E3_avg_V6b_W1_W2.csv` | TB: V6b 50%, W1 25%, W2 25% | ~0,36565 |
| 5 | `submission_combo_W3_v23b_V6badj_v23feat_a060_withSCH.csv` | Như W2 nhưng áp cả SCHOOL (đối chứng) | kém W2 |
| — | `submission_combo_W1_v23b_V6badj_oldfeat_a060_noSCH.csv` | Đã nộp: 0,36586 | — |

**Phần kế thừa từ V23:** toàn bộ nền dự báo (nhánh V19–V23, bể SCHOOL, amp28dow) và vai trò "hệ thống thứ hai" trong trung bình.
**Phần kế thừa từ V6b:** tầng học sai số hình dạng (đặc trưng hình dạng lịch sử dài, nhịp thứ cấp chuỗi/cửa hàng/nhóm hàng, mô hình hình dạng độc lập làm đặc trưng, top-5 × 2 seed, α 0,6), cùng toàn bộ hệ thống V6b làm thành phần thứ nhất của trung bình.

## 6. Tái lập
1. Trong repo, tạo split đúng thứ tự: `python ket_hop_v23_v6b/code/make_splits.py` (chạy từ thư mục repo).
2. Dựng lại V23b và lưu dự báo theo kỳ: `python ket_hop_v23_v6b/code/dump_v23.py --variant v23b_routed_nohub --bdc 0.12 --wn 0.03 --v22bf 0.06 --v22nn 0 --rcb 0 --sch nohub --amp 0.08` → thư mục `dump/`.
   Kết quả có sẵn trong `ket_qua/`.
3. Điều chỉnh hình dạng cho kag:
   - Bản dùng đặc trưng nền cũ: lấy trung bình `adjk_V6top5.npy` và `adjk_V3top5.npy` từ quy trình `ml_tang2_v6b`.
   - Bản dùng đặc trưng nền V23b: chạy `finalize_combo.py` trong môi trường `ml_tang2_v6b`, gồm `ML_V3=1 ML_SHAPEX=1 … V6` rồi `ML_V3=1 … V3`, mất khoảng 80 phút.
   - Cả hai đã lưu sẵn trong `ket_qua/adj_V6b_*.npy`.
4. Xuất bản nộp:
   - `python export_combo.py <tên> <adj.npy> 0.6 1` tạo W1, W2.
   - `python avg_subs.py <tên> <file1>:0.5 <file2>:0.5` tạo E1, E2, E3.
   - Đường dẫn tuyệt đối nằm ở đầu mỗi script, cần sửa theo máy chạy.
5. Sàng lọc: `screen1.py`, `screen2.py`, `exp_v23feat.py`.
