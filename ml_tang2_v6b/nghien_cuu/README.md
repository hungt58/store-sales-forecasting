# Code nghiên cứu (tham khảo)
Toàn bộ script thí nghiệm của tầng học máy 2 (R1 → V2 → V3 → V4 → V5 → V6 → V7), kể cả các hướng đã loại.
Các script này chạy trong môi trường gốc (thư mục dự án có `pp/frames.pkl`, cache các kỳ…), không chạy độc lập.
Muốn tạo lại bản tốt nhất (V6b, 0,36584) thì dùng `run_v6b.sh` ở thư mục cha.
- `ml/`: học sai số hình dạng (core.py, search.py = Optuna, finalize*.py = xuất bản nộp, exp_*.py = thí nghiệm).
- `hier/`: mô hình phân cấp, mô hình mức 16 ngày (lvl*.py), mô hình hình dạng độc lập (shape*.py), chẩn đoán oracle, SCHOOL.
- `NHAT_KY_THI_NGHIEM.md`: nhật ký quyết định và số liệu từng thí nghiệm.
- `BAO_CAO_ML_tang2.md`: báo cáo tổng hợp.
