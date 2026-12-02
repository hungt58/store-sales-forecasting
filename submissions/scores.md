| Ngày | Người nộp | Mô hình | Validation RMSLE | Điểm Kaggle | Ghi chú |
|---|---|---|---|---|---|
| 2026-11-29 | Thịnh | sktime EnsembleForecaster v1 (08/2016–08/2017) | 0.39267 | 0.39727 | Local Test RMSLE = 0.39994; 1.782 chuỗi (`pd_multiindex_hier`) |
| 2026-11-29 | Thịnh | sktime EnsembleForecaster v2 (06/2015–08/2017, lọc ngày đóng cửa/chưa mở bán & động đất + lag_364) | 0.39050 | 0.39202 | Local Test RMSLE = 0.39110; giảm 0.00525 trên Kaggle LB |
| 2026-11-30 | Thịnh | sktime EnsembleForecaster v3 (+ stores, holidays, oil, tx + Multi-Horizon Direct + Recency Weights) | 0.38985 | 0.38635 | Local Test RMSLE = 0.39229; 4 nhánh Global, Ref `#59167160` |
| 2026-12-01 | Thịnh | sktime HorizonEnsemble v4 (5 nhánh Global `LGBM + XGB + CatBoost` + 2014 YoY + PromoLift) | 0.38932 | 0.38788 | Local Test RMSLE = 0.39227; Ref `#59171094` |
| 2026-12-01 | Thịnh | sktime Super-Ensemble v5 (+ 35d DOW Profile + Multi-Seed XGB + CatBoost + LGBM) | 0.38990 | 0.38659 | Local Test RMSLE = 0.39063; Ref `#59171939` |
| 2026-12-01 | Thịnh | **sktime PanelByFamily Hybrid v6 (99 mô hình chuyên biệt 33 ngành hàng `LGBM + XGB + CatBoost` + Global)** | **0.38869** | **`0.38256`** | **Local Test RMSLE = 0.38369**; đột phá kiến trúc Per-Family, Ref `#59172998` |
| 2026-12-01 | Thịnh | sktime 462-Model ByFamily Super-Ensemble v7 (8 trụ cột `2Y + 4Y (2013–2017) + MultiDirect` cho 33 ngành hàng) | **0.38638** | 0.38407 | **Local Test RMSLE = 0.38306** (kỷ lục đôi nội bộ; giảm trọng số Global từ 25% xuống 3.75% làm hụt đa dạng liên hệ trên LB), Ref `#59212828` |
| 2026-12-02 | Thịnh | **v9 Local Hybrid Neural + GBDT (`Hurdle + HurdleMatched + Factor + Graph` + `Scaled/Unscaled ByFam LGBM` + Promo Repair + Per-Family Multi-Cutoff OOF Blend)** | **0.37936** | **`0.36743`** | **OOS Local Test RMSLE = 0.38155**; giảm **0.01513 RMSLE** so với kỷ lục `v6` (`0.38256`) và vượt notebook #1 công khai (`0.36999`) `0.00256`; chạy 100% CPU local (`35.2` phút), Ref `#59242054` |
