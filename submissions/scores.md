| Ngày | Người nộp | Mô hình | Validation RMSLE | Điểm Kaggle | Ghi chú |
|---|---|---|---|---|---|
| 2026-11-29 | Thịnh | sktime EnsembleForecaster v1 (08/2016–08/2017) | 0.39267 | 0.39727 | Local Test RMSLE = 0.39994; 1.782 chuỗi (`pd_multiindex_hier`) |
| 2026-11-29 | Thịnh | sktime EnsembleForecaster v2 (06/2015–08/2017, lọc ngày đóng cửa/chưa mở bán & động đất + lag_364) | 0.39050 | 0.39202 | Local Test RMSLE = 0.39110; giảm 0.00525 trên Kaggle LB |
| 2026-11-30 | Thịnh | sktime EnsembleForecaster v3 (+ stores, holidays, oil, tx + Multi-Horizon Direct + Recency Weights) | 0.38985 | **0.38635** | Local Test RMSLE = 0.39229; 4 nhánh (`RecLGBM + RecXGB + MultiDirect`), Ref `#59167160` |
| 2026-12-01 | Thịnh | sktime HorizonEnsemble v4 (5 nhánh `LGBM + XGB + CatBoost` + 2014 YoY Back-to-School + PromoLift) | **0.38932** | 0.38788 | Local Test RMSLE = 0.39227; kỷ lục mới trên Validation, Ref `#59171094` |
| 2026-12-01 | Thịnh | sktime Super-Ensemble v5 (+ 35d DOW Profile + Multi-Seed XGB depth 8/9 + CatBoost + LGBM + Direct Blend) | 0.38990 | **0.38659** | **Local Test RMSLE = 0.39063** (nhánh đơn `RecXGB d9` đạt `0.38994`), Ref `#59171939` |
