"""Ước lượng SÀN NHIỄU: trong từng kỳ, khớp mỗi chuỗi bằng mức + hiệu ứng thứ (7 tham số / 16 ngày), hiệu chỉnh bậc tự do.
Phần còn lại = biến động không giải thích được bởi mức và nhịp tuần thật của chính kỳ đó (cận dưới cho mọi mô hình chỉ dựa mức+nhịp)."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
for w in ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]:
    f = fr[w][0]; f = f[f.clean].copy(); y = f.ly.values; key = [f.store_nbr, f.family]
    r_lvl = y - pd.Series(y).groupby(key).transform("mean").values                       # chỉ mức (1 tham số)
    e1 = (r_lvl ** 2).mean() * 16 / 15
    # mức + thứ: thứ ước lượng theo họ×cửa hàng (7 tham số) — mỗi thứ xuất hiện 2–3 lần trong 16 ngày
    g = pd.Series(y).groupby([f.store_nbr.values, f.family.values, f.dow.values]).transform("mean").values
    e7 = ((y - g) ** 2).mean() * 16 / (16 - 7)
    # mức chuỗi + nhịp thứ theo HỌ toàn hệ thống (ít tham số hơn)
    rd = pd.Series(r_lvl).groupby([f.family.values, f.dow.values]).transform("mean").values
    e_f = ((r_lvl - rd) ** 2).mean() * 16 / 15
    pb = np.maximum(f.pb.values, 0)
    print(f"{w:6s} pb {np.sqrt(((y-pb)**2).mean()):.4f} | sàn(mức) {np.sqrt(e1):.4f} | sàn(mức+thứ theo họ) {np.sqrt(e_f):.4f} | sàn(mức+thứ theo chuỗi) {np.sqrt(e7):.4f}")
