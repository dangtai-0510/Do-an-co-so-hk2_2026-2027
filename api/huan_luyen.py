"""Huấn luyện và lưu mô hình. Chạy một lần trước khi mở API:  python huan_luyen.py"""
from pathlib import Path

import pandas as pd

from mo_hinh import BoPhanTich, bien_doi, lam_sach, tfidf

THU_MUC = Path(__file__).parent
SO_CAU = {11426: "train", 1583: "validation"}  # không dùng tập test

if __name__ == "__main__":
    phan = [d for d in map(pd.read_parquet, THU_MUC.parent.glob("*.parquet")) if len(d) in SO_CAU]
    if len(phan) != 2:
        raise SystemExit("Cần file train và validation (.parquet) trong thư mục do_an_co_so")
    hoc = pd.concat(phan, ignore_index=True)
    print(f"Đang huấn luyện trên {len(hoc)} câu...")
    bo = BoPhanTich(hoc)

    # Kho ví dụ: LLM được xem vài câu tương tự đã có nhãn
    vec = tfidf()
    bo.kho = {"vec": vec, "ma_tran": vec.fit_transform([bien_doi(lam_sach(c)) for c in hoc.sentence]),
              "cau": hoc.sentence.tolist(), "s": hoc.sentiment.tolist(), "t": hoc.topic.tolist()}
    bo.luu(THU_MUC / "bo_phan_tich.joblib")
    print("Đã lưu api/bo_phan_tich.joblib")
