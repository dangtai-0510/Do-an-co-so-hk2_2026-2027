"""Đọc nhiều tin một lần từ data/tin_facebook.txt và lưu kết quả vào data/ket_qua_facebook.csv.

Mỗi tin cách nhau bằng một dòng ---. Dòng "=== Đà Nẵng ===" đặt thành phố cho các tin phía sau, giống ô "Phòng ở đâu?" trên web.
Chạy: python thu_nhieu_tin.py   hoặc: python thu_nhieu_tin.py ten_file.txt
Câu trả lời của LLM được lưu dần vào data/llm_da_doc.json, nên hết lượt Groq thì chạy lại sau là đọc tiếp.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

import doc_tin
from dinh_gia import THANH_PHO, TIEN_NGHI

API = Path(__file__).resolve().parent
DATA = API.parent / "data"
DA_DOC = DATA / "llm_da_doc.json"


def doc_file(duong_dan):
    """Trả về danh sách (thành phố hoặc None, bài đăng)."""
    ra, tp, bai = [], None, []
    for d in [*duong_dan.read_text(encoding="utf-8-sig").splitlines(), "---"]:
        dau = re.fullmatch(r"=+\s*(.+?)\s*=+", d.strip())
        if d.strip() == "---" or (dau and dau[1] in THANH_PHO):
            chu = doc_tin.che_thong_tin("\n".join(bai).strip())
            if len(chu) >= 10:
                ra.append((tp, chu))
            bai = []
            if dau:
                tp = dau[1]
        else:
            bai.append(d)
    return ra


def hoi_llm(tin, quan, nghi=20):
    """Hỏi 5 tin một lần, bỏ qua tin đã đọc lần trước, tin nào lỗi thì hỏi lại tối đa 2 vòng nữa."""
    bai = [t + ("\n" + tp if tp else "") for tp, t in tin]
    # Đổi mô hình hoặc câu hướng dẫn thì khóa đổi theo, nên tin được đọc lại từ đầu
    khoa = [hashlib.sha256("\n".join((doc_tin.MO_HINH, doc_tin.HUONG_DAN, b)).encode()).hexdigest()[:16] for b in bai]
    nho = json.loads(DA_DOC.read_text(encoding="utf-8")) if DA_DOC.exists() else {}
    da_hoi = False
    for _ in range(3):
        thieu = [i for i, k in enumerate(khoa) if k not in nho]
        for n in range(0, len(thieu), 5):
            if da_hoi:
                time.sleep(nghi)
            da_hoi = True
            nhom = thieu[n:n + 5]
            for i, x in zip(nhom, doc_tin.doc_bang_llm([bai[i] for i in nhom], quan, cho=True)):
                if x:
                    nho[khoa[i]] = x
            DA_DOC.write_text(json.dumps(nho, ensure_ascii=False), encoding="utf-8")
            xong = sum(k in nho for k in khoa)
            print(f"LLM đã đọc {xong}/{len(tin)} tin")
            if doc_tin.het_luot["ngay"]:
                sys.exit(f"Groq hết lượt trong ngày (Groq báo đợi thêm khoảng {doc_tin.het_luot['cho']}). "
                         f"Đã lưu {xong} tin, chạy lại đúng lệnh này sau là đọc tiếp.")
    return [nho.get(k) for k in khoa]


if __name__ == "__main__":
    da_luu = joblib.load(API / "mo_hinh.joblib")
    may, hoc_quan = da_luu["gia"], da_luu["quan"]
    ten = sys.argv[1] if len(sys.argv) > 1 else "tin_facebook.txt"
    tin = doc_file(DATA / ten)
    print(len(tin), "tin.")
    dong = []
    for i, ((tp, t), ai) in enumerate(zip(tin, hoi_llm(tin, may.quan)), 1):
        luat, p = doc_tin.doc_bang_luat(t, may.quan), hoc_quan.xac_suat([t]).iloc[0]
        x, khong = (doc_tin.ket_hop(t, luat, a, p, may.quan, tp) for a in (ai, None))
        k = may.khoang_gia(x) if x["thanh_pho"] and may.du_du_lieu(x) else None
        hoi = may.cau_hoi(x)
        dong.append({"stt": i, "bai": t[:80].replace("\n", " "), "co_llm": "có" if ai else "KHÔNG",
                     **{c: x[c] for c in ("thanh_pho", "quan", "dien_tich", "gia", "loai_phong", "noi_that")},
                     "tien_nghi": ", ".join(n for n in TIEN_NGHI if x[n]), "khoang_gia": f"{k[0]:.1f}-{k[2]:.1f}" if k else "",
                     "nhan_xet": may.nhan_xet(x) or "", "hoi_dau_tien": hoi[0][0] if hoi else "",
                     **{"khong_llm_" + c: khong[c] for c in ("quan", "dien_tich", "gia", "noi_that")},
                     **{"llm_" + c: ai and ai[c] for c in ("thanh_pho", "quan", "loai_phong")}})
        print(i, x["thanh_pho"], "|", x["quan"], "|", x["dien_tich"], "m² |", x["gia"], "triệu |", x["loai_phong"], "|", x["noi_that"], "|", dong[-1]["khoang_gia"], dong[-1]["nhan_xet"])
    ra = DATA / f"ket_qua_{Path(ten).stem.removeprefix('tin_')}.csv"
    pd.DataFrame(dong).to_csv(ra, index=False, encoding="utf-8-sig")
    print("Đã lưu", ra.name, "trong thư mục data")
