"""Học mô hình từ data/tin_2025_2026.csv và lưu lại. Chỉ cần chạy một lần, hoặc khi đổi dữ liệu: python huan_luyen.py"""
from pathlib import Path

import joblib

from dinh_gia import DinhGia, doc_du_lieu
from doc_quan import HocQuan, loc_va_dien_quan

if __name__ == "__main__":
    print("Đang đọc dữ liệu và học, mất khoảng 2–4 phút...")
    d, bo, dien = loc_va_dien_quan(doc_du_lieu())
    print(f"Bỏ {bo} tin TP.HCM ghi nhầm Hà Nội, điền quận cho {dien} tin. Đang học tiếp...")
    joblib.dump({"gia": DinhGia(d), "quan": HocQuan(d)}, Path(__file__).with_name("mo_hinh.joblib"))
    print(f"Xong. Đã học từ {len(d)} tin, lưu vào mo_hinh.joblib")
