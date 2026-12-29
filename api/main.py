"""Backend kiểm tra giá phòng trọ. Chạy: uvicorn main:app --reload"""
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import doc_tin
from dinh_gia import bo_gia, it_tin

THU_MUC = Path(__file__).parent
if not (THU_MUC / "mo_hinh.joblib").exists():
    raise SystemExit("Chưa có mo_hinh.joblib. Hãy chạy: python huan_luyen.py")
da_luu = joblib.load(THU_MUC / "mo_hinh.joblib")
if not isinstance(da_luu, dict):
    raise SystemExit("mo_hinh.joblib là bản cũ. Hãy chạy lại: python huan_luyen.py")
may, hoc_quan = da_luu["gia"], da_luu["quan"]

app = FastAPI(title="Kiểm tra giá phòng trọ")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


class TinDang(BaseModel):
    noi_dung: str = Field(min_length=10, max_length=4000)
    thanh_pho: Literal["Hà Nội", "TP.HCM", "Đà Nẵng"] | None = None  # bỏ trống thì tự nhận


class ThongTin(BaseModel):
    """Thông tin của một phòng. Trường nào chưa biết thì để null."""
    thanh_pho: Literal["Hà Nội", "TP.HCM", "Đà Nẵng"] | None = None
    quan: str | None = None
    dien_tich: float | None = Field(None, ge=4, le=200)
    gia: float | None = Field(None, ge=0.3, le=50)
    loai_phong: Literal["phòng", "căn hộ mini", "nguyên căn", "ở ghép"] = "phòng"
    noi_that: Literal["đầy đủ", "trống"] | None = None
    may_lanh: Literal[0, 1] = 0
    khep_kin: Literal[0, 1] = 0
    gac: Literal[0, 1] = 0
    ban_cong: Literal[0, 1] = 0
    cua_so: Literal[0, 1] = 0
    thang_may: Literal[0, 1] = 0
    bep: Literal[0, 1] = 0
    may_giat: Literal[0, 1] = 0
    moi_xay: Literal[0, 1] = 0
    bai: str = Field("", max_length=4000)  # bài đăng đã bỏ giá, lấy từ kết quả của /kiem-tra


def tinh(tin):
    """Khoảng giá, nhận xét và câu hỏi lại. Khoảng giá không phụ thuộc giá đăng."""
    khoang = None
    if may.du_du_lieu(tin):
        thap, giua, cao = may.khoang_gia(tin)
        khoang = {"thap": round(thap, 1), "giua": round(giua, 1), "cao": round(cao, 1)}
    nhan_xet = may.nhan_xet(tin) if tin["thanh_pho"] or tin["loai_phong"] == "nguyên căn" or tin.get("tim_phong") else None
    return {"tin": tin, "khoang_gia": khoang, "nhan_xet": nhan_xet, "it_chac_chan": tin["thanh_pho"] == "Đà Nẵng", "it_tin": it_tin(tin)[3] if khoang and it_tin(tin) else None,
            "cau_hoi": [{"hoi": h, "vi_sao": g} for h, g in may.cau_hoi(tin)]}


@app.post("/kiem-tra")
def kiem_tra(tin_dang: TinDang):
    """Dán tin đăng vào, đọc thông tin rồi tính. LLM không trả lời thì vẫn đọc được bằng luật và mô hình đoán quận."""
    tin, cach_doc = doc_tin.doc(tin_dang.noi_dung, may.quan, hoc_quan, tin_dang.thanh_pho)
    return {**tinh(tin), "cach_doc": cach_doc}


@app.post("/tinh-lai")
def tinh_lai(tin: ThongTin):
    """Tính lại sau khi người dùng trả lời câu hỏi hoặc sửa thông tin. Không gọi LLM."""
    if tin.quan and tin.quan not in may.quan.get(tin.thanh_pho, []):
        raise HTTPException(422, "Quận không thuộc thành phố đã chọn")
    return tinh({**tin.model_dump(), "bai": bo_gia(tin.bai)})


@app.get("/quan")
def danh_sach_quan():
    return may.quan


@app.get("/suc-khoe")
def suc_khoe():
    return {"trang_thai": "ok", "so_tin_da_hoc": sum(may.so_tin.values())}


@app.get("/", include_in_schema=False)
def trang_thu():
    return FileResponse(THU_MUC / "thu.html")
