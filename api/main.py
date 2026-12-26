"""API phân tích góp ý. Chạy:  uvicorn main:app --reload   rồi mở http://127.0.0.1:8000"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import llm
from mo_hinh import NHAN, BoPhanTich

THU_MUC = Path(__file__).parent
bo = None


@asynccontextmanager
async def khoi_dong(app):
    global bo
    file = THU_MUC / "bo_phan_tich.joblib"
    if not file.exists():
        raise RuntimeError("Chưa có mô hình. Chạy trước:  python huan_luyen.py")
    bo = BoPhanTich.mo(file)
    yield


KHAC = NHAN["topic"].index("Khác")

app = FastAPI(title="API phân tích góp ý sinh viên", lifespan=khoi_dong)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class GopY(BaseModel):
    noi_dung: str = Field(min_length=1, max_length=2000, examples=["Thầy dạy dễ hiểu nhưng phòng máy hay hỏng"])


class Nhan(BaseModel):
    nhan: str
    do_chac: float = Field(description="Độ chắc chắn của học máy, từ 0 đến 1")
    nguon: str = Field(description="hoc_may hoặc llm")


class Y(BaseModel):
    noi_dung: str
    cam_xuc: Nhan
    chu_de: Nhan
    can_xem_lai: bool
    lien_quan: bool = Field(description="false: chuyện ngoài lề, không tính vào thống kê")


class KetQua(BaseModel):
    trang_thai: str = Field(description="da_phan_loai, can_xem_lai, khong_lien_quan hoặc nhac_viet_lai")
    y: list[Y]


@app.post("/phan-tich", response_model=KetQua)
def phan_tich(gop_y: GopY):
    if bo.la_rac(gop_y.noi_dung):
        return {"trang_thai": "nhac_viet_lai", "y": []}
    ds = bo.tach_y(gop_y.noi_dung)
    # Hỏi LLM khi học máy không chắc, hoặc khi xếp vào "Khác" vì câu lạc đề hay rơi vào đây
    kho = [i for i, k in enumerate(ds) if min(k["ps"], k["pt"]) < bo.nguong or k["t"] == KHAC]
    tra_loi = dict(zip(kho, llm.hoi([ds[i]["text"] for i in kho], bo.kho)))

    ket_qua = []
    for i, k in enumerate(ds):
        y = {"noi_dung": k["text"], "can_xem_lai": False, "lien_quan": True}
        for ten, bai, n, p, vt in (("cam_xuc", "sentiment", "s", "ps", 0), ("chu_de", "topic", "t", "pt", 1)):
            nhan, nguon = k[n], "hoc_may"
            if k[p] < bo.nguong:  # chỉ nhãn nào học máy không chắc mới lấy của LLM
                l = tra_loi[i]
                if l is None or l[vt] != nhan:  # không hỏi được, hoặc hai bên khác nhau
                    y["can_xem_lai"] = True
                if l is not None:
                    nhan, nguon = l[vt], "llm"
            y[ten] = {"nhan": NHAN[bai][nhan], "do_chac": round(k[p], 2), "nguon": nguon}
        l = tra_loi.get(i)
        if l is not None and not l[2] and l[1] == KHAC:  # LLM vừa nói không liên quan, vừa xếp vào "Khác"
            y["lien_quan"], y["can_xem_lai"] = False, False
        ket_qua.append(y)
    if not any(y["lien_quan"] for y in ket_qua):
        return {"trang_thai": "khong_lien_quan", "y": ket_qua}
    xem = any(y["can_xem_lai"] for y in ket_qua)
    return {"trang_thai": "can_xem_lai" if xem else "da_phan_loai", "y": ket_qua}


@app.get("/suc-khoe")
def suc_khoe():
    return {"mo_hinh": bo is not None, "co_key_llm": bool(llm.os.environ.get("GROQ_API_KEY")), "llm": llm.MO_HINH}


@app.get("/", include_in_schema=False)
def trang_thu():
    return FileResponse(THU_MUC / "thu.html")
