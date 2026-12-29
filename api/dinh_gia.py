"""Mô hình đoán giá phòng trọ: chuẩn bị đặc trưng, huấn luyện, khoảng giá và câu hỏi lại. Đánh giá ở notebook 2."""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DU_LIEU = Path(__file__).resolve().parent.parent / "data" / "tin_2025_2026.csv"
STUDIO_DN = DU_LIEU.with_name("studio_da_nang.csv")  # tin tự gom, có thể không có trên máy
DT_NHO, DT_LON = 8, 60  # ngoài khoảng này có quá ít tin, mô hình đoán không đáng tin
THANH_PHO = ["Hà Nội", "TP.HCM", "Đà Nẵng"]
TIEN_NGHI = {
    "may_lanh": r"máy lạnh|điều hòa|điều hoà",
    "khep_kin": r"khép kín|(?:wc|vệ sinh|toilet|nhà tắm) (?:riêng|trong)",
    "gac": r"\bgác\b|duplex",
    "ban_cong": r"ban ?công",
    "cua_so": r"cửa sổ",
    "thang_may": r"thang máy",
    "bep": r"\bbếp\b",
    "may_giat": r"máy giặt",
    "moi_xay": r"mới xây|xây mới|mới 100|mới tinh|khai trương|mới hoàn thiện",
}
KHONG_CO = re.compile(r"(?:không|chưa) (?:có )?(?:gác|bếp|thang máy|ban ?công|cửa sổ|máy giặt|máy lạnh|điều hòa)")
# Viết tắt hay gặp trong tin đăng
VIET_TAT = {"vskk": "vệ sinh khép kín", "wc": "vệ sinh", "ml": "máy lạnh", "tm": "thang máy", "nt": "nội thất", "bancol": "ban công", "bancon": "ban công", "ko": "không", "k": "không", "đc": "được"}
VIET_TAT_RE = re.compile(rf"(?<!\w)(?:{'|'.join(VIET_TAT)})(?!\w)")
DAU = dict(zip("àáảãạèéẻẽẹỳýỷỹỵ", ["òa", "óa", "ỏa", "õa", "ọa", "òe", "óe", "ỏe", "õe", "ọe", "ùy", "úy", "ủy", "ũy", "ụy"]))
DAU_RE = re.compile(r"(?:o([àáảãạèéẻẽẹ])|(?<!q)u([ỳýỷỹỵ]))(?!\w)")  # chỉ đổi ở cuối tiếng: hoà → hòa, nhưng giữ hoàng, quý
CON_TRONG = r"(?:còn|đang|đã|sẵn|có) (?:\w+ ){0,2}?(?:\d+ ?)?(?:p|phòng|căn|phg)? ?(?:đang |còn |đã )?trống|trống (?:sẵn|ngày|từ|tháng|vào|\d)"  # phòng còn cho thuê, không phải phòng không có đồ
TRONG = r"phòng trống|nhà trống|không (?:có )?(?:nội thất|đồ)|chưa có (?:nội thất|đồ)|no furniture"
DAY_DU = r"(?:full|đầy đủ|đủ|có) (?:đồ|nội thất|tiện nghi)|nội thất (?:đầy đủ|cao cấp|mới)|xách (?:vali|va li|balo)|(?:đồ|nội thất) cơ bản|sẵn (?:đồ|nội thất)|giường[^\n]{0,12}tủ"


def chuan_hoa(chu):
    """Chữ thường, bỏ kiểu chữ trang trí (𝐏𝐡𝐨̀𝐧𝐠), thống nhất cách bỏ dấu (hoà → hòa) và mở chữ viết tắt."""
    chu = unicodedata.normalize("NFKC", chu).replace("\\n", "\n").lower()
    chu = DAU_RE.sub(lambda m: DAU[m[1] or m[2]], chu)
    return VIET_TAT_RE.sub(lambda m: VIET_TAT[m[0]], chu)


NHIEU_NGU = re.compile(r"\b[2-9] ?(?:n|pn|ngủ|phòng ngủ)(?![^\W\d_])|\b[2-9]n ?\d?k\b|\bhai phòng ngủ\b")
MOT_NGU = re.compile(r"\b1n ?1k\b|\b1k ?1n\b|\b1 ?ngủ 1 ?khách|\b1 ?(?:pn|phòng ngủ)(?!\w)|tách bếp|bếp tách|#\w*(?:chdv|ccmn|ccmini|studio|canhodichvu)")
MOI_GIOI = re.compile(r"(?:\bchuyên\b|\bliên hệ\b|\blh\b|\bzalo\b)[^\n#]*")  # lời giới thiệu của môi giới, không nói về phòng này


def loai_phong(tieu_de, mo_ta=""):
    """"nguyên căn" gồm cả căn từ 2 phòng ngủ trở lên, giá khác hẳn phòng trọ nên để riêng."""
    t, ca_bai = chuan_hoa(tieu_de), MOI_GIOI.sub(" ", chuan_hoa(tieu_de + "\n" + mo_ta))
    if re.search(r"ghép|ký túc|kí túc|\bktx\b|dorm|giường tầng|sleep ?box", t):
        return "ở ghép"
    if "nguyên căn" in t or (NHIEU_NGU.search(ca_bai) and not re.search(MOT_NGU.pattern + "|studio", ca_bai)):
        return "nguyên căn"
    if re.search(r"căn hộ|chung cư|studio|ccmn|chdv|\bcăn 1\b", ca_bai[:len(t) + 200]) or MOT_NGU.search(ca_bai):
        return "căn hộ mini"
    return "phòng"


def noi_that_tu_chu(chu):
    chu = re.sub(CON_TRONG, " ", chuan_hoa(chu))
    return "trống" if re.search(TRONG, chu) else "đầy đủ" if re.search(DAY_DU, chu) else "không rõ"


def tien_nghi_tu_chu(chu):
    chu = KHONG_CO.sub(" ", chuan_hoa(chu))
    return {ten: int(bool(re.search(mau, chu))) for ten, mau in TIEN_NGHI.items()}


CHU_GIA = re.compile(
    r"giá rẻ|siêu rẻ|\brẻ\b|cao cấp|\bgiá\b|\b(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười) (?:triệu|trăm|nghìn|ngàn|củ)\b"
    r"|\d+(?:[.,]\d+)*\w*(?:\s*(?:tr|triệu|trieu|k|nghìn|ngàn|đ|vnđ|vnd|đồng|củ)\b(?:\s*\d+)?)?|\b(?:triệu|trăm|nghìn|ngàn|rưỡi|tháng|đồng|củ)\b")
TIM_PHONG = "đây có vẻ là bài của người đi tìm phòng, không phải tin cho thuê"
GHEP_CAO = "cao hơn mức ở ghép thường thấy, có thể là giá cả phòng hoặc ghép trong căn hộ"
NGOAI_PHAM_VI = "ngoài phạm vi, web chỉ tính cho phòng trọ và căn hộ một phòng ngủ"
IT_TU = 20  # bài ngắn hơn thì phần chữ không giúp đoán giá tốt hơn


def bo_gia(chu):
    """Bỏ mọi con số và chữ nói về giá, để mô hình không nhìn thấy giá đăng trong bài."""
    return " ".join(re.findall(r"\w+", CHU_GIA.sub(" ", chuan_hoa(chu))))


def dac_trung(d):
    """Thêm các cột mô hình cần. d có: thanh_pho, quan, phuong, dien_tich, nam, loai_phong, noi_that, bai và 9 cột tiện nghi."""
    d = d.copy()
    d["log_dt"] = np.log(d.dien_tich)
    for tp in THANH_PHO:  # mỗi thành phố có hệ số riêng
        o = d.thanh_pho == tp
        d["log_dt " + tp], d["dien_tich " + tp], d["nam " + tp] = d.log_dt * o, d.dien_tich * o, (d.nam - 2026) * o
        for k in TIEN_NGHI:
            d[f"{k} {tp}"] = d[k] * o
    d["quan_day_du"] = d.thanh_pho + " - " + d.quan
    d["phuong_day_du"] = d.quan_day_du + " - " + d.phuong
    d["loai_tp"] = d.thanh_pho + " - " + d.loai_phong
    d["noi_that_tp"] = d.thanh_pho + " - " + d.noi_that
    return d


SO = ["log_dt", "dien_tich", "nam"] + [f"{k} {tp}" for tp in THANH_PHO for k in ("log_dt", "dien_tich", "nam", *TIEN_NGHI)]
NHOM = ["quan_day_du", "phuong_day_du", "loai_tp", "noi_that_tp"]


def tao_mo_hinh(chu=True):
    """Ridge trên log giá. chu=True: dùng thêm chữ trong bài đăng (đã bỏ giá)."""
    cot = [("so", StandardScaler(), SO), ("nhom", OneHotEncoder(handle_unknown="ignore", min_frequency=5), NHOM), ("co", "passthrough", list(TIEN_NGHI))]
    if chu:
        cot.append(("chu", TfidfVectorizer(ngram_range=(1, 2), min_df=8, max_features=8000, sublinear_tf=True), "bai"))
    return make_pipeline(ColumnTransformer(cot), Ridge(8 if chu else 2, solver="sparse_cg" if chu else "auto"))


def doc_du_lieu(duong_dan=DU_LIEU):
    t = pd.read_csv(duong_dan, low_memory=False)
    t["tieu_de"], t["mo_ta"] = t.tieu_de.fillna(""), t.mo_ta.fillna("")
    chu = t.tieu_de + ". " + t.mo_ta
    d = pd.DataFrame({"thanh_pho": t.thanh_pho, "quan": t.quan_cu.fillna("không rõ"), "phuong": t.phuong.fillna("không rõ").str.lower(),
                      "dien_tich": t.dien_tich_m2, "gia": t.gia_trieu, "tieu_de": t.tieu_de, "mo_ta": t.mo_ta, "link": t.link})
    ngay = pd.to_datetime(t.ngay_dang)
    d["nam"] = ngay.dt.year + ngay.dt.dayofyear / 365
    d["loai_phong"] = [loai_phong(a, b) for a, b in zip(t.tieu_de, t.mo_ta)]
    # TP.HCM và Đà Nẵng có sẵn cột nội thất do người đăng chọn, Hà Nội phải đọc từ bài đăng
    co_san = {"1.0": "đầy đủ", "2.0": "đầy đủ", "3.0": "trống", "Đầy đủ nội thất": "đầy đủ", "Nội thất cao cấp": "đầy đủ",
              "Nội thất cơ bản": "đầy đủ", "Không nội thất": "trống", "Không xác định": "không rõ"}
    d["noi_that"] = t.noi_that.map(co_san).fillna(chu.map(noi_that_tu_chu))
    for ten, cot in zip(TIEN_NGHI, zip(*[tien_nghi_tu_chu(c).values() for c in chu])):
        d[ten] = cot
    dn = t.thanh_pho == "Đà Nẵng"  # bộ Đà Nẵng không có bài đăng, chỉ có vài cột tiện nghi
    d.loc[dn, "gac"], d.loc[dn, "ban_cong"] = t.gac[dn].fillna(0).astype(int), t.ban_cong[dn].fillna(0).astype(int)
    d["bai"] = chu.map(bo_gia)
    return d


@lru_cache
def studio_da_nang(it_nhat=20):
    """Khoảng giá chung (thấp, giữa, cao, số tin) của căn hộ mini Đà Nẵng, None nếu chưa đủ tin.

    Quá ít tin nên không tính theo quận hay diện tích: đã thử cho vào Ridge thì đoán lệch hơn cách này.
    """
    if not STUDIO_DN.exists():
        return None
    g = pd.read_csv(STUDIO_DN).gia_trieu
    return (*(float(x) for x in g.quantile([.2, .5, .8])), len(g)) if len(g) >= it_nhat else None


def it_tin(tin):
    """Kết quả của studio_da_nang nếu tin thuộc loại này."""
    return studio_da_nang() if (tin.get("thanh_pho"), tin.get("loai_phong")) == ("Đà Nẵng", "căn hộ mini") else None


class DinhGia:
    """Hai mô hình (có chữ và không có chữ trong bài) cùng mức lệch thường gặp của từng thành phố."""

    def __init__(self, d, khoang=0.6, chia=5):
        f, y, nhom = dac_trung(d), np.log(d.gia), nhom_tin(d)
        self.mo, self.lech = {}, {}
        for chu in (True, False):
            lech = y - cross_val_predict(tao_mo_hinh(chu), f, y, cv=GroupKFold(chia), groups=nhom)
            for tp in THANH_PHO:
                self.lech[chu, tp] = tuple(lech[d.thanh_pho == tp].quantile([.5 - khoang / 2, .5 + khoang / 2]))
            self.mo[chu] = tao_mo_hinh(chu).fit(f, y)
        self.nam = float(d.nam.max())
        self.quan = {tp: sorted(q for q in d.quan[d.thanh_pho == tp].unique() if q != "không rõ") for tp in THANH_PHO}
        self.dt_giua = d.groupby("thanh_pho").dien_tich.median().to_dict()
        self.so_tin = d.groupby(["thanh_pho", "loai_phong"]).size().to_dict()

    def du_du_lieu(self, tin, it_nhat=20):
        """Có đủ tin cùng thành phố, cùng loại phòng và diện tích gần đó để nhận xét không."""
        dt = tin.get("dien_tich")
        if tin.get("loai_phong") == "nguyên căn":
            return False
        if dt is not None and not DT_NHO <= dt <= DT_LON:
            return False
        return bool(it_tin(tin)) or self.so_tin.get((tin.get("thanh_pho"), tin.get("loai_phong") or "phòng"), 0) >= it_nhat

    @staticmethod
    def _co_chu(tin):
        return tin.get("thanh_pho") != "Đà Nẵng" and len((tin.get("bai") or "").split()) >= IT_TU  # Đà Nẵng không có bài đăng để học

    def _log_gia(self, cac_tin):
        ds = []
        for tin in cac_tin:
            r = {"quan": "không rõ", "phuong": "không rõ", "loai_phong": "phòng", "noi_that": "không rõ", "nam": self.nam, "bai": "", **dict.fromkeys(TIEN_NGHI, 0)}
            r.update({k: v for k, v in tin.items() if v is not None and k != "gia"})
            r.setdefault("dien_tich", self.dt_giua[r["thanh_pho"]])
            ds.append(r)
        f, co = dac_trung(pd.DataFrame(ds)), np.array([self._co_chu(t) for t in cac_tin])
        kq = np.zeros(len(f))
        for chu in (True, False):
            if (co == chu).any():
                kq[co == chu] = self.mo[chu].predict(f[co == chu])
        return kq

    def nhieu_khoang_gia(self, cac_tin):
        """Mỗi tin một dòng (thấp, giữa, cao), triệu đồng. Không dùng giá đăng. "bai" là bài đăng đã qua bo_gia."""
        lech = [self.lech[self._co_chu(t), t["thanh_pho"]] for t in cac_tin]
        return np.exp(self._log_gia(cac_tin)[:, None] + np.array([(a, 0, b) for a, b in lech])).round(2)

    def khoang_gia(self, tin):
        if it_tin(tin):
            return it_tin(tin)[:3]
        return tuple(float(x) for x in self.nhieu_khoang_gia([tin])[0])

    def nhan_xet(self, tin):
        gia = tin.get("gia")
        if tin.get("tim_phong"):
            return TIM_PHONG
        if tin.get("loai_phong") == "nguyên căn":
            return NGOAI_PHAM_VI
        if not self.du_du_lieu(tin):
            return "chưa đủ dữ liệu về loại phòng này ở " + tin["thanh_pho"] if tin.get("thanh_pho") else None
        if gia is None:
            return None
        thap, _, cao = self.khoang_gia(tin)
        if tin.get("loai_phong") == "ở ghép" and gia > 1.2 * cao:
            return GHEP_CAO
        return "rẻ hơn thường thấy" if gia < thap else "đắt hơn thường thấy" if gia > cao else "trong khoảng thường thấy"

    def cau_hoi(self, tin):
        """Những điều nên hỏi lại chủ trọ, điều ảnh hưởng tới giá nhiều nhất đứng trước. Mỗi phần tử: (câu hỏi, giải thích)."""
        if tin.get("thanh_pho") not in THANH_PHO:
            return [("Phòng ở Hà Nội, TP.HCM hay Đà Nẵng?", "mới có dữ liệu của ba thành phố này")]
        if tin.get("tim_phong") or not self.du_du_lieu(tin):
            return []
        viet = lambda *so: [f"{x:.1f}".replace(".", ",") for x in so]
        thap, giua, cao = self.khoang_gia(tin)
        ds = []
        if tin.get("gia") is None:  # chưa có giá thì chưa so được, nên luôn hỏi trước
            ds.append((np.inf, "Giá thuê bao nhiêu một tháng?", "tin không ghi giá, mức thường thấy là {} đến {} triệu".format(*viet(thap, cao))))
        if tin.get("dien_tich") is None:
            a, b = np.exp(self._log_gia([{**tin, "dien_tich": x} for x in (15, 30)]))
            ds.append((abs(b - a), "Phòng rộng bao nhiêu m²?", "15 m² thường khoảng {} triệu, 30 m² khoảng {} triệu".format(*viet(a, b))))
        if tin.get("quan") in (None, "không rõ"):
            g = np.exp(self._log_gia([{**tin, "quan": q} for q in self.quan[tin["thanh_pho"]]]))
            a, b = np.quantile(g, [.1, .9])
            ds.append((b - a, "Phòng ở quận nào?", "tùy quận, giá có thể từ {} đến {} triệu".format(*viet(a, b))))
        elif tin.get("quan_doan"):
            loai, ten = tin["quan"].split(" ", 1)
            ds.append((giua, f"Phòng ở {loai} {ten.title()} phải không?", "bài không ghi quận, web đoán từ tên đường nên có thể sai"))
        if tin.get("noi_that") in (None, "không rõ"):
            a, b = np.exp(self._log_gia([{**tin, "noi_that": x} for x in ("trống", "đầy đủ")]))
            ds.append((abs(b - a), "Phòng trống hay có sẵn nội thất?", "phòng trống khoảng {} triệu, đủ nội thất khoảng {} triệu".format(*viet(a, b))))
        if tin.get("gia") and tin.get("loai_phong", "phòng") != "ở ghép" and tin["gia"] < 0.6 * giua:
            ds.append((giua, "Giá này tính theo phòng hay theo người?", "giá thấp hơn nhiều so với cả phòng, có thể là giá ở ghép"))
        if it_tin(tin):  # khoảng giá chung, biết thêm quận hay diện tích cũng không đổi
            return [(h, g) for a, h, g in ds if a == np.inf]
        if tin.get("gia") and tin.get("loai_phong") == "ở ghép" and tin["gia"] > 1.2 * cao:
            ds.append((giua, "Giá này là của cả phòng hay của một người?", "cao hơn nhiều so với mức ở ghép thường thấy"))
        return [(h, g) for _, h, g in sorted(ds, key=lambda x: -x[0])]


def nhom_tin(d, giong=0.6):
    """Tin đăng lại hoặc gần giống nhau có chung một số, để luôn nằm cùng một phía khi chia dữ liệu."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    nhom = np.arange(len(d))
    vt = np.flatnonzero((d.bai != "").to_numpy())
    x = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(d.bai.iloc[vt])
    a, b = [], []
    for k in range(0, len(vt), 1000):
        i, j = np.nonzero((x[k:k + 1000] @ x.T).toarray() > giong)
        a.append(i + k), b.append(j)
    a, b = np.concatenate(a), np.concatenate(b)
    nhom[vt] = vt[0] + connected_components(csr_matrix((np.ones(len(a), bool), (a, b)), shape=(len(vt), len(vt))), directed=False)[1] + len(d)
    return nhom
