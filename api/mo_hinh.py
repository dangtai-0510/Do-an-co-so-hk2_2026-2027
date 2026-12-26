"""Mô hình học máy: làm sạch, tách ý, phân loại. Code lấy từ notebook 2."""
import re
import unicodedata
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

NHAN = {"sentiment": ["Cần cải thiện", "Trung lập", "Khen"],
        "topic": ["Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác"]}

TEENCODE = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không", "hong": "không", "kg": "không", "dc": "được", "đc": "được",
    "vs": "với", "j": "gì", "gv": "giảng viên", "sv": "sinh viên", "bt": "bài tập", "lt": "lý thuyết", "mn": "mọi người",
    "cx": "cũng", "r": "rồi", "rùi": "rồi", "trc": "trước", "mk": "mình", "bik": "biết", "hs": "học sinh",
    "csvc": "cơ sở vật chất", "ok": "tốt", "oke": "tốt", "okie": "tốt", "nhìu": "nhiều", "lun": "luôn", "lag": "chậm",
    "vl": "", "vcl": "", "ntn": "như thế nào", "đt": "điện thoại",
}


def lam_sach(cau):
    cau = unicodedata.normalize("NFC", cau).lower()
    cau = re.sub(r"wzjwz\d+", "tenrieng", cau)          # mã che tên người
    cau = re.sub(r"([^\W\d_])\1{2,}", r"\1", cau)       # "hayyyy" thành "hay"
    cau = re.sub(r"[^\W_]+", lambda m: TEENCODE.get(m[0], m[0]), cau)
    return re.sub(r"\s+", " ", cau).strip()


def tfidf():
    return TfidfVectorizer(lowercase=False, token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), min_df=2, sublinear_tf=True)

C = {"sentiment": 3, "topic": 5}  # chọn bằng kiểm tra chéo, notebook 2 mục 2.3
SO_TU = {"sentiment": 5000, "topic": 6000}  # chỉ giữ chừng này từ và cụm từ liên quan nhất tới nhãn


def bo_dau(s):
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).replace("đ", "d")


def tao_mo_hinh(bai):
    return make_pipeline(tfidf(), SelectKBest(chi2, k=SO_TU[bai]),
                         LogisticRegression(C=C[bai], max_iter=3000, class_weight="balanced"))


def ket_cau(cau):
    return cau.rstrip(" .!?,;") + " ."

PHU_DINH_KEP = re.compile(
    r"\b(?:không|khong) (?:(?:có|co) )?(?:(?:điều|dieu|cái|cai|vấn đề|van de) )?(?:(?:gì|gi) )?(?:(?:là|la|để|de|phải|phai) )*"
    r"(?:(?:không|khong) (?:hài lòng|hai long)|chê|che|phàn nàn|phan nan)\b")
PHU_DINH = re.compile(r"\b(không|chưa|chẳng|thiếu|ít|khong|chua|chang|thieu|it) (\w+)( \w+)?")


def danh_dau_phu_dinh(cau):
    cau = PHU_DINH_KEP.sub("phudinhkep", cau)
    return PHU_DINH.sub(lambda m: m[0] + " " + m[0].replace(" ", "_"), cau)


def bien_doi(cau):
    return danh_dau_phu_dinh(ket_cau(cau))


def nhan_nghi_sai(X, y, bai, muc=0.9):
    p = cross_val_predict(tao_mo_hinh(bai), X, y, cv=5, method="predict_proba", n_jobs=-1)
    return (p.max(1) >= muc) & (p.argmax(1) != y)


def tach_tu(cau):
    return re.findall(r"[^\W\d_]+", cau)

# Tách mạnh: "nhưng", dấu chấm. Tách nhẹ: dấu phẩy, vì phẩy hay dùng để liệt kê.
CHO_TACH = re.compile(
    r"(\s*[.;!?\n]+\s*|\s*,?\s+(?:nhưng mà|nhưng|tuy nhiên|có điều|nhung ma|nhung|tuy nhien|co dieu)\s+|\s*,\s*)", re.I)


def cat_ve(cau):
    """Trả về [(vế, tách mạnh hay không)]."""
    manh, kq = True, []
    for i, p in enumerate(CHO_TACH.split(cau)):
        if i % 2:
            manh = p.strip() != ","
        elif p.strip(" ,-"):
            p = p.strip(" ,-")
            if kq and len(p.split()) < 3 and not manh:  # vế quá ngắn thì nhập vào vế trước
                kq[-1] = (kq[-1][0] + ", " + p, kq[-1][1])
            else:
                kq.append((p, manh))
    return kq


class BoPhanTich:
    def __init__(self, bang, nguong=0.7):
        self.nguong, self.tach_manh, self.tach_nhe = nguong, 0.5, 0.9
        cau = [lam_sach(c) for c in bang.sentence]
        X = np.array([bien_doi(c) for c in cau], dtype=object)
        self.mo_hinh = {}
        for bai in NHAN:
            y = bang[bai].to_numpy()
            giu = ~nhan_nghi_sai(X, y, bai)
            self.mo_hinh["có dấu", bai] = tao_mo_hinh(bai).fit(X[giu], y[giu])
            self.mo_hinh["không dấu", bai] = tao_mo_hinh(bai).fit([bo_dau(x) for x in X[giu]], y[giu])
        dem = Counter(w for c in cau for w in tach_tu(c))
        tu_vung = {w for w, n in dem.items() if n >= 2}
        self.tu_vung = tu_vung | {bo_dau(w) for w in tu_vung}

    def la_rac(self, cau):
        tu = tach_tu(lam_sach(cau))
        if not tu:
            return True
        return (sum(w in self.tu_vung for w in tu) / len(tu) < 0.5
                or (len(tu) >= 4 and len(set(tu)) / len(tu) < 0.4))

    def xac_suat(self, ds, bai, ve=False):
        """Câu không dấu dùng mô hình riêng. ve=True: chỉ là một vế, nên không thêm dấu chấm cuối."""
        sach = [danh_dau_phu_dinh(lam_sach(c)) if ve else bien_doi(lam_sach(c)) for c in ds]
        kq = [None] * len(sach)
        for kieu in ("có dấu", "không dấu"):
            vt = [i for i, c in enumerate(ds)
                  if (c.lower() == bo_dau(c.lower())) == (kieu == "không dấu")]
            if vt:
                X = [bo_dau(sach[i]) if kieu == "không dấu" else sach[i] for i in vt]
                for i, p in zip(vt, self.mo_hinh[kieu, bai].predict_proba(X)):
                    kq[i] = p
        return kq

    def _nhan(self, ds, ve=False):
        ps, pt = self.xac_suat(ds, "sentiment", ve), self.xac_suat(ds, "topic", ve)
        return [{"text": c, "s": int(a.argmax()), "ps": float(a.max()), "t": int(b.argmax()), "pt": float(b.max())}
                for c, a, b in zip(ds, ps, pt)]

    def tach_y(self, cau):
        """Cắt thử, phân loại từng vế, rồi gộp các vế liền nhau không đổi nhãn rõ ràng."""
        ve = cat_ve(cau)
        nguyen = self._nhan([cau])[0]
        if len(ve) < 2:
            return [nguyen]
        kq = []
        for v, (_, manh) in zip(self._nhan([t for t, _ in ve], ve=True), ve):
            truoc, can = (kq[-1] if kq else None), (self.tach_manh if manh else self.tach_nhe)
            doi = truoc and any(
                v[n] != truoc[n] and min(v[p], truoc[p]) >= can and not (n == "t" and 3 in (v[n], truoc[n]))
                for n, p in (("s", "ps"), ("t", "pt")))
            if truoc and not doi:
                kq[-1] = self._nhan([truoc["text"] + " , " + v["text"]], ve=True)[0]
            else:
                kq.append(v)
        return kq if len(kq) > 1 else [nguyen]

    def luu(self, file):
        joblib.dump(vars(self), file)

    @classmethod
    def mo(cls, file):
        bo = cls.__new__(cls)
        vars(bo).update(joblib.load(file))
        return bo
