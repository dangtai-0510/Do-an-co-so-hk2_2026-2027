"""Đoán quận từ tên đường, địa danh trong bài đăng bằng Logistic Regression. Đánh giá ở notebook 2."""
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dinh_gia import chuan_hoa

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

CHAC = 0.5      # đủ chắc để tự điền quận
RAT_CHAC = 0.9  # đủ chắc để nhắc là bài ở thành phố khác
DOAN = 0.3      # đoán thử rồi hỏi lại người dùng, đúng khoảng 2/3 số lần
HOP_LY = 0.1    # đủ hợp lý để tin gợi ý của LLM hoặc của luật

# Dấu hiệu tin ở TP.HCM và ở Hà Nội, dùng để lọc tin bị trang gốc ghi nhầm thành phố
DAU_HCM = re.compile(
    r"hồ chí minh|\bhcm\b|tphcm|sài gòn|thủ đức|(?<!đại )linh (?:đông|trung|tây|chiểu|xuân)|hiệp bình|trường thọ|tăng nhơn phú"
    r"|long trường|long thạnh mỹ|phước long|nguyễn duy trinh|lã xuân oai|lê văn việt|xa lộ hà nội|kha vạn cân|man thiện|bình thạnh"
    r"|gò vấp|tân bình|tân phú|bình tân|phú nhuận|nhà bè|hóc môn|\b(?:q|quận|q\.|quận\.) ?(?:[1-9]|1[0-2])\b|hutech|\bute\b|spkt"
    r"|\bufm\b|khu công nghệ cao|\bkcnc\b|giga ?mall|lê văn sỹ")
DAU_HN = re.compile(
    r"hà nội|\bhn\b|cầu giấy|đống đa|thanh xuân|hoàng mai|hai bà trưng|ba đình|hà đông|từ liêm|long biên|tây hồ|hoàn kiếm|gia lâm"
    r"|đông anh|thanh trì|hoài đức|thạch thất|hòa lạc|mỹ đình")
# phongtro.vn tự chèn "..., Hà Nội" vào mọi tin nên không tính là dấu hiệu
TU_CHEN = re.compile(r"xa lộ hà nội|không chung chủ tại .{3,90}?, hà nội")


# Cụm nói về nơi ở gần, không phải địa chỉ phòng: "gần Quận 3", "tiện đi Quận 1"
O_GAN = re.compile(r"\b(?:gần|sát|kế|cạnh|giáp|cách|liền kề|thuận tiện|tiện (?:đi|di|qua|ra)|di chuyển|đi lại|qua|ra|sang|tới|đến|đi|nối|thông|ngay ngã|hỗ trợ)\b[^\n.!?•]*")

# Đà Nẵng không có bài đăng để học, nên tra theo phường cũ, tên đường và trường. Danh sách soạn tay, chỉ gồm nơi nằm hẳn trong một quận.
DA_NANG = {
    "quận liên chiểu": r"hòa khánh|hòa minh|hòa hiệp|hải vân|bách khoa|sư phạm(?! kỹ thuật)|nguyễn lương bằng|âu cơ|tôn đức thắng|hoàng thị loan|nguyễn sinh sắc|kinh dương vương|bàu tràm|thủy tú|bùi tấn diên|trần triệu luật|hòa phú \d+|phú xuân \d+|đồng khởi|ngã ba huế",
    "quận ngũ hành sơn": r"mỹ an|khuê mỹ|hòa hải|hòa quý|vku|việt hàn|đh kinh tế|đại học kinh tế|non nước|lê văn hiến|trần đại nghĩa|châu thị vĩnh tế|hồ xuân hương|an thượng|mỹ đa đông|hói kiểng|lê quang đạo|đa mặn|lê trí viễn",
    "quận sơn trà": r"an hải|mân thái|thọ quang|phước mỹ|nại hiên đông|ngô quyền|phạm văn đồng|võ văn kiệt|trần hưng đạo|nguyễn công trứ|hà bổng|dương đình nghệ|hồ nghinh|chu huy mân|vũ ngọc nhạ|trần thanh mại|lê hữu trác",
    "quận cẩm lệ": r"khuê trung|hòa an|hòa phát|hòa thọ|hòa xuân|đh ngoại ngữ|đại học ngoại ngữ|ông ích đường|cách mạng tháng|tôn đản|phạm hùng|nguyễn phước lan|cồn dầu|cẩm nam|thiều chửu|bình hòa \d+",
    "quận thanh khê": r"an khê|chính gián|thạc gián|tam thuận|vĩnh trung|xuân hà|tân chính|hòa khê|điện biên phủ|hà huy tập|nguyễn phước nguyên|trần cao vân|thái thị bôi|huỳnh ngọc huệ|phùng hưng|nguyễn văn huề",
    "quận hải châu": r"hòa cường|hòa thuận|thuận phước|thạch thang|nam dương|phước ninh|bình hiên|kiến trúc|sư phạm kỹ thuật|bạch đằng|lê đình dương|hoàng diệu|trưng nữ vương|núi thành|phan châu trinh|lê thanh nghị|tiểu la|hàn thuyên|thi sách|trường thi|hóa sơn|yên bái|trần bình trọng|nguyễn lộ trạch",
}


def quan_da_nang(chu):
    """Tên quận ghi thẳng trong bài đứng trước, rồi tới địa danh. Nếu địa danh chỉ về nhiều quận thì trả về None."""
    chu = chuan_hoa(chu)
    for doan in (O_GAN.sub(" ", chu), chu):  # tin địa chỉ trước, rồi mới xét nơi ở gần
        ghi = [q for q in DA_NANG if re.search(rf"\b{q.split(' ', 1)[1]}\b", doan)]
        co = ghi or [q for q, mau in DA_NANG.items() if re.search(rf"\b(?:{mau})\b", doan)]
        if len(co) == 1:
            return co[0]
    return None


def quan_ghi_ro(chu, cac_quan):
    """Quận mà bài ghi thẳng ở phần địa chỉ. Bài nhắc nhiều quận thì xem riêng dòng địa chỉ, vẫn không rõ thì trả về None."""
    chu = O_GAN.sub(" ", chuan_hoa(chu))
    co = _quan_co_ten(chu, cac_quan)
    if len(co) > 1:
        co = _quan_co_ten("\n".join(x for x in chu.split("\n") if re.search(r"địa chỉ|đ/c", x)), cac_quan)
    return co[0] if len(co) == 1 else None


def _quan_co_ten(chu, cac_quan):
    return [q for q in cac_quan for t in [re.escape(q.split(" ", 1)[1])] if re.search(rf"\b(?:quận|q\.?)\s*{t}\b" if t.isdigit() else rf"\b{t}\b", chu)]


def chuan(chu):
    """Chuẩn hóa chữ, bỏ giá và diện tích."""
    return re.sub(r"\d+(?:[.,]\d+)*\s*(?:m2|m²|tr\b|triệu|k\b)", " ", chuan_hoa(chu).replace("\n", " "))


class HocQuan:
    def __init__(self, d):
        d = d[(d.quan != "không rõ") & (d.tieu_de + d.mo_ta != "")]
        chu, nhan = (d.tieu_de + ". " + d.mo_ta).map(chuan), d.thanh_pho + " - " + d.quan
        # Học thêm bản đã xóa tên quận, để máy nhận ra quận cả khi bài chỉ ghi tên đường
        ten = "|".join(sorted({re.escape(q.split(" ", 1)[1]) for q in d.quan.unique()}, key=len, reverse=True))
        che = chu.str.replace(rf"(?:\b(?:quận|huyện|q\.?) ?)?\b(?:{ten})\b", " ", regex=True)
        self.mo = make_pipeline(TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=40000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b"),
                                LogisticRegression(C=30, max_iter=200))
        self.mo.fit(pd.concat([chu, che]), pd.concat([nhan, nhan]))
        self.lop = [tuple(x.split(" - ")) for x in self.mo[-1].classes_]

    def xac_suat(self, cac_bai):
        """Mỗi bài một dòng, mỗi cột là một (thành phố, quận)."""
        return pd.DataFrame(self.mo.predict_proba([chuan(b) for b in cac_bai]), columns=pd.MultiIndex.from_tuples(self.lop))


def loc_va_dien_quan(d, chac=0.7):
    """Bỏ tin TP.HCM bị ghi nhầm là Hà Nội, điền quận cho tin Hà Nội chưa rõ quận. Không dùng tới giá. Trả về (d mới, số tin bỏ, số tin điền)."""
    d = d.copy()
    x = d[(d.thanh_pho == "Hà Nội") & (d.quan == "không rõ")]
    chu = (x.tieu_de + ". " + x.mo_ta).map(lambda c: chuan_hoa(c).replace("\n", " "))
    nham = chu.map(lambda c: bool(DAU_HCM.search(c)) and not DAU_HN.search(TU_CHEN.sub(" ", c)))
    p = HocQuan(d).xac_suat(x.tieu_de + ". " + x.mo_ta).set_index(x.index)
    nham |= p["TP.HCM"].sum(axis=1) >= .5
    hn = p["Hà Nội"]
    dien = hn.idxmax(axis=1)[(hn.max(axis=1) >= chac) & ~nham]
    d.loc[dien.index, "quan"] = dien
    return d.drop(index=nham[nham].index), int(nham.sum()), len(dien)
