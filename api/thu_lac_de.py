"""Đo bộ lọc câu lạc đề bằng Groq thật (khoảng 8 lần gọi, mất chừng 3 phút):  python thu_lac_de.py"""
import time
from pathlib import Path

import pandas as pd

import llm
from mo_hinh import BoPhanTich

LAC_DE = """hôm nay ăn phở bò
tối nay đi xem phim không
trời hôm nay mưa to quá
bóng đá việt nam thắng rồi
mình thích nghe nhạc sơn tùng
con mèo nhà em rất dễ thương
quán trà sữa gần trường ngon lắm
em đói quá
giá xăng lại tăng
bán iphone cũ giá rẻ
chúc mọi người ngủ ngon
em mới chia tay người yêu
game này hay quá
xe em bị hỏng
cuối tuần đi đà lạt
alo alo một hai ba
mẹ em nấu ăn rất ngon
áo này đẹp quá
hôm qua em ngủ muộn
đường về quê kẹt xe quá trời""".split("\n")

if __name__ == "__main__":
    thu_muc = Path(__file__).resolve().parent
    bo = BoPhanTich.mo(thu_muc / "bo_phan_tich.joblib")
    test = next(d for d in map(pd.read_parquet, thu_muc.parent.glob("*.parquet")) if len(d) == 3166)
    # Góp ý thật thuộc nhóm "Khác" là nhóm dễ bị loại nhầm nhất
    that = test[test.topic == 3].sentence.sample(60, random_state=0).tolist()
    for ten, ds in (("Câu lạc đề", LAC_DE), ("Góp ý thật nhóm Khác", that)):
        kq = [None] * len(ds)
        for nhom in (10, 3):  # lượt sau hỏi lại những câu còn thiếu, theo nhóm nhỏ hơn
            thieu = [i for i, k in enumerate(kq) if k is None]
            for i in range(0, len(thieu), nhom):
                vt = thieu[i:i + nhom]
                print(f"{ten}: đang hỏi {i + len(vt)}/{len(thieu)}", flush=True)
                for v, k in zip(vt, llm.hoi([ds[v] for v in vt], bo.kho)):
                    kq[v] = k
                time.sleep(20)
        loai = [c for c, k in zip(ds, kq) if k and not k[2] and k[1] == 3]
        print(f"\n{ten}: loại {len(loai)}/{len(ds)}, không hỏi được {kq.count(None)}")
        for c in (loai if ten != "Câu lạc đề" else [c for c in ds if c not in loai]):
            print("  bị loại nhầm?" if ten != "Câu lạc đề" else "  để lọt:", c)
