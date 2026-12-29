# Ước lượng giá và tư vấn thuê phòng trọ

**Đề tài (dự kiến, chờ thầy duyệt):** Xây dựng ứng dụng Web ước lượng giá và tư vấn thuê phòng trọ sử dụng học máy và mô hình ngôn ngữ lớn.

**Tiến độ (29/12/2026):** mô hình giá, phần đọc tin và backend đã chạy, có trang thử trên máy. Đã chấm trên 240 tin của trang cho thuê và 75 bài Facebook thật qua hai vòng, đã sửa lỗi theo kết quả. Đang làm giao diện React, tiếp theo là lời khuyên từ LLM.

## Ý tưởng

Sinh viên đi thuê trọ thường không biết một phòng giá như vậy là đắt hay rẻ. Ứng dụng cho dán tin đăng vào, rồi trả lời:

> "Phòng trọ khép kín 20m² Cầu Giấy, có điều hòa, 3,8 triệu"
>
> Giá thường thấy: 2,0–3,1 triệu. Tin này **đắt hơn thường thấy**.
>
> Nên hỏi thêm: phòng trống hay có sẵn nội thất? Phòng trống khoảng 2,4 triệu, đủ nội thất khoảng 2,8 triệu.

```mermaid
flowchart LR
    A[Tin đăng dán vào] --> B[LLM đọc: diện tích, nội thất, giá đăng]
    A --> Q[Logistic Regression đoán quận từ tên đường]
    A --> L[Luật đọc: loại phòng, tiện nghi]
    B --> C[Ridge đoán khoảng giá]
    Q --> C
    L --> C
    C --> D[So với giá đăng]
    C --> E[Chọn điều nên hỏi lại chủ trọ]
```

Mỗi cách đọc làm phần nó đọc tốt nhất. LLM chỉ đọc tin và gợi ý quận khi mô hình chưa chắc. Khoảng giá, nhận xét và câu hỏi lại do code tính từ mô hình, để LLM không tự bịa số. Đà Nẵng không có bài đăng để học nên quận tra theo danh sách phường, đường, trường. LLM lỗi hoặc hết lượt thì web vẫn chạy.

| Học máy | Dùng để | Học từ |
|---|---|---|
| Ridge Regression | Đoán giá và khoảng giá | 12.072 tin có giá |
| Logistic Regression | Đoán quận từ tên đường, trường, chợ | Tin có bài đăng và đã biết quận |

## Tiến độ

✅ xong · 🔄 đang làm · ⬜ chưa làm

| | Việc | Ở đâu, hoặc xong khi | Người làm |
|---|---|---|---|
| ✅ | Làm sạch tin 2015–2022, xem giá theo quận, so sánh mô hình | `notebooks/1_...` | Tài |
| ✅ | Gom 12.664 tin 2025–2026, bỏ 592 tin TP.HCM bị ghi nhầm Hà Nội, điền quận còn thiếu | `data/tin_2025_2026.csv`, `api/doc_quan.py` | Tài |
| ✅ | Mô hình đoán giá và khoảng giá, học thêm chữ trong bài đăng | `notebooks/2_...`, `api/dinh_gia.py` | Tài |
| ✅ | Mô hình đoán quận từ tên đường, trường, chợ | `notebooks/2_...`, `api/doc_quan.py` | Tài |
| ✅ | Đọc tin: ghép LLM, mô hình đoán quận và luật, hiểu chữ viết tắt | `api/doc_tin.py` | Tài |
| ✅ | Hỏi lại điều ảnh hưởng tới giá nhiều nhất khi tin thiếu thông tin | `api/dinh_gia.py` | Tài |
| ✅ | Backend FastAPI và trang thử: dán tin, xem kết quả, sửa rồi tính lại | `api/main.py`, `api/thu.html` | Tài |
| ✅ | Chấm LLM trên 240 tin TP.HCM và Hà Nội, dò lỗi bằng 10 tin tự viết | `notebooks/2_...` | Tài |
| ✅ | Thử 30 bài Facebook thật, sửa lỗi theo kết quả, thêm ô chọn thành phố và báo ngoài phạm vi | `api/thu_nhieu_tin.py` | Tài |
| ✅ | Thử vòng 2 bằng 45 bài Facebook mới, thêm: giá theo đầu người, nhận ra bài tìm phòng, đoán quận rồi hỏi lại | `api/doc_tin.py` | Tài |
| ✅ | Gom 36 tin studio, căn hộ mini Đà Nẵng để web có khoảng giá cho loại này | `data/studio_da_nang.csv` | Tài |
| 🔄 | 1. Chốt đề tài với thầy | Có trả lời | Tài, Quỳnh |
| ⬜ | 2. Lời khuyên từ LLM, thử trên trang local trước | Không câu nào có số sai trong 30 tin thử | |
| 🔄 | 3. Giao diện React: dán tin, kết quả, lời khuyên, trả lời câu hỏi để tính lại | Dùng được trên điện thoại | Quỳnh |
| ⬜ | 4. Bản đồ giá theo quận | Bấm vào quận thấy mức giá | |
| ⬜ | 5. Chọn quận theo ngân sách, tô lên bản đồ | Nhập tiền và diện tích là ra danh sách quận | |
| ⬜ | 6. So 2–3 tin cạnh nhau | Dán 3 tin là ra bảng so sánh | |
| ⬜ | 7. Báo cáo, slide | | |

### Công nghệ

React (giao diện) → FastAPI (backend, chạy mô hình và gọi Groq). Không dùng NestJS và không cần đăng nhập, vì kiểm tra giá không cần tài khoản. Chỉ thêm MySQL nếu thầy yêu cầu có cơ sở dữ liệu.

## Tính năng đã chốt

Ngoài phần chính (dán tin, xem khoảng giá, hỏi lại), web sẽ có thêm một bản đồ và ba tính năng. Tất cả dùng lại mô hình đang có.

| Tính năng | Người dùng thấy gì | Làm thế nào |
|---|---|---|
| **Lời khuyên từ LLM** | 3–4 câu dễ hiểu: giá này ra sao, nên hỏi gì, có nên trả giá không. Kèm tin nhắn soạn sẵn để gửi chủ trọ | LLM viết lại kết quả đã tính, xem bên dưới |
| **Bản đồ giá theo quận** | Màu của quận cho biết đắt hay rẻ, bấm vào thì thấy mức giá | Leaflet và OpenStreetMap, xem bên dưới |
| **Chọn quận theo ngân sách** | Nhập 3 triệu, 20 m², TP.HCM thì các quận vừa tiền sáng lên, xếp từ rẻ đến đắt | Cho mô hình đoán giá cùng một phòng ở mọi quận |
| **So 2–3 tin cạnh nhau** | Phòng nào hợp giá hơn, phòng nào còn thiếu thông tin | Gọi `/kiem-tra` cho từng tin rồi xếp thành bảng |

### Lời khuyên từ LLM

1. Code tính trước khoảng giá, nhận xét và những điều còn thiếu.
2. LLM chỉ nhận các kết quả đó và viết lại thành lời khuyên. Không tự nghĩ ra giá.
3. Code kiểm tra lại: câu trả lời có con số nào không nằm trong kết quả đã tính thì bỏ, dùng câu viết sẵn.
4. Tin Đà Nẵng hoặc tin thiếu nhiều thông tin thì lời khuyên phải nói rõ là chưa chắc.

Khi báo cáo cần chấm: trong 30 lời khuyên, bao nhiêu câu có số sai hoặc khuyên trái với nhận xét.

### Bản đồ

- Mỗi quận là một vòng tròn, màu theo giá đoán của phòng khoảng 20 m². Quận có ít tin thì để màu xám, ghi "ít dữ liệu".
- Leaflet và nền OpenStreetMap miễn phí, không cần key.
- Chỉ hiện theo quận, không hiện vị trí từng phòng, vì chỉ bộ TP.HCM có tọa độ và địa chỉ là thông tin riêng.

## Ý tưởng để dành

Không nằm trong phạm vi hiện tại. Chỉ xem lại khi mọi việc ở bảng Tiến độ đã xong, hoặc đưa vào phần "Hướng phát triển" của báo cáo.

| Ý tưởng | Ghi chú | Độ khó |
|---|---|---|
| Thử thay đổi | Kéo thanh diện tích, đổi quận và thấy giá đổi theo, dùng lại `/tinh-lai` | Dễ |
| Danh sách cần xem khi tới phòng | Khóa, nước, sóng điện thoại, lối thoát hiểm, điều khoản cọc | Dễ |
| Nhắc điều cần cẩn thận | Ví dụ tin đòi cọc trước khi xem phòng. Chỉ nhắc, không kết luận là lừa đảo | Dễ |
| Gợi ý giá cho chủ trọ | Dùng lại mô hình, đổi cách trình bày | Dễ |
| Tổng chi phí mỗi tháng | Cộng điện, nước, mạng, gửi xe. Chỉ khoảng 1/5 tin có ghi giá điện nước | Vừa |
| Vì sao ra giá này | Chỉ giải thích bằng diện tích, quận, nội thất. **Không dùng tiện nghi**, vì tin có ghi điều hòa lại bị đoán rẻ hơn, giải thích ra sẽ sai | Vừa |
| Giá quanh trường đại học | Đà Nẵng đã có khoảng cách tới trường. Hà Nội, TP.HCM phải lọc theo tên trường trong bài | Vừa |
| Đọc ảnh chụp màn hình | Cần mô hình đọc được ảnh, phải che số điện thoại | Vừa |
| Nút "Đọc sai" | Lưu ô nào bị đọc sai để đo LLM trên tin thật, cần cơ sở dữ liệu | Vừa |
| Người thuê báo giá thuê thật | Cần nhiều người dùng và cách chặn số liệu giả | Khó |

### Không làm

- Đăng tin, nhắn tin, đặt cọc, thanh toán: thành một web cho thuê khác, lệch khỏi đề tài.
- Tự động lấy tin từ Facebook hay trang cho thuê: dễ vi phạm quy định của trang và dính thông tin cá nhân.
- Hiện lại từng tin trong bộ dữ liệu: chưa được tác giả cho phép. Chỉ hiện số liệu tổng hợp.

## Khác gì các dự án tương tự

Đã đọc mã nguồn hai dự án gần nhất ngày 28/12/2026. Cột cuối là mục tiêu của nhóm, phần nào chưa làm thì ghi rõ.

| | [Trọ Giá](https://github.com/phamduong0107/hanoi_hostel_predict_pricing_ml) | [Phòng Ơi](https://github.com/luongchibao/HeThongPhongOi) | Dự án này |
|---|---|---|---|
| Khu vực | Hà Nội | Đà Nẵng | Hà Nội, TP.HCM, Đà Nẵng |
| Người thuê dán tin lấy ở nơi khác | Không, phải điền form | Không, chỉ chủ trọ được dán để điền form | Có, đã viết phần đọc, có trang thử |
| Kết quả | Một con số | Khoảng ±9% cố định | Khoảng giá đo từ sai số thật của từng thành phố |
| Báo đắt hay rẻ | Không | Có, nhưng nhóm so sánh chọn theo chính giá đăng | Có, giá đoán không dùng giá đăng |
| Đo LLM đọc tin đúng bao nhiêu | Không dùng LLM để đọc tin | Chưa thấy công bố | Có, đã chấm 240 tin có sẵn đáp án và 75 bài Facebook |
| Hỏi lại phần tin còn thiếu | Không | Chỉ báo cho chủ trọ | Hỏi người thuê điều ảnh hưởng tới giá nhiều nhất |

## Kết quả

**Đoán giá**, đo trên 2.764 tin 2025–2026 để riêng, máy chưa từng thấy. Tin đăng lại gần giống nhau luôn nằm cùng một phía:

| | Lệch trung bình | Đoán lệch không quá 20% | Khoảng giá chứa đúng (mục tiêu 60%) |
|---|---|---|---|
| Hà Nội | 0,67 triệu | 62% | 59% |
| TP.HCM | 0,60 triệu | 71% | 62% |
| Đà Nẵng | 0,85 triệu | 49% | 59% |
| **Cả ba** | **0,65 triệu** | **66%** | **61%** |

**Chỉ có bài đăng, tự đọc rồi đoán giá**, đo trên 240 tin (180 TP.HCM, 60 Hà Nội):

| Cách đọc | Đúng quận | Đúng nội thất (chỉ TP.HCM) | Giá lệch trung bình |
|---|---|---|---|
| Luật | 48% | 57% | 0,84 triệu |
| Chỉ LLM | 50% | 62% | 0,91 triệu |
| Ghép, không LLM | 74% | 59% | 0,75 triệu |
| **Ghép, có LLM** (web đang dùng) | **75%** | **63%** | **0,75 triệu** |
| Biết đủ thông tin thật | | | 0,69 triệu |

- Phần cải thiện chính đến từ mô hình đoán quận. LLM một mình hay đoán bừa quận nên giá kém hơn cả luật.
- Khi đã có mô hình đoán quận, **LLM không giúp giá chính xác hơn** trên tin của trang cho thuê (chênh 0,00 triệu). LLM có ích ở chỗ hiểu chữ viết tắt, đọc nội thất, và sẽ dùng để viết lời khuyên.
- Ở những tin không ghi diện tích, LLM không bịa ra lần nào.
- Ở TP.HCM, 77% bài đăng không thấy ghi diện tích trong phần chữ. Thiếu cả diện tích, quận và nội thất thì tỉ lệ đoán trong 20% giảm từ 71% xuống 53%, nên phần hỏi lại là cần thiết.

**Thử trên bài Facebook thật**, số bài đọc đúng từng ô. Bài không ghi mà web để trống cũng tính là đúng. Đáp án ghi trước khi cho web đọc.

| | Quận | Giá | Diện tích | Nội thất | Loại phòng |
|---|---|---|---|---|---|
| Vòng 1, 30 bài, không LLM | 20 | 28 | 28 | 26 | 18 |
| **Vòng 1, có LLM** | **21** | **30** | **30** | **29** | **18** |
| Vòng 1, sau khi sửa | 29 | 30 | 30 | 29 | 29 |
| Vòng 2, 45 bài mới, không LLM | 33 | 42 | 44 | 42 | 40 |
| **Vòng 2, có LLM** | **33** | **42** | **44** | **42** | **40** |
| Vòng 2, sau khi sửa | 37 | 45 | 44 | 45 | 45 |

Vòng 1: 9 Hà Nội, 13 TP.HCM, 8 Đà Nẵng. Vòng 2: 18 Hà Nội, 22 TP.HCM, 5 Đà Nẵng, có chọn sẵn thành phố.

- **Chỉ hai dòng in đậm là điểm khách quan của web.** Các dòng "sau khi sửa" đo trên chính những bài đã dùng để sửa lỗi nên đẹp hơn thực tế.
- Từ vòng 1 sang vòng 2, bài mới được đọc tốt hơn ở loại phòng (18/30 lên 40/45). Hai vòng dùng bài khác nhau nên chỉ so tương đối.
- Ở vòng 2, LLM đọc thêm đúng 2 ô nhưng cũng làm sai 2 ô, nên tổng điểm bằng lúc không có LLM.
- Các luật sửa sau vòng 2 được kiểm lại trên 11.500 tin của trang cho thuê: số tin đọc đúng giá tăng từ 4.744 lên 4.846, tìm đúng quận tăng 3–4 điểm phần trăm ở phần tin để riêng.
- Bài Facebook thiếu thông tin hơn nhiều: vòng 1 chỉ 10/30 bài ghi giá và 5/30 bài ghi diện tích. Vì vậy web hỏi giá đầu tiên khi bài không ghi.
- Còn sai nhiều nhất là quận, khi bài chỉ ghi tên khu nhà hoặc tên đường ít gặp (Vinhomes Smart City, Đình Quán, Thành Thái).

### Hạn chế

- Là giá đăng, không phải giá thuê thật.
- Đà Nẵng ít tin, không có bài đăng, chưa có dữ liệu ở ghép nên máy sẽ nói "chưa đủ dữ liệu".
- Studio, căn hộ mini Đà Nẵng chỉ có 36 tin nhóm tự gom từ Facebook, 34 tin không ghi diện tích. Web chỉ đưa một khoảng giá chung 4,1–6,0 triệu, không tính theo quận hay diện tích. Kiểm tra bằng cách bỏ ra từng tin: lệch trung bình 1,04 triệu, khoảng giá chứa đúng 61%. Đã thử cho vào Ridge nhưng lệch hơn (1,26 triệu).
- Cùng một tin, LLM có thể trả lời hơi khác giữa các lần.
- Bài viết hoa mỹ ("đẹp", "view") có thể đẩy giá đoán lên một chút.
- Còn 576 tin Hà Nội không rõ quận cũ.
- Ở ghép trong căn hộ, chung cư có rất ít dữ liệu (26 tin). Loại này đắt hơn hẳn ghép phòng trọ, nên khi giá cao hơn nhiều web chỉ nhắc là có thể khác loại rồi hỏi lại.
- Quận web tự đoán ở mức chưa chắc chỉ đúng khoảng 2/3 số lần, nên luôn kèm câu hỏi lại.

## Cài đặt trên máy mới

```
git clone https://github.com/dangtai-0510/Do-an-co-so-hk2_2026-2027.git
cd Do-an-co-so-hk2_2026-2027
pip install -r requirements.txt
```

Dữ liệu không có trong repo. Cần các file sau, đều bỏ vào thư mục `data` cạnh file README này:

- **`tin_2025_2026.csv` và `tin_cham_llm.csv`:** hỏi bạn cùng nhóm để lấy. Notebook 2 cần cả hai, web chỉ cần file đầu.
- **`studio_da_nang.csv`:** cũng hỏi bạn cùng nhóm. Thiếu file này thì web vẫn chạy, chỉ báo "chưa đủ dữ liệu" với studio Đà Nẵng.
- **Dữ liệu cũ, chỉ cho notebook 1:** tải 3 file `hn.csv`, `hcm.csv`, `dn.csv` ở https://github.com/vanviethieuanh/dataset (thư mục `house-rent/csv`). File `hcm.csv` phải có 9.733 tin thì kết quả mới khớp.

Mỗi người tự tạo key ở https://console.groq.com/keys rồi gõ trong cmd `setx GROQ_API_KEY "key-cua-ban"`, đóng cmd và Jupyter rồi mở lại.

### Chạy web thử

```
cd api
python huan_luyen.py
python -m uvicorn main:app --reload
```

**Chỉ làm giao diện thì không cần dữ liệu và không cần chạy `huan_luyen.py`:** xin bạn cùng nhóm file `mo_hinh.joblib` bỏ vào `api`, `studio_da_nang.csv` bỏ vào `data`, rồi chạy dòng `uvicorn` ở trên. Trang React chạy ở http://localhost:5173 sẽ gọi được backend.

`huan_luyen.py` mất khoảng 2–4 phút, chỉ chạy lại khi đổi dữ liệu hoặc đổi code mô hình. Mở http://127.0.0.1:8000 để dán tin thử, hoặc http://127.0.0.1:8000/docs để xem tài liệu API. Không có key Groq thì trang vẫn chạy, chỉ là không có LLM đọc tin.

| Đường dẫn | Gửi | Nhận |
|---|---|---|
| `POST /kiem-tra` | `{"noi_dung": "tin đăng", "thanh_pho": "Hà Nội"}`, thành phố bỏ trống được | Thông tin đọc được, khoảng giá, nhận xét, câu hỏi lại |
| `POST /tinh-lai` | Thông tin phòng đã sửa | Như trên, không gọi LLM |
| `GET /quan` | | Danh sách quận của ba thành phố |

## Cấu trúc thư mục

```
data/              dữ liệu, không đẩy lên GitHub
notebooks/
  1_...            tin cũ, làm quen dữ liệu
  2_...            tin mới, khoảng giá, hỏi lại, chấm LLM
api/
  dinh_gia.py      mô hình, khoảng giá, nhận xét, câu hỏi lại
  doc_quan.py      đoán quận từ tên đường, lọc tin ghi nhầm thành phố
  doc_tin.py       đọc tin: ghép LLM, mô hình đoán quận và luật
  thu_nhieu_tin.py đọc nhiều tin một lần từ một file trong data, hết lượt Groq thì chạy lại sau là đọc tiếp
  huan_luyen.py    học mô hình rồi lưu lại
  main.py          backend FastAPI
  thu.html         trang thử
frontend/          React, Quỳnh đang làm
```

## Quy ước làm việc chung

- Chạy `git pull` trước khi bắt đầu.
- Không đẩy lên GitHub: key, mật khẩu, dữ liệu.
- Làm xong việc nào thì cập nhật bảng Tiến độ.

## Nguồn dữ liệu

**Tin mới 2025–2026** (file `data/tin_2025_2026.csv`, không có trên GitHub, hỏi trong nhóm để lấy):

- Hà Nội: [Trọ Giá](https://github.com/phamduong0107/hanoi_hostel_predict_pricing_ml)
- TP.HCM: [IE313 Rental Market Analytics](https://github.com/khongphainoob/IE313-RENTAL_MARKET_ANALYTICS)
- Đà Nẵng: [rental-backend](https://github.com/nguyenthikieumydmxtk-del/rental-backend)

Ba kho này chưa ghi giấy phép. Nhóm chỉ dùng cho học tập, ghi rõ nguồn và không đăng lại dữ liệu.

**Tin cũ 2015–2022:** Vietnam House Rent Dataset, tác giả vanviethieuanh: [Kaggle](https://www.kaggle.com/datasets/vanviethieuanh/vietnam-house-rent-dataset), [GitHub](https://github.com/vanviethieuanh/dataset). Trang Kaggle ghi giấy phép CC0 (Public Domain). Bản trên GitHub không có file giấy phép, tác giả ghi dữ liệu được lấy từ các trang web và dùng cho mục đích học tập (xem ngày 29/12/2026).
