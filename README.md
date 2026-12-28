# Đồ án cơ sở

**Đề tài:** Xây dựng ứng dụng Web thu thập và phân tích góp ý của sinh viên sử dụng học máy và mô hình ngôn ngữ lớn.

**Tiến độ (28/12/2026):** phần học máy và API đã xong, phần web chưa bắt đầu.

Mới vào nhóm thì đọc theo thứ tự: [Ý tưởng](#ý-tưởng) → [Tiến độ](#tiến-độ) → [Cài đặt](#cài-đặt-trên-máy-mới).

## Ý tưởng

Cuối kỳ, một khoa có thể nhận hàng trăm góp ý dạng chữ. Đọc hết rất lâu, và khó biết sinh viên đang phàn nàn nhiều nhất về điều gì.

Ứng dụng nhận góp ý, tự phân loại từng ý, gom thành vấn đề có số đếm (ví dụ "Máy chiếu: 12 góp ý"), rồi giảng viên phản hồi lại:

> Sinh viên góp ý → máy phân loại và gom thành vấn đề → giảng viên phản hồi, sửa nhãn nếu sai → máy học lại

Ví dụ phân loại:

> "Thầy dạy dễ hiểu nhưng phòng máy hay hỏng"

| Ý | Cảm xúc | Chủ đề |
|---|---|---|
| Thầy dạy dễ hiểu | Khen | Giảng viên |
| phòng máy hay hỏng | Cần cải thiện | Cơ sở vật chất |

- **Cảm xúc:** Khen, Trung lập, Cần cải thiện (gồm cả chê và đề xuất)
- **Chủ đề:** Giảng viên, Chương trình học, Cơ sở vật chất, Khác

### Điểm chính của đồ án: hệ thống lai

Học máy làm câu dễ, mô hình ngôn ngữ lớn (LLM) chỉ làm câu khó.

```mermaid
flowchart TD
    A[Góp ý] --> B{Gõ linh tinh?}
    B -- Có --> C[Nhắc viết lại]
    B -- Không --> D[Tách thành từng ý]
    D --> E[Học máy đoán nhãn và độ chắc chắn]
    E -- "Chắc từ 70%" --> F[Nhận kết quả]
    E -- "Không chắc, hoặc thuộc nhóm Khác" --> G[Hỏi LLM]
    G -- Không liên quan tới việc học --> H[Loại khỏi thống kê]
    G -- LLM và học máy giống nhau --> F
    G -- Khác nhau --> I[Lấy nhãn của LLM, đánh dấu cần xem lại]
```

## Tiến độ

### Đã xong

| Việc | Ở đâu | Kết quả |
|---|---|---|
| Tìm hiểu dữ liệu, so sánh thuật toán | `notebooks/1_...` | Chọn TF-IDF + Logistic Regression |
| Cải tiến mô hình, giảm overfitting | `notebooks/2_...` | Hiểu được câu không dấu, teencode phổ biến |
| Thử kết hợp học máy và LLM | `notebooks/3_...` | Hệ thống lai tốt hơn dùng riêng từng loại |
| API phân tích góp ý | `api/` | Chạy được với mô hình thật và Groq |
| Lọc câu gõ linh tinh, câu lạc đề | `api/` | Loại 20/20 câu lạc đề, 0/60 góp ý thật bị loại nhầm |
| Thử cho mô hình tự học từ câu được sửa | `notebooks/4_...` | Máy tự chọn câu cần sửa thì đỡ khoảng 60% công gán nhãn |
| Gom góp ý thành vấn đề | `notebooks/4_...`, `api/van_de.py` | Từ khóa: xếp đúng 82%, tìm được 67%. Phần dùng LLM chưa chạy thật, chưa nối vào API |
| Demo giao diện | `demo_giao_dien/` | Chỉ để xem ý tưởng, chạy bằng từ khóa, chưa nối mô hình |

### Chưa làm

| Việc | Công nghệ | Người làm |
|---|---|---|
| Cơ sở dữ liệu, đăng nhập, gửi góp ý | NestJS, MySQL | |
| Màn sinh viên: chọn môn, gửi góp ý | React | |
| Màn giảng viên: biểu đồ, lọc, đọc góp ý, sửa nhãn | React | |
| Trang quản trị: môn học, tài khoản | React, NestJS | |
| Chạy phần LLM ở notebook 4, mục 4.6 | Groq | |
| Nối phần gom vấn đề vào API | FastAPI | |
| Giảng viên phản hồi từng vấn đề, sinh viên xem được | NestJS, React | |
| Học lại từ câu đã sửa, có chốt kiểm tra trước khi thay mô hình | FastAPI, MySQL | |
| Thu 40–50 góp ý thật để kiểm tra mô hình | Google Form | |
| Báo cáo, slide | | |

## Kết quả thí nghiệm

Đo trên 600 câu lấy ngẫu nhiên từ tập test. "Đúng" nghĩa là đúng cả cảm xúc và chủ đề.

| Hệ thống | Số câu gửi LLM | Đúng cả hai nhãn |
|---|---|---|
| Chỉ học máy | 0% | 76,7% |
| Chỉ LLM | 100% | 77,0% |
| **Hệ thống lai** | **26,5%** | **80,2%** |

Riêng mô hình học máy, trên toàn bộ 3.166 câu test:

| | Cảm xúc | Chủ đề |
|---|---|---|
| Độ chính xác | 89% | 83% |
| F1 macro (trung bình các nhãn) | 75,2% | 73,8% |

### Vì sao chọn như vậy

- **Logistic Regression thay vì SVM:** SVM nhỉnh hơn 0,4–1,3 điểm F1, nhưng Logistic Regression cho sẵn độ chắc chắn. Nhờ đó hệ thống biết câu nào cần hỏi LLM.
- **Không gửi mọi câu cho LLM:** tốn hơn mà kết quả kém hệ thống lai.
- **Ngưỡng 70%:** mức thấp nhất mà cả hai nhãn đều đúng trên 90%, tính trên những câu máy tự làm.

### Hạn chế

- Nhãn Trung lập và Khác còn yếu, vì có ít câu mẫu.
- Vẫn còn overfitting một phần: F1 trên câu đã học cao hơn câu mới khoảng 15 điểm.
- Dữ liệu từ một trường khác, thu trong 2013–2016. Chưa kiểm tra trên góp ý của sinh viên Phenikaa.
- Chưa xử lý được mỉa mai và phủ định hai lần.
- Phần gom vấn đề mới chấm trên 135 câu, đáp án do AI gán, chưa có người kiểm tra.
- Phần tự học mới là mô phỏng, giả định người sửa luôn đúng. Khi mô hình đã có nhiều dữ liệu thì tăng rất ít.
- Bộ lọc câu lạc đề mới thử trên mẫu nhỏ, trong đó 20 câu lạc đề là tự soạn.

## Cài đặt trên máy mới

Cần Python, Git và một tài khoản Groq (miễn phí).

**1. Tải code và cài thư viện**

```
git clone https://github.com/dangtai-0510/Do-an-co-so-hk2_2026-2027.git
cd Do-an-co-so-hk2_2026-2027
pip install -r requirements.txt
```

**2. Tải dữ liệu**

Dữ liệu không có trong repo. Tải 3 file `.parquet` (train, validation, test) từ [nhánh parquet trên Hugging Face](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback/tree/refs%2Fconvert%2Fparquet), đặt cạnh file README này. Tên file là gì cũng được.

**3. Lưu key Groq**

Mỗi người tự tạo key ở https://console.groq.com/keys, rồi gõ trong cmd:

```
setx GROQ_API_KEY "key-cua-ban"
```

Đóng cmd và mở lại để nhận key. Không có key thì API vẫn chạy, nhưng các câu khó sẽ bị đánh dấu cần xem lại.

**4. Chạy API**

```
cd api
python huan_luyen.py
uvicorn main:app --reload
```

`huan_luyen.py` chỉ cần chạy một lần. Mở http://127.0.0.1:8000 để gõ thử, hoặc http://127.0.0.1:8000/docs để xem tài liệu API.

## API trả về gì

Gửi `POST /phan-tich`:

```json
{ "noi_dung": "Thầy dạy dễ hiểu nhưng phòng máy hay hỏng" }
```

Nhận về:

```json
{
  "trang_thai": "da_phan_loai",
  "y": [
    {
      "noi_dung": "Thầy dạy dễ hiểu",
      "cam_xuc": { "nhan": "Khen", "do_chac": 1.0, "nguon": "hoc_may" },
      "chu_de": { "nhan": "Giảng viên", "do_chac": 1.0, "nguon": "hoc_may" },
      "can_xem_lai": false,
      "lien_quan": true
    }
  ]
}
```

Ví dụ trên chỉ ghi ý đầu tiên cho gọn. `nguon` là `hoc_may` hoặc `llm`.

| `trang_thai` | Nghĩa là | Web nên làm gì |
|---|---|---|
| `da_phan_loai` | Phân loại xong | Lưu và đưa vào thống kê |
| `can_xem_lai` | Có ý máy chưa chắc | Lưu, đánh dấu để giảng viên xem |
| `khong_lien_quan` | Không dính tới việc học | Nhắc sinh viên, không tính vào thống kê |
| `nhac_viet_lai` | Gõ linh tinh | Nhắc sinh viên viết lại |

Một góp ý có thể lẫn ý lạc đề, nên khi thống kê hãy bỏ các ý có `lien_quan` là `false`.

## Kế hoạch phần web

```
React (giao diện)  →  NestJS (đăng nhập, MySQL)  →  FastAPI (thư mục api, đã có)
```

React không gọi thẳng FastAPI. NestJS đứng giữa để kiểm tra đăng nhập và lưu dữ liệu.

**Giữ ẩn danh:** lưu riêng "ai đã gửi cho môn nào" và "nội dung góp ý", không có cột nào nối hai bảng, không lưu giờ gửi chính xác. Môn có dưới 5 góp ý thì chưa hiện kết quả cho giảng viên.

## Cấu trúc thư mục

```
notebooks/        thí nghiệm, dùng cho báo cáo, không chạy cùng web
api/
  mo_hinh.py      làm sạch chữ, tách ý, phân loại
  huan_luyen.py   huấn luyện và lưu mô hình
  llm.py          gọi LLM qua Groq
  van_de.py       xếp góp ý vào danh sách vấn đề
  main.py         các đường dẫn API
  thu.html        trang gõ thử
  thu_lac_de.py   đo bộ lọc câu lạc đề
demo_giao_dien/   demo giao diện ban đầu
backend/          NestJS (sẽ làm)
frontend/         React (sẽ làm)
```

## Quy ước làm việc chung

- Chạy `git pull` trước khi bắt đầu.
- Mỗi người sửa trong thư mục phần mình, muốn sửa phần người khác thì báo trước.
- Không đẩy lên GitHub: key, mật khẩu, file `.env`, dữ liệu `.parquet`. File `.gitignore` đã chặn `.env` và dữ liệu, nhưng không chặn được key viết thẳng trong code.
- Đổi mô hình trong notebook thì phải sửa cả `api/mo_hinh.py` rồi chạy lại `python huan_luyen.py`.
- Làm xong việc nào thì cập nhật bảng [Tiến độ](#tiến-độ).

## Nguồn dữ liệu

UIT-VSFC: Kiet Van Nguyen và cộng sự, "UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis", KSE 2018. Giấy phép của bộ dữ liệu chưa rõ, nên chỉ dùng cho học tập và không đăng lại.
