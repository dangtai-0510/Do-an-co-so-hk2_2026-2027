# Đồ án cơ sở

Xây dựng ứng dụng Web thu thập và phân tích góp ý của sinh viên sử dụng học máy và mô hình ngôn ngữ lớn.

| File | Nội dung |
|---|---|
| `notebooks/1_du_lieu_va_thuat_toan.ipynb` | Dữ liệu, so sánh thuật toán, overfitting |
| `notebooks/2_cai_tien_va_danh_gia.ipynb` | Cải tiến, đánh giá trên tập test, hạn chế |
| `notebooks/3_he_thong_lai.ipynb` | Thí nghiệm kết hợp học máy và LLM, so sánh 5 hệ thống |
| `api/` | API phân tích góp ý: học máy trước, LLM cho ý không chắc |
| `demo_giao_dien/index.html` | Demo giao diện, phân loại bằng từ khóa, chưa nối mô hình |

## Kết quả chính

| Hệ thống (600 câu test) | Gửi LLM | Đúng cả hai nhãn |
|---|---|---|
| Chỉ học máy | 0% | 76,7% |
| Chỉ LLM | 100% | 77,0% |
| **Lai: LLM chỉ xử lý câu học máy không chắc** | **26,5%** | **80,2%** |

## Cách chạy

```
pip install -r requirements.txt
```

Tải dữ liệu theo mục bên dưới, rồi mở từng file trong `notebooks` và chạy từ trên xuống. Notebook 3 sẽ hỏi API key Groq khi chạy, không ghi key vào file nào.

## Chạy API

```
cd api
python huan_luyen.py
uvicorn main:app --reload
```

Lệnh huấn luyện chỉ cần chạy một lần. Mở http://127.0.0.1:8000 để thử, http://127.0.0.1:8000/docs để xem tài liệu API. Key Groq đọc từ biến môi trường `GROQ_API_KEY`. Không có key thì API vẫn chạy, các ý không chắc được đánh dấu cần người xem lại.

## Dữ liệu

Dữ liệu không có trong repo. Tải 3 file `.parquet` (train, validation, test) từ [nhánh parquet trên Hugging Face](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback/tree/refs%2Fconvert%2Fparquet) và đặt ở thư mục gốc của repo, cạnh file README này. Tên file là gì cũng được.

Nguồn: UIT-VSFC, Kiet Van Nguyen và cộng sự, KSE 2018.
