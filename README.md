# Đồ án cơ sở

Xây dựng ứng dụng Web thu thập và phân tích góp ý của sinh viên sử dụng học máy và mô hình ngôn ngữ lớn.

| File | Nội dung |
|---|---|
| `1_du_lieu_va_thuat_toan.ipynb` | Dữ liệu, so sánh thuật toán, overfitting |
| `2_cai_tien_va_danh_gia.ipynb` | Cải tiến, đánh giá trên tập test, hạn chế |
| `3_he_thong_lai.ipynb` | Thí nghiệm kết hợp học máy và LLM (chưa có kết quả) |
| `demo_giao_dien/index.html` | Demo giao diện, phân loại bằng từ khóa, chưa nối mô hình |
| `*.parquet` | Dữ liệu UIT-VSFC: train, validation, test |

## Cách chạy

```
pip install -r requirements.txt
```

Mở từng notebook và chạy từ trên xuống. Notebook 3 sẽ hỏi API key Groq khi chạy, không ghi key vào file nào.

## Dữ liệu

UIT-VSFC: Kiet Van Nguyen và cộng sự, KSE 2018. Tải tại https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback
