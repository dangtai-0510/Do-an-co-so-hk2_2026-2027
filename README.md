# Ước lượng giá và tư vấn thuê phòng trọ

**Đề tài (dự kiến, chờ thầy duyệt):** Xây dựng ứng dụng Web ước lượng giá và tư vấn thuê phòng trọ sử dụng học máy và mô hình ngôn ngữ lớn.

**Tiến độ (28/12/2026):** xong phần dữ liệu và mô hình đoán giá. Phần LLM và web chưa làm.

## Ý tưởng

Sinh viên đi thuê trọ thường không biết một phòng giá như vậy là đắt hay rẻ. Ứng dụng cho dán tin đăng vào, rồi trả lời:

> "Phòng trọ khép kín 20m² Cầu Giấy, có điều hòa, 3,8 triệu"
>
> Giá thường thấy: 2,0–3,0 triệu. Tin này **đắt hơn thường thấy**.

Ví dụ trên dùng mặt bằng giá tháng 8/2022, chưa điều chỉnh về hiện tại.

```mermaid
flowchart LR
    A[Tin đăng dán vào] --> B[LLM đọc: diện tích, quận, tiện nghi]
    B --> C[Học máy đoán khoảng giá]
    C --> D[So với giá đăng]
    D --> E[LLM giải thích bằng lời]
```

LLM chỉ đọc tin và viết lời giải thích. Giá do học máy tính, để LLM không tự bịa số.

## Tiến độ

| Việc | Trạng thái | Người làm |
|---|---|---|
| Làm sạch dữ liệu, xem giá theo quận | Xong, notebook 1 | |
| So sánh mô hình đoán giá | Xong, notebook 1 | |
| Thu khoảng 90 tin mới để điều chỉnh giá | Chưa làm | |
| LLM đọc tin đăng, đo độ đúng | Chưa làm | |
| API | Chưa làm | |
| Web: kiểm tra giá, tìm phòng, biểu đồ theo quận | Chưa làm | |
| Báo cáo, slide | Chưa làm | |

## Kết quả đoán giá

Đo trên 2.665 tin để riêng, máy chưa từng thấy:

| Cách đoán | Lệch trung bình | Đoán lệch không quá 20% |
|---|---|---|
| Lấy giá giữa của quận | 0,95 triệu | 41% |
| **Học máy (Ridge)** | **0,64 triệu** | **58%** |

Đã thử thêm Random Forest và Gradient Boosting, kết quả gần như bằng nhau. Chọn Ridge vì đơn giản nhất và giải thích được từng yếu tố làm giá tăng hay giảm.

### Hạn chế

- Tin đăng từ 2015 đến 8/2022, giá đã cũ.
- Là giá đăng, không phải giá thuê thật.
- Phòng trên 6 triệu bị đoán thấp hơn khoảng 2 triệu.
- Đà Nẵng chỉ có 768 tin.

## Cài đặt trên máy mới

```
git clone https://github.com/dangtai-0510/Do-an-co-so-hk2_2026-2027.git
cd Do-an-co-so-hk2_2026-2027
pip install -r requirements.txt
```

Dữ liệu không có trong repo. Tải 3 file `hn.csv`, `hcm.csv`, `dn.csv` ở https://github.com/vanviethieuanh/dataset (thư mục `house-rent/csv`), tạo thư mục `data` cạnh file README này rồi bỏ vào. File `hcm.csv` phải có 9.733 tin thì kết quả mới khớp.

Sau đó mở `notebooks/1_du_lieu_va_du_doan_gia.ipynb` và chọn Run All.

## Cấu trúc thư mục

```
data/        3 file csv, không đẩy lên GitHub
notebooks/   thí nghiệm, dùng cho báo cáo
api/         sẽ làm
frontend/    sẽ làm
```

## Quy ước làm việc chung

- Chạy `git pull` trước khi bắt đầu.
- Không đẩy lên GitHub: key, mật khẩu, dữ liệu.
- Làm xong việc nào thì cập nhật bảng Tiến độ.

## Nguồn dữ liệu

Vietnam House Rent Dataset, tác giả vanviethieuanh: [Kaggle](https://www.kaggle.com/datasets/vanviethieuanh/vietnam-house-rent-dataset), [GitHub](https://github.com/vanviethieuanh/dataset). Giấy phép chưa rõ, chỉ dùng cho học tập.
