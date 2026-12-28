"""Xếp một ý chê vào các vấn đề cụ thể, theo danh sách lập sẵn cho từng chủ đề. Đánh giá ở notebook 4."""
import re

# chủ đề -> {vấn đề: mẫu từ khóa}. 0 = Giảng viên, 1 = Chương trình học, 2 = Cơ sở vật chất
VAN_DE = {
    0: {
        "Giảng nhanh":
            r"nhanh|chậm (hơn|lại)|không theo kịp|tốc độ",
        "Giảng chậm":
            r"(giảng|nói|dạy|hơi|quá) (khá |hơi |quá )?chậm(?! (hơn|lại))",
        "Nhàm chán, buồn ngủ":
            r"chán|buồn ngủ|không (thu hút|hấp dẫn|lôi cuốn)|nhàm|khô khan|chưa (thu hút|hấp dẫn|lôi cuốn)",
        "Khó hiểu":
            r"khó hiểu|không hiểu|chưa hiểu|truyền đạt|mơ hồ|mập mờ|chung chung|chưa (sâu|rõ|kỹ)|chi tiết hơn|chưa hướng dẫn kỹ|dễ hiểu hơn|rõ (ràng )?hơn|kỹ hơn|phương pháp.*(hiệu quả|chưa|không)|dạy chưa tốt|hiểu không",
        "Nghỉ, đi trễ, đổi giờ":
            r"nghỉ (học|hơi|\'|nhiều)|cho nghỉ|trễ|muộn|đúng giờ|giờ lên lớp|đổi giờ|lên lớp không thường|dạy bù|về sớm",
        "Ít giảng, chỉ đọc slide":
            r"đọc slide|ít giảng|giảng ít|tự mò|không giải thích|không làm gì|chỉ đọc|tự tìm hiểu",
        "Bài tập":
            r"bài tập|bài về nhà",
        "Chấm điểm":
            r"điểm|chấm",
        "Nghiêm khắc, áp lực":
            r"nghiêm khắc|áp lực|khó tính|chép phạt|hơi khó\b|gắt",
        "Thiếu nhiệt tình, ít tương tác":
            r"nhiệt tình|tương tác|tích cực|quan tâm|không trả lời|thân thiện|nhiệt huyết",
        "Ghi bảng, chép nhiều":
            r"\bbảng\b|chép nhiều|ghi chép",
    },
    1: {
        "Lý thuyết và thực hành lệch nhau":
            r"(lý thuyết.*thực hành|thực hành.*lý thuyết).*(trước|sau|song song|thống nhất|kịp|đồng bộ|khớp)|(trước|sau|song song|thống nhất|đồng bộ|khớp|gắn liền|đi đôi).*(lý thuyết.*thực hành|thực hành.*lý thuyết)|lý thuyết nên gắn",
        "Thiếu thực hành, thực tế":
            r"(thêm|tăng|nhiều|tập trung|cần).{0,30}(thực hành|thực tế|thực tiễn)|lý thuyết suông|quá lý thuyết|nặng.{0,10}lý thuyết|(sát|gần|áp dụng).{0,25}(thực tế|thực tiễn)|project|sản phẩm thực tế|ít thực hành",
        "Bài tập":
            r"bài tập|bài làm",
        "Nội dung cũ, cần cập nhật":
            r"cập nhật|lỗi thời|cũ|đổi mới|năm 20",
        "Tài liệu, giáo trình":
            r"tài liệu|giáo trình|moodle|slide",
        "Kiểm tra, thi":
            r"kiểm tra|\bthi\b|đề thi|chấm|điểm",
        "Lịch học":
            r"lịch|thời khóa biểu|buổi sáng|buổi chiều|giờ học|bao giờ",
        "Quá nặng":
            r"quá (nhiều|cao|nặng|dài|tải)|nặng|đòi hỏi",
        "Nội dung chưa rõ, chưa sâu":
            r"mơ hồ|sơ sài|chuyên sâu|đi sâu|rõ ràng|chung chung|lan man",
    },
    2: {
        "Máy chiếu, rèm":
            r"máy chiếu|rèm|màn chiếu|projector",
        "Máy tính, phòng máy":
            r"máy tính|phòng máy|\bpc\b|cấu hình|chuột|bàn phím|phòng (thực hành|lab).*(cũ|hư|hỏng|yếu|máy)|\bram\b|(thiết|thết) bị.*(thực hành|lab)|máy (hư|hỏng|treo|chạy)",
        "Phòng nóng, thiếu quạt":
            r"nóng|quạt|điều hòa|điều hoà|máy lạnh|ngột ngạt",
        "Loa, micro":
            r"\bloa\b|micro|\bmic\b|âm thanh",
        "Phòng chật, thiếu chỗ":
            r"nhỏ|chật|rộng|số lượng (học|sinh)|không đủ chỗ|đông",
        "Vệ sinh":
            r"vệ sinh|bụi|\bbẩn\b|dơ|quét",
        "Mạng":
            r"\bmạng\b(?! máy tính)|wifi|internet",
        "Phần mềm":
            r"phần m[ềê]m|phầm mềm|cài đặt",
    },
}
CHUNG = "Cơ sở vật chất nói chung"


def xep_van_de(cau, chu_de):
    """Trả về tập tên vấn đề, rỗng nếu không khớp vấn đề nào. Một ý có thể thuộc nhiều vấn đề."""
    cau = cau.lower()
    kq = {ten for ten, mau in VAN_DE.get(chu_de, {}).items() if re.search(mau, cau)}
    if "Nội dung cũ, cần cập nhật" in kq:
        kq.discard("Tài liệu, giáo trình")
    if "Lý thuyết và thực hành lệch nhau" in kq:
        kq.discard("Lịch học")
    if chu_de == 2 and not kq and re.search(r"cơ sở|vật chất|thiết bị|phòng|nâng cấp|chất lượng|trang bị", cau):
        kq = {CHUNG}
    return kq
