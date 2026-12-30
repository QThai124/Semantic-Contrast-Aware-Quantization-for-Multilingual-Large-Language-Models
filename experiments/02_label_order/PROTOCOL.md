# Giao thức W2C: mã nhãn của tập hiệu chuẩn có gây ra lỗi ở W2 không?

Chốt ngày 27/12/2026, trước khi có kết quả nào của 4 lượt này.

## Câu hỏi

Ở W2B, LoaQ-R trên Mistral-7B giữ tốt mã nhãn 012 (69,8% so với BF16 73,3%) nhưng rơi mạnh ở mã 210 (29,7% so với 65,1%). Có hai cách giải thích:

- **H1:** tập hiệu chuẩn chỉ có mã 012, nên mô hình nén chỉ giữ được mã đó.
- **H2:** mô hình gốc chỉ được huấn luyện với mã 012, nên nó vốn dựa vào lối tắt "A = entailment", và nén W2 làm lối tắt đó nặng thêm.

## 4 lượt

Mistral-7B, LoaQ-R (α = 0,4; β = 0,15; lưới cắt), W2, nhóm 128, tập hiệu chuẩn 2609 và 2621.

| Nhánh | Mã trong prompt hiệu chuẩn |
|---|---|
| `K210` | Chỉ mã 210 (A = contradiction, C = entailment) |
| `CYC` | 012, 120, 201 chia đều theo tiền đề: 43, 43, 42 |

- `K012` (mã 012) lấy từ logits W2B, BF16 lấy từ V6. **Không chạy lại.**
- Các prompt hiệu chuẩn giữ nguyên câu, thứ tự, số lượng và độ dài. Chỉ bảng mã đổi: 4 token mỗi prompt với mã 210. `make_cal.py` dựng lại được các tệp này và so từng token.
- Bộ lượng tử hóa trùng SHA-256 với W2B.
- Trước 4 lượt, máy chấm lại BF16 ở mã 012 và 210. Dưới 99,5% đáp án trùng V6 thì dừng.

## Luật quyết định

JointAcc (%), trung bình hai tập hiệu chuẩn.

**Phép 1**, `K210` chấm ở mã 210:

| Kết quả | Kết luận |
|---|---|
| Từ 47,4 (lấy lại ít nhất nửa phần mất) | `MAIN_CAUSE`: tập hiệu chuẩn là nguyên nhân chính |
| Từ 38,6 đến dưới 47,4 | `PARTIAL`: chỉ một phần, không lấy làm luận điểm chính |
| Dưới 38,6 | `REJECTED`: bác bỏ H1 |

**Phép 2**, `CYC`: đạt nếu trung bình hai mã chưa thấy 102 và 210 từ 45,0 trở lên (hiện 32,2), **và** mã 012 giảm không quá 3 điểm so với `K012`. Mã 021 cũng chưa thấy nhưng có A = entailment nên chỉ báo cáo riêng.

Khoảng tin cậy 95% dùng bootstrap theo tiền đề, 20.000 lần. Khoảng này chứa ngưỡng thì ghi "sát ranh giới". Nó không tính đến việc chỉ có 2 tập hiệu chuẩn.

## Giới hạn

- Giả thuyết nảy sinh sau khi xem dev V6, và phép thử dùng lại dev đó. Đây là sàng lọc, không phải xác nhận.
- Một mô hình, một phương pháp, một bài toán.
- Phép 1 đạt vẫn không loại được H2 hoàn toàn: hai nguyên nhân có thể cùng tồn tại.
