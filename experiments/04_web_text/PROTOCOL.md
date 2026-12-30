# Giao thức W2E: văn bản thường và nhãn mới

Chốt ngày 28/12/2026, sau W2D và trước khi có kết quả nào của 16 lượt này.

**Thứ tự.** 8 lượt K012 và CYC chạy trước vì không cần văn bản C4, 8 lượt TEXT chạy sau. Thứ tự này đổi trước khi chạy, ngưỡng và luật giữ nguyên. `lock.json` ghi SHA-256 của mã nguồn và `protocol.json` ngay từ lượt đầu, nên sửa ngưỡng sau khi thấy 8 lượt đầu thì gói từ chối chạy tiếp.

## Hai câu hỏi

W2C và W2D cho thấy: ở W2, hiệu chuẩn bằng prompt chỉ có một bảng mã (K012) làm mô hình nén hỏng khi bảng mã đổi, và ba mã xoay vòng (CYC) sửa được phần lớn.

1. **Văn bản thường có tránh được lỗi đó không?** PTQ thường hiệu chuẩn bằng C4 hoặc WikiText, không có bảng mã nào.
2. **CYC còn mất bao nhiêu khi nhãn là ký hiệu chưa từng thấy?** Câu trả lời cho biết còn chỗ cho phương pháp nén mới hay không.

## 16 lượt

W2, nhóm 128, seed 2609 và 2621, Mistral-7B và Qwen3-4B.

| Hiệu chuẩn | Phương pháp | Số lượt | Chấm trên |
|---|---|---|---|
| Văn bản C4 (TEXT) | GPTAQ-R, LoaQ-R | 8 | 6 mã A/B/C, chỉ dẫn tiếng Việt, 6 mã của nhãn mới |
| Một mã (K012) | LoaQ-R | 4 | 6 mã của nhãn mới |
| Ba mã (CYC) | LoaQ-R | 4 | 6 mã của nhãn mới |

K012 và CYC đã có điểm trên A/B/C, nhưng trọng số nén không được lưu, nên phải nén lại để chấm nhãn mới. Các lượt này chấm lại mã 012 và 210. Dưới 99,5% đáp án trùng logits cũ thì dừng. BF16 cũng vậy.

**Văn bản.** Hai tệp validation của C4 (ODC-BY), khóa theo phiên bản, dung lượng và SHA-256 trong `protocol.json`. Mỗi prompt hiệu chuẩn cũ được thay bằng một đoạn C4 **cùng ngôn ngữ, cùng thứ tự và cùng số token**. Mỗi đoạn lấy từ một tài liệu riêng dài ít nhất 3.000 ký tự. Hai seed không dùng chung tài liệu, hai mô hình dùng cùng tài liệu.

**Nhãn mới.** X/Y/Z thay cho A/B/C, câu tiền đề và giả thuyết giữ nguyên từng token. Bộ dựng prompt phải tái tạo đúng toàn bộ prompt A/B/C cũ, nếu không thì dừng.

**BF16 phải đọc được nhãn mới.** Trước 16 lượt, máy chấm BF16 trên 6 mã X/Y/Z. Cần JointAcc trung bình từ 50% ở **cả hai** mô hình. Không đạt thì thử 1/2/3 với cùng ngưỡng. Vẫn không đạt thì dừng trước khi nén và báo lại. Việc chọn chỉ dựa trên BF16, không dựa trên mô hình nén.

## Luật quyết định

JointAcc (%), trung bình 6 mã và 2 seed.

**Câu 1.** Lấy phương pháp tốt nhất khi hiệu chuẩn bằng TEXT. Đủ tốt nếu kém kết quả tốt nhất của CYC không quá 2 điểm:

| Mô hình | CYC tốt nhất | TEXT cần đạt |
|---|---|---|
| Mistral | 58,6 | 56,6 |
| Qwen | 70,9 | 68,9 |

**Câu 2.** Phần còn cách BF16 trên nhãn mới. Trên A/B/C, LoaQ-R với CYC còn cách BF16 3,8 điểm (Mistral) và 4,3 điểm (Qwen).

| Mô hình | Giữ tốt: CYC mất tối đa (thêm 3) | Còn chỗ: mọi cách đều mất ít nhất (thêm 5) |
|---|---|---|
| Mistral | 6,8 | 8,8 |
| Qwen | 7,3 | 9,3 |

"Mọi cách" gồm CYC với LoaQ-R và TEXT với phương pháp tốt nhất. Nếu văn bản thường đã xử lý được nhãn mới thì không tính là còn chỗ.

| Câu 1 | Câu 2 | Kết luận |
|---|---|---|
| TEXT đủ ở cả hai mô hình | bất kỳ | `NARROW_FINDING`: phát hiện hẹp lại, chưa nên viết bài theo hướng này |
| TEXT không đủ ở cả hai | CYC giữ tốt ở cả hai | `FINDING_PAPER`: bài phát hiện kèm cách hiệu chuẩn, không cần bộ lượng tử hóa mới |
| TEXT không đủ ở cả hai | Còn chỗ ở cả hai | `BOTH_GOALS`: có chỗ cho phương pháp mới, làm cả hai mục tiêu |
| Mọi trường hợp khác | | `UNCLEAR`: báo từng phần, không tự kết luận |

Khoảng tin cậy 95% dùng bootstrap theo tiền đề, 20.000 lần. Khoảng này chứa ngưỡng thì ghi "sát ranh giới". Nó không tính đến việc chỉ có 2 tập hiệu chuẩn, trong khi ở W2D hai seed từng lệch nhau tới vài điểm.

## Giới hạn

- Dev V6 đã mở. Đây là sàng lọc, không phải xác nhận.
- TEXT dùng khoảng 80–110 nghìn token với đoạn ngắn, bằng đúng các tập kia. Cách làm thông dụng hơn là 128 đoạn dài 2.048 token, và chưa được thử ở đây.
- Nhãn mới chỉ đổi ký hiệu. Câu chỉ dẫn, bài toán và mô hình gốc giữ nguyên, và cả hai mô hình gốc chỉ được huấn luyện với mã 012.
