# Giao thức W2D: hiện tượng mã nhãn có chung cho nhiều phương pháp và mô hình không?

Chốt ngày 27/12/2026, sau W2C và trước khi có kết quả nào của 10 lượt này.

## Câu hỏi

W2C cho thấy với LoaQ-R trên Mistral-7B, hiệu chuẩn chỉ bằng mã 012 là nguyên nhân chính làm mô hình W2 hỏng khi đổi bảng mã. Chia đều ba mã 012/120/201 (CYC) sửa được phần lớn. **Điều đó có lặp lại với phương pháp khác và mô hình khác không?**

## 10 lượt

Tất cả hiệu chuẩn bằng CYC, W2, nhóm 128, seed 2609 và 2621. So với logits đã có khi hiệu chuẩn chỉ bằng mã 012 (K012).

| Ô | Vai trò |
|---|---|
| Mistral, GPTAQ-R | Phép so chính về **phương pháp**: cùng mô hình, đổi phương pháp |
| Qwen, LoaQ-R | Phép so chính về **mô hình**: cùng phương pháp, đổi mô hình |
| Qwen, GPTAQ-R và Qwen, GPTQ | Kiểm tra chéo |
| Mistral, GPTQ | Đối chứng, không tính vào kết luận |

- GPTQ là bản V6 (lưới min/max). Tham số GPTAQ-R và LoaQ-R giữ như W2B. Các tệp lượng tử hóa trùng SHA-256 với W2B và W2C.
- Tập CYC của Mistral trùng từng byte với W2C. Tập CYC của Qwen dựng theo đúng quy tắc đó. Câu, thứ tự, số lượng và độ dài prompt giữ nguyên.
- Kiểm tra trước khi chạy: BF16 của cả hai mô hình phải khớp V6 (dưới 99,5% đáp án trùng thì dừng). Chạy lại một lượt GPTQ cũ (Qwen, 2609, mã 012) để biết mã này có cho đúng logits V6 không. Nếu không trùng, các ô GPTQ phải đọc thận trọng.

## Đại lượng chính

Chữ A vẫn nghĩa là entailment ở mã 012 và 021, và đổi nghĩa ở bốn mã 102, 120, 201, 210.

- **Phần mất do mã** = (mất ở bốn mã) − (mất ở 012 và 021), so với BF16, khi hiệu chuẩn bằng K012. Đây là phần mà đổi mã hiệu chuẩn có thể sửa. Phần mất chung ở mọi mã thì không.
- **Mức tăng** = JointAcc trung bình bốn mã với CYC trừ đi với K012.

| Ô | Phần mất do mã | Cần tăng ít nhất (một nửa) |
|---|---|---|
| Mistral, GPTAQ-R | 12,6 | 6,3 |
| Qwen, LoaQ-R | 6,2 | 3,1 |
| Qwen, GPTAQ-R | 4,1 | 2,0 |
| Qwen, GPTQ | 10,5 | 5,2 |
| Mistral, GPTQ | 1,8, khoảng tin cậy chứa 0 | Đối chứng |

## Luật quyết định

Một ô **lặp lại** khi đủ cả bốn điều: tăng đạt ngưỡng trên; khoảng tin cậy 95% của mức tăng nằm trên 0; cả hai seed cùng tăng; mã 012 giảm không quá 3 điểm.

| Kết quả | Kết luận |
|---|---|
| Hai phép so chính lặp lại, và ít nhất một ô kiểm tra chéo lặp lại | `GENERAL`: hiện tượng chung |
| Chỉ hai phép so chính lặp lại | `MIXED`: chưa được nói là chung |
| Mistral GPTAQ-R lặp lại, Qwen LoaQ-R không | `MISTRAL_ONLY` |
| Qwen LoaQ-R lặp lại, Mistral GPTAQ-R không | `LOAQ_ONLY` |
| Cả hai không lặp lại | `NARROW`: chỉ là đặc điểm của LoaQ-R trên Mistral |

Ô đối chứng: nếu cách giải thích đúng thì Mistral GPTQ chỉ tăng ít. Nếu nó tăng mạnh, nhiều khả năng CYC giúp hiệu chuẩn tốt hơn nói chung, không riêng gì bảng mã.

Khoảng tin cậy dùng bootstrap theo tiền đề, 20.000 lần. Khoảng này chứa ngưỡng thì ghi "sát ranh giới". Nó không tính đến việc chỉ có 2 tập hiệu chuẩn.

## Giới hạn

- Dev V6 đã mở, và phần mất do mã được đo trên chính dev đó. Đây là sàng lọc, không phải xác nhận.
- CYC chứa đủ mọi cặp chữ–nghĩa, nên mã 102, 210 và 021 chỉ là cách ghép mới. Chưa thử kiểu nhãn khác.
- Cả hai mô hình gốc chỉ được huấn luyện với mã 012.
