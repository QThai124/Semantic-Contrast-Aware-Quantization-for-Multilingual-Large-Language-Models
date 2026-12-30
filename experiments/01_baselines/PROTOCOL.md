# Giao thức W2B: baseline mạnh ở W2

Chốt ngày 27/12/2026, trước khi có bất kỳ kết quả nào trên Qwen3-4B và Mistral-7B.

## Câu hỏi

Ở W2, JointAcc trung bình 6 mã nhãn của GPTQ trong V6 rơi từ 75,2% xuống 31,4% (Qwen) và từ 62,4% xuống 44,8% (Mistral). **Phần mất này do W2 thật sự khó, hay do GPTQ dùng lưới min/max quá yếu?**

## 12 lượt

2 mô hình (Qwen3-4B, Mistral-7B đã huấn luyện NLI) × 2 tập hiệu chuẩn (2609, 2621) × 3 nhánh:

| Nhánh | Khác gì | Tham số |
|---|---|---|
| `GPTQ-clip` | GPTQ của V6, **chỉ đổi một thứ**: lưới được cắt theo sai số mũ 2,4 | tỷ lệ cắt 1,00 đến 0,21 |
| `GPTAQ-R` | Bù lệch đầu vào của từng lớp, lưới tính lại theo nhóm, nén tuần tự trong khối | α = 0,25 (mặc định trong mã chính thức) |
| `LoaQ-R` | Thêm bù lệch qua đường tắt ở `o_proj`, `down_proj`, chuẩn hóa theo RMS từng token | α = 0,4, β = 0,15 (giá trị trong bài báo) |

- Tham số lấy từ nguồn gốc, **không dò trên dữ liệu của nhóm**. Hậu tố **-R** nghĩa là nhóm viết lại, không phải mã của tác giả.
- `LoaQ-R` theo Thuật toán 1 của [LoaQ](https://arxiv.org/html/2509.06297v2). Hai chỗ khác bài gốc: nhóm 128 có cắt lưới thay cho lưới theo kênh, và không đổi thứ tự cột. Cả hai để so công bằng với các nhánh còn lại.
- `GPTAQ-R` theo [mã chính thức](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ).
- Giữ nguyên từ V6: mô hình, prompt hiệu chuẩn (128 tiền đề, 768 prompt), dev (400 tiền đề), damping 1%, nhóm 128, cách chấm.
- BF16, GPTQ và ACBQ-R **không chạy lại**: dùng logits V6 trong thư mục `v6/`. Trước 12 lượt, máy chấm lại BF16 với mã 012 để chắc là số cũ và mới so được với nhau. Nếu dưới 99,5% đáp án trùng, chương trình dừng.
- Chưa có Qronos. Chỉ thêm nếu kết quả cho thấy W2 còn chỗ để cải thiện.

## Chỉ số và luật quyết định

Chỉ số chính là JointAcc trung bình 6 mã nhãn và 2 tập hiệu chuẩn.

**Phần lấy lại = (nhánh − GPTQ V6) / (BF16 − GPTQ V6)**, tính riêng cho từng mô hình. Mỗi mô hình lấy nhánh tốt nhất trong ba nhánh mới.

| Kết quả | Kết luận |
|---|---|
| Lấy lại ≥ 50% ở **cả hai** mô hình | `BASELINE_WAS_WEAK`: dừng làm phương pháp W2 trên nền GPTQ cũ, chuyển sang bài phân tích độ tin cậy |
| Còn lại | `HEADROOM_REMAINS`: W2 còn chỗ cho phương pháp mới, thêm Qronos rồi mới thiết kế |

Khoảng tin cậy 95% dùng bootstrap theo tiền đề, 20.000 lần, gộp cả hai seed. Nếu khoảng này chứa 50% thì ghi "sát ranh giới". Khoảng tin cậy không tính đến việc chỉ có 2 tập hiệu chuẩn và việc chọn nhánh tốt nhất trong ba.

## Đo phụ

- Hiệu từng cặp nhánh, mã 012 riêng, từng seed, từng ngôn ngữ.
- KL ba đáp án và JointAcc trên **chính tập hiệu chuẩn** so với dev (`calibration.csv`). Trên Qwen3-0.6B, bù lỗi mạnh khớp quá mức vào tập hiệu chuẩn. Bảng này cho biết điều đó có lặp lại trên mô hình NLI không.

## Giới hạn

- Dev của V6 đã mở, nên đây là phép sàng lọc, không phải bằng chứng xác nhận.
- Trọng số được giải lượng tử về BF16 khi chấm. Chưa đo kernel INT2.
- Không dùng tập confirm nào.
