# Giao thức W2J: kiểm bằng công cụ chính thức

Chốt ngày 28/12/2026, trước khi AutoRound nén bất kỳ mô hình thật nào của nhóm. Trước đó chỉ có hai phép thử: chạy trọn quy trình trên mô hình ngẫu nhiên vài tầng, và đo thời gian, bộ nhớ trên vài tầng đầu của mô hình thật. Phép thử sau không hỏi câu nào nên không thấy kết quả. `lock.json` ghi SHA-256 của mã nguồn và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Sửa lần 1, 28/12/2026

Bản đầu (`NLP-Quantization-W2J-ban-1.zip`, SHA-256 a323149c…) hỏng ở lượt `pubqwen-1009-AutoRound-CYC`, hai lần như nhau: nén xong thì bước chấm báo có điểm số không hữu hạn. Lúc hỏng chưa có câu trả lời nào được lưu hay in ra, nên **câu hỏi, dữ liệu, ngưỡng, luật và dự đoán dưới đây giữ nguyên**.

- Đã kiểm: trọng số nén ra đều hữu hạn. Chấm đúng bản nén đó trong một tiến trình không nạp công cụ thì cả 12.000 câu đều hữu hạn. Khi kiểm, tôi chỉ in "hữu hạn hay không", không in câu trả lời.
- Đã sửa: công cụ nén trong một tiến trình riêng và ghi trọng số ra tệp. Một tiến trình khác, không bao giờ nạp công cụ, đọc tệp đó rồi hỏi. Thêm một phép kiểm: có trọng số nào không hữu hạn thì dừng.

## Câu hỏi

Các phương pháp nén ở W2B–W2I đều do nhóm tự viết lại. Lỗi viết nhầm chữ có thể chỉ là lỗi của mã nhóm. Gói này dùng **AutoRound 0.17.0**, bản phát hành trên PyPI, không sửa dòng nào.

1. Công cụ chính thức có viết nhầm chữ sau khi hiệu chuẩn bằng câu hỏi A/B/C không?
2. Xáo nhãn khi hiệu chuẩn có chữa được không?
3. Cách thường làm (một mã nhãn, chữ A/B/C) kém xáo nhãn bao nhiêu?

## Công cụ và những gì thay đổi

- Công thức mặc định `auto-round`: 200 bước, lô 8, seed 42, tốc độ học 1/200. Cấu hình có sẵn `W2A16`: 2 bit, đối xứng, nhóm 128, không nén `lm_head`. Mã chạy tự kiểm các số này và dừng nếu khác.
- Thay đổi duy nhất là dữ liệu hiệu chuẩn: đủ 768 câu của mỗi tập (mặc định của công cụ là 128 đoạn văn dài 2048 token). Câu ngắn được đệm bên phải và có mặt nạ, nên phần đệm không vào attention và không vào hàm mất mát.
- Tắt `torch.compile` vì máy thiếu trình biên dịch. Theo thông báo của công cụ, việc này chỉ làm chậm khoảng 20%.
- Mã của gói chép trọng số đã nén sang bản gốc rồi hỏi như W2G, và dừng nếu có nhóm nào quá bốn giá trị, có số không hữu hạn, có lớp nào chưa nén, hoặc có phần nào khác bị đổi.
- AutoRound đối xứng, tốn ít bit hơn lưới bất đối xứng của nhóm. Vì vậy **không** so hơn kém giữa AutoRound và LoaQ-R ở đây.

## 18 lượt nén

Qwen3-4B-Instruct-2507 và Mistral-7B-Instruct-v0.3 bản công khai × 3 tập (seed 1009, 1031, 1201) × 3 cách hiệu chuẩn. Ba cách dùng **cùng câu hỏi, cùng số token**, chỉ khác nhãn:

| Tên | Chữ | Mã nhãn |
|---|---|---|
| `K012` | A/B/C | một mã, như thường làm |
| `CYC` | A/B/C | ba mã thay phiên |
| `MULTI` (ý tưởng) | ba chữ A–W ngẫu nhiên mỗi câu | ba mã thay phiên |

`CYC` và `MULTI` là đúng các tệp của W2G, `K012` là đúng các tệp của V4, ghim bằng SHA-256. Chạy `CYC` và `MULTI` trước, `K012` sau.

Việc đầu tiên là chạy bản chưa nén của cả hai mô hình trong môi trường mới. Trùng đáp án W2G dưới 99,5% thì dừng.

## Cách đo, như W2G

200 tiền đề dev V6 đã mở, mỗi tiền đề ba mã, tiếng Anh và tiếng Việt. **Viết nhầm**: token mô hình tự chọn trên toàn bộ từ vựng là một chữ A–W không có trong câu hỏi, tính trên X/Y/Z và 1/2/3. **JointAcc**: tự viết đúng ở cả hai thứ tiếng.

## Luật

**A. Viết nhầm, theo từng mô hình.**
- `AFFECTED`: `CYC` viết nhầm trung bình ≥ 5% và cao hơn `MULTI` ở cả ba tập. `NOT_SEEN`: dưới 5%. Còn lại `UNCLEAR`.
- *Chữa được* khi `MULTI` viết nhầm ≤ 2%, trả lời ngoài ký hiệu cho sẵn không quá BF16 cộng 2 điểm, JointAcc với X/Y/Z và 1/2/3 cao hơn `CYC` ở cả ba tập (chỉ xét khi BF16 ≥ 45), JointAcc A/B/C không kém `CYC` quá 3 điểm (cũng chỉ xét khi BF16 ≥ 45).

**Kết luận chung:** `CONFIRMED` nếu cả hai mô hình đều `AFFECTED` và chữa được. `PARTLY` nếu một mô hình bị và chữa được. `NOT_CURED` nếu có mô hình bị mà không chữa được. `NOT_SEEN` nếu không mô hình nào bị. Còn lại `UNCLEAR`.

**B. Cách thường làm so với xáo nhãn**, JointAcc với A/B/C, trung bình sáu mã. `HURTS`: `MULTI` hơn `K012` từ 3 điểm và hơn ở cả ba tập. `NO_SIGN`: chênh dưới 3 điểm. Còn lại `UNCLEAR`. BF16 dưới 45 thì `UNREADABLE`.

BF16 đã biết từ W2G: Qwen 54,2 với X/Y/Z và 1/2/3, 55,1 với A/B/C. Mistral 42,5 và 40,1. Vì vậy trên Mistral, luật chỉ xét tỷ lệ viết nhầm và trả lời ngoài ký hiệu, còn phần B sẽ là `UNREADABLE`.

**C. Phần thay đổi còn lại sau khi nén** (đổi chữ, đổi số, đổi mã, đổi nội dung), chỉ để thăm dò.

## Dự đoán

- AutoRound chỉnh trọng số bằng 200 bước trên chính tập hiệu chuẩn, nên theo cách giải thích của nhóm thì cũng bị. Nhưng W2G cho thấy lỗi tùy phương pháp: LoaQ-R nặng (19,6% và 82,2%), GPTQ vừa (15,4% trên Qwen), GPTAQ-R gần như không (0,6%).
- Mistral bị: khoảng 65%. Qwen bị: khoảng 50%. Đã bị thì xáo nhãn chữa được: khoảng 80%.
- Phần B trên Qwen ra `HURTS`: khoảng 55%.
- Nếu ra `NOT_SEEN` thì phải nói rõ: lỗi viết nhầm **không** xuất hiện ở công cụ chính thức này, và phạm vi của ý tưởng hẹp lại.

## Giới hạn

Một công cụ, một công thức, 2 bit, bài NLI, hai mô hình. Câu hỏi kiểm là tập dev đã mở, không phải tập xác nhận V6.
