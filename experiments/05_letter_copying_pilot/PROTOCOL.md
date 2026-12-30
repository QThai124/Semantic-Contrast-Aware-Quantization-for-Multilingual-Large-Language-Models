# Giao thức W2F: hiệu chuẩn đa ký hiệu

Chốt ngày 28/12/2026, sau W2E và trước khi có kết quả nào của các lượt này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Các câu hỏi

W2C–W2E cho thấy: ở 2 bit, hiệu chuẩn bằng một bảng mã nhãn (K012) làm mô hình nén hỏng khi bảng mã đổi, ba mã xoay vòng (CYC) sửa được phần lớn trên A/B/C, nhưng nhãn chưa từng thấy vẫn mất 9–13 điểm.

1. **Mô hình công khai có bị lỗi này không?** Hai mô hình của nhóm chỉ được huấn luyện với mã 012, nên lỗi có thể là của riêng chúng.
2. **Hiệu chuẩn đa ký hiệu (MULTI) có giữ được nhãn chưa từng thấy không?** Nếu có thì không cần bộ lượng tử hóa mới.
3. **Pha văn bản thường vào tập một mã (MIX) có đủ không?** Đây là cách của bài gần nhất, FragCal-DC (arXiv 2611.11079).
4. **Lỗi có ở 3 bit không?** Logits cũ của V4 và V5.1 (GPTQ, 5 seed mỗi mô hình) không cho thấy lỗi. LoaQ-R khớp tập hiệu chuẩn mạnh hơn GPTQ nên cần đo riêng.
5. **Văn bản thường với dung lượng chuẩn (LONG) có đủ không?** W2E chỉ dùng đoạn ngắn, 80–110 nghìn token.

## 38 lượt LoaQ-R, nhóm 128

| Phần | Mô hình | Hiệu chuẩn | Seed | Lượt |
|---|---|---|---|---|
| Chính | Qwen3-4B-Instruct-2507 gốc (`public`) | K012, CYC, MULTI | 4 | 12 |
| Chính | Mistral và Qwen của nhóm | CYC, MULTI | 4 | 16 |
| Phạm vi | Hai mô hình của nhóm | MIX | 2 | 4 |
| Phạm vi | Hai mô hình của nhóm, **3 bit** | K012 | 2 | 4 |
| Phạm vi | Hai mô hình của nhóm | LONG | 1 | 2 |

Thứ tự: seed 2609 và 2621 cho cả ba mô hình (14 lượt), rồi seed 1709 và 1721 (14 lượt), rồi phần phạm vi. Chỉ kết luận khi đủ mọi lượt.

**Các tập hiệu chuẩn.** 128 tiền đề × 3 giả thuyết × 2 ngôn ngữ mỗi seed. Bốn seed và dev không chung tiền đề nào.

- **K012, CYC:** như W2C–W2E. CYC dựng lại phải trùng từng token với tập đã dùng.
- **MULTI:** đúng các prompt của CYC, chỉ thay A/B/C bằng ba chữ ngẫu nhiên trong A–W, mỗi prompt một bộ ba. Câu, bảng mã và số token giữ nguyên, nên khác biệt duy nhất với CYC là sáu token ký hiệu. X/Y/Z và 1/2/3 không bao giờ xuất hiện.
- **MIX:** 49 tiền đề giữ prompt K012, 79 tiền đề thay bằng đoạn C4 cùng độ dài. Tỷ lệ 38/62 lấy theo FragCal-DC (80 mẫu tác vụ, 128 mẫu văn bản chung).
- **LONG:** 64 đoạn C4 tiếng Anh và 64 đoạn tiếng Việt, mỗi đoạn 2.048 token.

**Chấm.** 6 mã × 3 bộ nhãn (A/B/C, X/Y/Z, 1/2/3) trên 200 tiền đề chọn theo băm trong dev V6. BF16 của cả ba mô hình được chấm lại y hệt. Mỗi lượt cũng ghi token mà mô hình tự chọn trên toàn bộ từ vựng, để biết khi không bị giới hạn ba chữ thì nó có trả lời đúng định dạng không.

**Kiểm lặp lại.** BF16 và CYC seed 2609, 2621 của hai mô hình nhóm được chấm lại trên 400 tiền đề cũ. Dưới 99,5% đáp án trùng thì dừng.

## Luật quyết định

JointAcc (%), trung bình 6 mã. Khoảng tin cậy 95% theo seed, dùng phân phối t.

**Cổng BF16: 45%.** Mô hình công khai cần đạt mức này trên A/B/C, nếu không thì bỏ 12 lượt của nó. Nhãn mới nào BF16 không đạt thì không dùng để kết luận cho mô hình đó. Luôn trả lời một chữ được 33,3%, nên 45% còn đủ chỗ để thấy điểm giảm. Bản đề xuất ghi 50%. Tôi hạ xuống trước khi xem điểm của mô hình công khai, vì mất câu hỏi quan trọng nhất chỉ do thiếu một hai điểm là không hợp lý.

**Câu 1.** Lấy lợi ích của CYC so với K012 trên năm mã chưa hiệu chuẩn, trừ đi lợi ích trên mã 012.
- `AFFECTED`: trung bình ≥ 3,0 và khoảng tin cậy nằm trên 0. Ở Qwen của nhóm, con số này là 5,1 và 6,0 nên 3,0 là khoảng một nửa.
- `NOT_SEEN`: dưới 3,0. `UNCLEAR`: còn lại.

**Câu 2.** `WORKS` khi đủ cả ba điều kiện ở mọi mô hình được chấm:
- Trung bình trên nhãn mới, MULTI kém BF16 tối đa 6,8 điểm (Mistral) và 7,3 điểm (Qwen), đúng ngưỡng W2E. Với mô hình công khai: tối đa phần CYC mất trên A/B/C cộng 3.
- MULTI hơn CYC khi ghép theo mô hình và seed, kiểm định t mức 5%.
- Trên A/B/C, MULTI không kém CYC quá 3 điểm.

Chỉ đạt điều kiện giữa là `PARTLY`. Không đạt điều kiện giữa là `NO_GAIN`.

| Câu 1 | Câu 2 | Hướng đi |
|---|---|---|
| `AFFECTED` | `WORKS` | `RECIPE`: bài phát hiện kèm cách dựng tập hiệu chuẩn |
| `AFFECTED` | `PARTLY`, `NO_GAIN` | `METHOD`: có căn cứ làm bộ lượng tử hóa mới |
| `NOT_SEEN` | bất kỳ | `NARROW`: lỗi chỉ thấy ở mô hình huấn luyện một mã, bàn lại mục tiêu |
| còn lại | | `OPEN`: không tự chọn hướng |

**Ba câu phạm vi** không đổi hướng đi, nhưng quyết định được viết gì trong bài.
- **Câu 3.** `ENOUGH` nếu MIX kém CYC không quá 3 điểm ở cả hai mô hình. `NOT_ENOUGH` nếu ở cả hai, MIX lấy lại dưới một nửa khoảng cách từ K012 đến CYC trên năm mã chưa hiệu chuẩn. Nếu là `ENOUGH` thì cách pha đã công bố là đủ cho A/B/C, và phải so nó với MULTI trên nhãn mới trước khi nói MULTI là cần thiết.
- **Câu 4.** Ở 3 bit, lấy phần mất ở năm mã chưa hiệu chuẩn trừ phần mất ở mã 012. `ALSO_AT_3_BITS` nếu trung bình hai seed ≥ 3,0 ở ít nhất một mô hình.
- **Câu 5.** `ENOUGH` nếu LONG kém CYC cùng seed không quá 3 điểm ở cả hai mô hình.

**Kết quả phụ, cách làm khóa trước.** Phép cộng ba con số tìm thấy ở W2E: lấy trung bình độ lệch logit so với BF16 của từng ký hiệu trên 32 tiền đề đầu, không dùng nhãn, rồi chấm trên 168 tiền đề còn lại.

## Giới hạn

- Dev V6 đã mở. Đây là sàng lọc, không phải xác nhận. Ngưỡng của Qwen và Mistral lấy từ chính tập này.
- Vẫn một bài toán, một bộ lượng tử hóa trong đợt này, và một mô hình công khai.
- Phần phạm vi có 1–2 seed, chỉ đủ để thấy chênh lệch lớn.
- 200 tiền đề thêm khoảng 1,0–1,4 điểm sai số cho mỗi điểm số.
