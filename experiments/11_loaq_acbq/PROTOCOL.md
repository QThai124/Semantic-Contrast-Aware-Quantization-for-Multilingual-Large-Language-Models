# Giao thức W2M: ghép LoaQ-R với cách chỉnh của ACBQ

Chốt ngày 29/12/2026, trước khi có bất kỳ lượt nào của gói này trên mô hình lớn. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

W2I để lại một chỗ chưa chữa được: ACBQ-R (bản nhóm viết lại từ bài của thầy) ở 2 bit gần như không còn đọc được câu hỏi. Phần "nội dung câu" chỉ còn 7–16%, LoaQ-R còn 62–83%. Hai nguyên nhân tìm được:

1. ACBQ-R chọn mức gần nhất cho từng trọng số. LoaQ-R còn đẩy sai số của trọng số này sang các trọng số sau để bù.
2. Bước học quá nhỏ. Điểm không chỉ đi được nhiều nhất 0,15 trong khi phải đi 0,5 mới đổi, nên chưa bao giờ được học. Trên hai mô hình Qwen, sai số lúc học chỉ giảm 1–2%.

Phần mạnh của ACBQ là hàm mất mát: so đầu ra của phần chú ý và phần truyền thẳng với bản gốc, và chỉnh chung hai khối phụ thuộc nhau. Gói này giữ phần mạnh của cả hai.

## Ba cách nén, đều 2 bit, nhóm 128, cùng số bit lưu (2,3125)

- `LoaQ-R`: như mọi gói trước, mã không đổi.
- `Both` (**ghép**): LoaQ-R làm tròn từng nhóm khối. Sau đó hàm mất mát của ACBQ chỉnh một hệ số tỉ lệ cho mỗi 128 trọng số (bước 0,001 trên logarit). Mã 2 bit và điểm không giữ nguyên.
- `ACBQ-S`: ACBQ-R nhưng bước học tính theo phần trăm của hệ số (0,001) và điểm không đi được thật (0,005).

Số vòng, lô, cặp khối, trọng số mất mát: y như ACBQ-R. Chỉnh hệ số tỉ lệ sau khi làm tròn là kỹ thuật đã có người dùng. Điều được kiểm ở đây là cách ghép này với câu mẫu xáo nhãn, không phải một ý hoàn toàn mới.

## Đã biết khi chốt

**Thử nhỏ, Qwen3-0.6B, xáo nhãn, ba tập, tiêu chí ghi trước.** Độ lệch so với bản gốc (KL trên câu chưa thấy): LoaQ-R 0,423; ghép 0,372 (thấp hơn 11–13% ở cả ba tập); ACBQ-R 1,330; ACBQ-S 1,014. Với ký hiệu mới, bản ghép trả lời ngoài ký hiệu ít hơn LoaQ-R (61% so với 96%). **Với A/B/C thì nhiều hơn (61% so với 38%)**: nó viết "The" 75%, 56%, 13% ở ba tập, bản gốc chỉ 4%. Vì vậy luật "sạch" dưới đây xét riêng A/B/C. Mô hình này chọn đáp án gần như đoán mò nên không nói gì được về JointAcc.

Ngoài bài NLI (100 đoạn văn mỗi tiếng, một tập): KL tiếng Anh 1,866 → 1,640, tiếng Việt 2,752 → 2,753. Bản ghép không kém đi.

**Mô hình lớn, xáo nhãn, tập 1009 và 1031** (số đã có, dùng làm mốc). Điểm chung là trung bình JointAcc của A/B/C, X/Y/Z và 1/2/3:

| | Qwen3-4B | Mistral-7B | Mistral của nhóm |
|---|---|---|---|
| Chưa nén | 54,5 | 41,7 | 66,0 |
| LoaQ-R | 46,6 (46,6; 46,5) | 38,2 (38,9; 37,5) | 57,3 (58,9; 55,7) |
| ACBQ-R | 35,2 (34,9; 35,5) | – | 18,8 (21,8; 15,8) |

## Luật

*Sạch*: viết nhầm chữ ≤ 2% và trả lời ngoài ký hiệu không quá LoaQ-R cộng 2 điểm, trung bình các tập. Mức ngoài ký hiệu được xét riêng cho ký hiệu mới (X/Y/Z, 1/2/3) và cho A/B/C, trượt một trong hai là không sạch.

**Điểm dừng, sau ba lượt đầu (tập 1009, Qwen3-4B, khoảng 25 phút).** Đi tiếp chỉ khi bản ghép sạch và hơn LoaQ-R ít nhất 1 điểm chung. Không đạt thì dừng cả gói.

**Luật 1, ghép so với LoaQ-R**, cùng tập câu mẫu, từng mô hình: `BETTER` nếu sạch, hơn ở cả hai tập và trung bình hơn ít nhất 2 điểm chung. `WORSE` nếu không sạch hoặc kém từ 2 điểm. Còn lại `ALIKE`. Chung: `BETTER` nếu ít nhất hai trong ba mô hình `BETTER` và không mô hình nào `WORSE`; `PARTLY` nếu có mô hình `BETTER` nhưng chưa đủ; `NO` nếu không có.
*Dự đoán: Qwen3-4B 65%, Mistral của nhóm 60%, Mistral-7B 30% (bản nén chỉ kém bản gốc 3 điểm nên ít chỗ để tăng). Kết luận chung `BETTER` khoảng 45%, không mô hình nào `WORSE` khoảng 80%.*

**Luật 2, xáo nhãn và gấp ba câu mẫu** (`MULTI3`, LoaQ-R, chỉ Qwen3-4B): cùng cách phán, so với LoaQ-R số câu thường. *Dự đoán: tăng 1–3 điểm; `BETTER` 50%.*

**Luật 3, ACBQ-R có bị bước học kìm lại không?** `UNDERRATED` nếu `ACBQ-S` hơn ACBQ-R ở cả hai tập và trung bình từ 3 điểm chung. Thứ tự `KEPT` nếu LoaQ-R vẫn hơn `ACBQ-S` ở cả hai tập. *Dự đoán: `UNDERRATED` 60%, `KEPT` 90%.*

## 13 lượt

| Chặng | Lượt | Ước lượng |
|---|---|---|
| 1 | Qwen3-4B, tập 1009: LoaQ-R (lặp lại W2G), ghép, LoaQ-R gấp ba câu | 25 phút |
| 2 | Ghép: Mistral của nhóm và Mistral-7B tập 1009; cả ba mô hình tập 1031. Qwen3-4B gấp ba câu tập 1031 | 2 giờ 5 phút |
| 3 | `ACBQ-S`: Qwen3-4B và Mistral của nhóm, hai tập | 1 giờ 10 phút |

Lượt đầu phải cho lại đáp án của W2G. Trùng dưới 99,5% thì dừng.

## Dữ liệu

- Câu hỏi kiểm là câu NLI của W2G: 200 tiền đề dev V6 đã mở. Tập xác nhận V6 vẫn chưa động tới.
- Câu mẫu chỉ có câu hỏi, không có đáp án. Mỗi bộ xáo nhãn phải trùng từng byte với W2G. `MULTI3` là ba bộ xáo nhãn không trùng tiền đề nối lại.
- Không tải gì từ mạng.

## Giới hạn đã biết

- Hai tập câu mẫu mỗi ô. Kết luận dựa vào ngưỡng đã chốt và việc cả hai tập cùng chiều.
- Câu mẫu là câu của chính bài toán, nên không nói gì về khả năng của mô hình ngoài bài này.
- Bản ghép nén lâu hơn LoaQ-R khoảng năm lần.
