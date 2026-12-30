# Giao thức W2Q: trộn hai loại câu mẫu và xáo nhãn trên Mistral-7B

Viết ngày 30/12/2026, sau khi đọc W2P và trước mọi lượt của gói này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

W2P cho kết quả tốt nhất tới giờ, nhưng mới trên Qwen3-4B: trộn câu đọc hiểu vào câu mẫu rồi xáo nhãn thì đạt đủ bốn điều; chỉ trộn mà giữ chữ quen thì vẫn lỗi. Hai câu hỏi:

1. **Mistral-7B có cho cùng kết luận không?** Đây là mô hình công khai thứ hai của nhóm. Ở W2N, bản chỉ xáo câu cặp của nó đọc hiểu 34,9, bản gốc 54,7, nên còn chỗ để tăng.
2. **Xáo nhãn có làm mô hình kém đi ở việc khác không?** Tới giờ nhóm chỉ đo câu hỏi trắc nghiệm. Ở đây đo thêm độ rối (perplexity) trên văn bản web tiếng Anh và tiếng Việt.

## Thiết kế

Mô hình: Mistral-7B-Instruct-v0.3. Công cụ: AutoRound 0.17.0, bản phát hành, công thức khuyên dùng cho 2 bit (`auto-round-best`, `auto_round_v2`, 1.000 bước, `W2A16`). Không sửa dòng nào.

| Tên | Câu mẫu, luôn 768 câu | Nguồn số |
|---|---|---|
| `K012` | Câu cặp, luôn A/B/C, một thứ tự nghĩa | W2N |
| `WIDE` | Đúng các câu đó, mỗi câu đổi ký hiệu | W2N |
| `MIXFIX` | 552 câu cặp của `K012` và 216 câu đọc hiểu bốn đáp án, luôn A/B/C/D | gói này |
| `MIX` | 552 câu cặp của `WIDE` và đúng 216 câu đọc hiểu đó, mỗi câu đổi ký hiệu | gói này |

**Đúng câu, đúng thứ tự, đúng ký hiệu của W2P.** Chỉ bộ tách từ khác. Mã phải dựng lại được sáu tập của W2P trùng từng số thì mới được viết tập cho Mistral-7B. Câu dài nhất khoảng 710 token (W2P: 320), vì tiếng Việt tốn token hơn ở mô hình này.

**Câu kiểm:** đúng các câu của W2N, tức 531 câu Belebele và 200 tiền đề câu cặp. Không đoạn văn nào trùng với câu mẫu.

**Văn bản thường:** 128 đoạn C4 mỗi thứ tiếng, mỗi đoạn 2.048 token, lấy từ cuối thứ tự băm, nên không trùng văn bản hiệu chuẩn của gói nào trước. Hai tệp C4 đã có sẵn trên máy từ W2E.

**Giữ trọng số nén:** mỗi bản nén được cất ở dạng gọn (bốn mức mỗi nhóm, 2 bit mỗi trọng số, khoảng 2,2 GB), chỉ nằm trên máy 5090. Sau này cần hỏi thêm thì không phải nén lại.

## Các lượt, theo thứ tự

| Nhóm | Lượt | Khi nào chạy |
|---|---|---|
| 1 | `MIXFIX` và `MIX`, tập 1009 | luôn |
| 2 | `MIXFIX` và `MIX`, tập 1031 và 1201 | nếu ở tập 1009 `MIX` đọc hiểu A–D hơn `WIDE` từ 3 điểm |

Bản gốc chạy lại đầu tiên và phải trùng W2N ít nhất 99,5%. Nhiều nhất 6 lượt, khoảng 5 giờ; dừng sớm thì khoảng 1,8 giờ.

## Luật

Luật 1 và 2 là luật của W2P, giữ nguyên từng ngưỡng. Mọi số là phần trăm. "Lạc": câu trả lời tự viết không phải ký hiệu nào đề cho.

**Luật 1, trộn hai loại bài nhưng giữ chữ quen.** `STILL_FAULTY` nếu ở cả ba tập `MIXFIX` lạc nhiều hơn `MIX` từ 10 điểm, ở cả câu cặp lẫn câu đọc hiểu. `ONE_PLACE` nếu chỉ một loại. `NO_FAULT` nếu lạc không quá bản gốc cộng 2 điểm ở cả hai. Còn lại `UNCLEAR`.

**Luật 2, trộn hai loại bài và xáo nhãn.** `ALL_HOLD` nếu `MIX` đạt cả bốn điều, tính trung bình ba tập:
- (a) viết nhầm chữ ≤ 2% và lạc không quá bản gốc cộng 2 điểm, ở cả hai loại câu hỏi;
- (b) chọn D lệch bản gốc không quá 8 điểm;
- (c) JointAcc đọc hiểu A–D hơn `WIDE` của W2N từ 5 điểm, và hơn ở cả ba tập;
- (d) JointAcc câu cặp (A/B/C, X/Y/Z, 1/2/3) không kém `WIDE` quá 3 điểm.

Thiếu một điều thì `NOT_ALL`.

**Luật 3, văn bản thường.** `NO_HARM` nếu mất mát trung bình mỗi token của `MIX` không cao hơn `MIXFIX` quá 0,05 (khoảng 5% độ rối), ở cả tiếng Anh lẫn tiếng Việt, tính trung bình ba tập. Ngược lại `HARM`.

Mới có một tập thì mọi luật ra `ONE_SET`, không phán.

Nếu luật 1 ra `STILL_FAULTY` và luật 2 ra `ALL_HOLD` thì được viết "trên cả hai mô hình công khai", vì Qwen3-4B đã ra đúng hai kết quả đó ở W2P. Ngoài trường hợp này thì phải nói rõ mô hình nào thiếu gì.

## Dự đoán, ghi trước khi chạy

- **Nhóm 2 được chạy:** khoảng 90%.
- **Luật 1:** `STILL_FAULTY` khoảng 90%, `ONE_PLACE` khoảng 7%. Ở W2N, bản `K012` lạc 99,8% ở câu cặp và 78,5% ở câu đọc hiểu.
- **Luật 2:** (a) 95%, (b) 92%, (c) 82%, (d) 88%. Cả bốn khoảng 62%. Điều dễ trượt nhất là (c): ở W2H, LoaQ-R hiệu chuẩn hoàn toàn bằng câu đọc hiểu có xáo chữ cũng chỉ đạt 42,9 trên mô hình này (357 câu khác, bản gốc 56,8 với ký hiệu mới).
- **Luật 3:** `NO_HARM` khoảng 88%.
- **So với bản gốc**, độ rối của mọi bản nén ở đây cao hơn từ 1,5 lần trở lên: khoảng 85%, vì câu mẫu không có văn bản thường. Đây không phải luật.

Ra kết quả nào cũng báo.

## Điều không được nói quá

- `MIX` khác `WIDE` ở ba thứ cùng lúc: loại bài, số đáp án và độ dài.
- Câu kiểm đọc hiểu cùng nguồn Belebele với câu mẫu đọc hiểu. Khác đoạn văn, nhưng cùng kiểu câu hỏi, nên phần tăng ở đọc hiểu là đương nhiên một phần.
- Mistral-7B gốc vốn yếu ở câu cặp (JointAcc 41,7), nên điều (d) chỉ nói rằng bản nén không kém thêm.
- Với chữ số, đề của Mistral-7B đã viết sẵn dấu cách trước câu trả lời, như mọi gói trước.
- Luật 3 chỉ so hai cách làm câu mẫu với nhau. Nó không nói bản nén giữ được khả năng chung của bản gốc.
- Các câu kiểm đã được chấm ở W2N, nên đây là bằng chứng bổ sung, không phải xác nhận độc lập. Tập xác nhận V6 không động tới.
