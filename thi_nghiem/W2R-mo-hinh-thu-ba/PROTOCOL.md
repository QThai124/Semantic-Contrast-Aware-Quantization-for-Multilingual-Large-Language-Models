# Giao thức W2R: mô hình công khai thứ ba, thuộc một họ khác, có bị cùng lỗi không?

Viết sáng 30/12/2026, trước mọi lượt của gói này. Lúc viết, mô hình mới chưa trả lời câu nào trên máy của nhóm. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

Tới giờ, lỗi và cách chữa đã được đo ở hai mô hình công khai: Qwen3-4B và Mistral-7B. Câu hỏi dễ gặp nhất là: "Hai mô hình có phải trùng hợp không? Họ Llama thì sao?" Gói này trả lời bằng một mô hình thứ ba, cùng câu hỏi, cùng câu mẫu, cùng công cụ, cùng ngưỡng.

**Mô hình:** `aisingapore/Llama-SEA-LION-v3-8B-IT`, do AI Singapore phát hành, dựng trên Llama 3.1 8B rồi huấn luyện tiếp cho các tiếng Đông Nam Á, trong đó có tiếng Việt. Giấy phép Llama 3.1 Community License. Chọn nó vì ba lý do: thuộc họ Llama, khác cả Qwen lẫn Mistral; biết tiếng Việt; tải thẳng được từ nơi phát hành. Bản gốc của Meta phải xin duyệt mới tải được. Chọn trước khi thấy bất kỳ kết quả nào, và chỉ chọn một mô hình.

Vì vậy phải gọi đúng tên: "Llama-SEA-LION-v3-8B-IT, thuộc họ Llama 3.1". Không gọi là "Llama 3.1 của Meta".

## Câu hỏi

1. Hiệu chuẩn theo cách thường làm có làm bản 2 bit của mô hình này viết chữ không có trong đề không?
2. Xáo nhãn có chữa được không?
3. Nó có bỏ quên đáp án D ở câu A–D bình thường không, và xáo nhãn có lấy lại được không?
4. Trộn hai loại câu mẫu cộng xáo nhãn có lại là cách tốt nhất không?
5. Xáo nhãn có làm mô hình kém đi trên văn bản web không?

## Thiết kế

Công cụ: AutoRound 0.17.0, bản phát hành, `W2A16`, công thức khuyên dùng cho 2 bit (`auto-round-best`, `auto_round_v2`, 1.000 bước). Không sửa dòng nào.

| Tên | Câu mẫu, 768 câu, không kèm đáp án |
|---|---|
| `K012` | Cách thường làm: câu cặp (NLI), luôn A/B/C, một thứ tự nghĩa |
| `WIDE` | Đúng các câu đó, mỗi câu đổi ký hiệu: chữ in hoa A–W, chữ thường, chữ số 4–9, chữ Hy Lạp, từ chỉ màu |
| `MIX` | 552 câu đầu của `WIDE` và 216 câu đọc hiểu bốn đáp án, cũng đổi ký hiệu ở từng câu |

X, Y, Z, 1, 2, 3 và yes, maybe, no không có trong câu mẫu nào.

**Cùng nội dung với hai mô hình trước.** Mô hình mới tách từ khác, nên phải viết lại câu bằng bộ tách từ của nó. Chương trình đọc chữ từ tệp của Qwen3-4B, kiểm rằng tệp của Mistral-7B có đúng chữ đó, rồi phải viết lại được **đúng từng mã** mọi tệp mà hai mô hình trước đã dùng (câu hỏi, câu mẫu, ba tập). Chỉ khi đó nó mới viết cho mô hình mới. Khác nhau duy nhất là cách tách từ và khung hội thoại của từng mô hình.

**Câu hỏi:** 200 tiền đề câu cặp (tập dev đã mở, như W2L, W2N, W2P, W2Q); 531 câu Belebele bốn đáp án của W2N; 128 đoạn C4 mỗi thứ tiếng để đo độ rối (perplexity). Không câu nào có trong câu mẫu.

**Ba tập câu mẫu** 1009, 1031, 1201, đúng như trước.

| Chặng | Lượt | Chạy khi |
|---|---|---|
| 0 | Bản gốc | luôn luôn |
| 1 | `K012`, `WIDE`, tập 1009 | bản gốc trả lời lạc không quá 25% ở A/B/C và ở X/Y/Z, 1/2/3 |
| 2 | `K012`, `WIDE`, hai tập còn lại | tập 1009 có ít nhất một trong ba dấu hiệu: `K012` lạc nhiều hơn `WIDE` từ 10 điểm ở câu cặp, hoặc ở câu đọc hiểu, hoặc chọn D không quá một nửa bản gốc |
| 3 | `MIX`, ba tập | ở cả ba tập, `K012` lạc nhiều hơn `WIDE` từ 10 điểm, ở câu cặp hoặc ở câu đọc hiểu |

Một điều kiện không đạt thì các chặng sau không chạy, gói vẫn xuất kết quả đã có. Chặng 2 chạy cả khi xáo nhãn chưa chữa được ở tập đầu, vì khi đó càng cần biết đó là chuyện của một tập hay của cả ba.

## Luật

Các ngưỡng lấy nguyên từ các gói trước. Mọi số là phần trăm. "Nhầm chữ": viết một chữ A–W không có trong đề. "Lạc": viết bất cứ thứ gì không có trong đề.

**Luật 1, câu cặp dùng X/Y/Z và 1/2/3** (luật của W2L và W2N). `FAULT_CURED` nếu ở cả ba tập `K012` lạc nhiều hơn `WIDE` từ 10 điểm, và `WIDE` đạt cả bốn điều: nhầm chữ ≤ 2%; lạc không quá bản gốc cộng 2 điểm; JointAcc cao hơn ở cả ba tập; JointAcc với A/B/C không kém quá 3 điểm. Hai điều cuối chỉ xét ở chỗ bản gốc đạt JointAcc từ 45. `FAULT_NOT_CURED`: có lỗi nhưng thiếu một điều. `NO_FAULT`: `K012` lạc không quá bản gốc cộng 2 điểm. Còn lại `UNCLEAR`.

**Luật 2, câu đọc hiểu dùng W/X/Y/Z và 1/2/3/4.** Cũng luật đó.

**Luật 3, đáp án D ở câu A–D bình thường** (luật 1 của W2N). `LOST`: ở cả ba tập, `K012` chọn D không quá một nửa bản gốc. `LOST_AND_KEPT`: có `LOST`, và `WIDE` chọn D lệch bản gốc không quá 8 điểm, trúng D cao hơn ở cả ba tập và từ 10 điểm trở lên tính trung bình, JointAcc A–D không kém quá 3 điểm. `LOST_NOT_KEPT`: có `LOST` nhưng thiếu một điều. Bản gốc phải có JointAcc A–D từ 45 và lạc không quá 10%.

**Luật 4, trộn hai loại câu và xáo nhãn** (luật 2 của W2Q). `ALL_HOLD` nếu `MIX`: nhầm chữ ≤ 2% và lạc không quá bản gốc cộng 2 điểm ở cả hai loại câu; chọn D lệch bản gốc không quá 8 điểm; JointAcc đọc hiểu A–D hơn `WIDE` ở cả ba tập và từ 5 điểm trở lên; JointAcc câu cặp không kém `WIDE` quá 3 điểm.

**Luật 5, văn bản web** (ngưỡng của W2Q). `NO_HARM` nếu độ mất trung bình của `WIDE` không hơn `K012` quá 0,05 ở cả hai thứ tiếng. Khác W2Q: ở đó so `MIX` với `MIXFIX`.

## Được nói gì sau khi có kết quả

- Luật 1 ra `FAULT_CURED`: "ở cả ba mô hình công khai, thuộc ba họ khác nhau, cách hiệu chuẩn thường làm gây ra lỗi này và xáo nhãn chữa được", kèm điều kiện: 2 bit, công cụ AutoRound, hai loại bài đã thử.
- `FAULT_NOT_CURED`: nói lỗi có ở cả ba mô hình, còn cách chữa mới đủ ở hai mô hình, kèm số của mô hình thứ ba.
- `NO_FAULT`: phải nói rõ mô hình họ Llama này **không bị**, và kết luận của nhóm chỉ dành cho Qwen3-4B và Mistral-7B. Không được bỏ kết quả này ra ngoài bài.
- Luật 4 ra `NOT_ALL`: vẫn nói công thức trộn và xáo tốt nhất ở hai mô hình, và nêu chỗ thiếu ở mô hình thứ ba.

## Dự đoán, ghi trước khi chạy

- **Bản gốc trả lời được:** 94%.
- **Luật 1:** có lỗi ở cả ba tập 80%. Có lỗi rồi thì `FAULT_CURED` 70%, tính chung là 56%. `NO_FAULT` khoảng 8%.
- **Luật 2 `FAULT_CURED`:** 50%.
- **Luật 3:** `LOST` 70%, trong đó `LOST_AND_KEPT` một nửa.
- **Luật 4 `ALL_HOLD`:** 45%, tính cả khả năng không chạy tới chặng 3.
- **Luật 5 `NO_HARM`:** 78%.

Lý do tin: với công thức này, cả hai mô hình trước đều nhầm chữ gần 100% và xáo nhãn đưa về 0%. Lý do ngờ: mới có hai mô hình, và các mô hình đời Llama 3 thường khó nén hơn ở số bit thấp, nên bản xáo có thể còn lạc quá 2 điểm.

## Thời gian

Mỗi tầng to bằng Mistral-7B nhưng câu mẫu ngắn hơn gần một nửa (dài nhất 347 mã so với 565), nên ước lượng 30–40 phút một lượt. Chín lượt cộng bản gốc: khoảng 5 giờ. Dừng sớm sau chặng 1 thì khoảng 1 giờ 15 phút.

Trước mỗi lượt, chương trình chờ tới khi card còn trống 28 GiB. Người khác dùng card thì nó đợi, không lỗi.

## Giới hạn

Một công cụ, một công thức, 2 bit, hai loại bài, hai thứ tiếng. Câu hỏi là tập đã mở với hai mô hình trước, không phải tập xác nhận V6; tập đó vẫn để dành. Không có bản trộn mà giữ chữ quen (`MIXFIX`), nên ở mô hình này không nói được phần nào của `MIX` là nhờ trộn, phần nào là nhờ xáo khi hỏi câu A–D. Mô hình có thể đã thấy Belebele hoặc bộ câu cặp khi huấn luyện; điều đó ảnh hưởng tới điểm của bản gốc, không giải thích được việc viết chữ không có trong đề.
