# Giao thức W2P: 3 và 4 bit có bị không, và trộn nhiều loại câu mẫu có đủ không?

Viết ngày 29/12/2026, sau khi đọc phần Qwen3-4B của W2N và trước mọi lượt của gói này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

Hai câu hỏi người nghe dễ hỏi mà nhóm chưa có số với công cụ chính thức:

1. **"Ở 3 hay 4 bit thì sao?"** Mọi lượt AutoRound tới giờ đều là 2 bit.
2. **"Trộn nhiều loại câu mẫu là hết lỗi rồi chứ?"** Mọi lượt tới giờ hiệu chuẩn bằng một loại bài.

Và một chỗ chưa đạt vừa lộ ra ở W2N: Qwen3-4B hiệu chuẩn bằng câu cặp có xáo nhãn thì chọn D quá tay, 38,0% so với 26,7% của bản gốc. Giới hạn của luật là lệch 8 điểm. Lý do nhóm nghi: câu mẫu lúc nào cũng có đúng ba đáp án và luôn ngắn. Dấu hiệu ủng hộ, từ W2H với LoaQ-R: các bản hiệu chuẩn bằng câu bốn đáp án chọn D 28–29%.

## Thiết kế

Mô hình: Qwen3-4B-Instruct-2507. Công cụ: AutoRound 0.17.0, bản phát hành, công thức khuyên dùng cho 2 bit (`auto-round-best`, `auto_round_v2`, 1.000 bước) ở cả ba mức bit. Không sửa dòng nào. Bộ định dạng: `W2A16`, `W3A16`, `W4A16`. Tốc độ học do công cụ tự chọn: 0,002 ở 2 và 3 bit, 0,001 ở 4 bit.

| Tên | Câu mẫu, luôn 768 câu |
|---|---|
| `K012` | Câu cặp, luôn A/B/C, một thứ tự nghĩa. Đúng tệp của V4, như W2L và W2N |
| `WIDE` | Đúng các câu đó, mỗi câu đổi ký hiệu. Đúng tệp của W2L |
| `MIXFIX` | 552 câu cặp của `K012` và 216 câu đọc hiểu bốn đáp án, luôn A/B/C/D |
| `MIX` | 552 câu cặp của `WIDE` và đúng 216 câu đọc hiểu đó, mỗi câu đổi ký hiệu |

`MIXFIX` và `MIX` có cùng câu, cùng thứ tự. Chỉ ký hiệu và thứ tự nghĩa khác nhau.

Câu đọc hiểu để hiệu chuẩn lấy từ phần Belebele mà W2H đã chấm, không kèm đáp án. Không đoạn văn nào trùng với câu kiểm, và không đoạn nào nằm trong hai tập. Chỉ lấy câu mà cả hai bản tiếng dài không quá 320 token, vì công cụ chèn mọi câu cho dài bằng câu dài nhất.

**Câu kiểm:** đúng các câu của W2N, tức 531 câu Belebele và 200 tiền đề câu cặp. Hai bản 2 bit một loại bài (`K012`, `WIDE`) lấy số từ W2N, không chạy lại.

## Các lượt, theo thứ tự

| Nhóm | Lượt | Khi nào chạy |
|---|---|---|
| 1 | 3 bit `K012`, 4 bit `K012`, 2 bit `MIXFIX`, 2 bit `MIX`, tập 1009 | luôn |
| 2 | `MIXFIX` và `MIX`, tập 1031 và 1201 | nếu ở tập 1009 vẫn còn lỗi khi giữ chữ quen, và `MIX` đọc hiểu hơn `WIDE` từ 3 điểm |
| 3 | 3 bit `K012`, tập 1031 và 1201 | luôn |
| 4 | 3 bit `WIDE`, ba tập | nếu có tập 3 bit nào không sạch |
| 5 | 4 bit: `K012` hai tập còn lại, `WIDE` ba tập | nếu 4 bit không sạch ở tập 1009 |

Ít nhất 6 lượt, nhiều nhất 18. Bản gốc chạy lại đầu tiên và phải trùng W2N ít nhất 99,5%.

## Luật

Mọi số là phần trăm. "Lạc": câu trả lời tự viết không phải ký hiệu nào đề cho.

**Phần 1, từng mức bit.** Một lượt *sạch* nếu lạc không quá bản gốc cộng 2 điểm ở cả ba chỗ (câu cặp ký hiệu mới, yes/maybe/no, đọc hiểu ký hiệu mới) và chọn D nhiều hơn một nửa bản gốc.
- `NOT_SEEN`: ba tập đều sạch. `CLEAN_ONE_SET`: sạch, mới có một tập.
- `SEEN`: ở ít nhất một chỗ, `K012` lạc nhiều hơn `WIDE` từ 10 điểm ở cả ba tập, hoặc cả ba tập mất D.
- Còn lại `A_LITTLE`. Kèm theo: xáo nhãn có chữa được từng chỗ không.

**Luật 1, trộn hai loại bài nhưng giữ chữ quen.** `STILL_FAULTY` nếu ở cả ba tập `MIXFIX` lạc nhiều hơn `MIX` từ 10 điểm, ở cả câu cặp lẫn câu đọc hiểu. `ONE_PLACE` nếu chỉ một loại. `NO_FAULT` nếu lạc không quá bản gốc cộng 2 điểm ở cả hai. Còn lại `UNCLEAR`.

**Luật 2, trộn hai loại bài và xáo nhãn.** `ALL_HOLD` nếu `MIX` đạt cả bốn điều, tính trung bình ba tập:
- (a) viết nhầm chữ ≤ 2% và lạc không quá bản gốc cộng 2 điểm, ở cả hai loại câu hỏi;
- (b) chọn D lệch bản gốc không quá 8 điểm;
- (c) JointAcc đọc hiểu A–D hơn `WIDE` của W2N từ 5 điểm, và hơn ở cả ba tập;
- (d) JointAcc câu cặp (A/B/C, X/Y/Z, 1/2/3) không kém `WIDE` quá 3 điểm.

Thiếu một điều thì `NOT_ALL`. Mới có một tập thì `ONE_SET`, không phán.

## Dự đoán, ghi trước khi chạy

- **3 bit:** sạch cả ba tập khoảng 60%. Lý do tin: LoaQ-R ở 3 bit viết nhầm 0,0%. Lý do ngờ: AutoRound gây lỗi nặng hơn LoaQ-R nhiều trên mô hình này (100% so với 19,6%).
- **4 bit, tập 1009:** sạch khoảng 90%.
- **Nhóm 2 được chạy:** khoảng 80%.
- **Luật 1:** `STILL_FAULTY` khoảng 72%, `ONE_PLACE` khoảng 13%, `NO_FAULT` khoảng 7%.
- **Luật 2:** (a) 85%, (b) 88%, (c) 90%, (d) 70%. Cả bốn khoảng 52%. Điều dễ trượt nhất là (d), vì số câu cặp giảm từ 768 còn 552.

Ra kết quả nào cũng báo. Nếu `NO_FAULT`: với bài toán này, trộn hai loại bài đã đủ, và nhóm phải nói rõ lỗi cần câu mẫu một loại bài. Nếu 3 và 4 bit sạch: lỗi là chuyện của mức 2 bit, và nhóm nói đúng như vậy.

## Điều không được nói quá

- Một mô hình, một công cụ. Một tập ở 4 bit thì không nói "4 bit không bị".
- `MIX` khác `WIDE` ở ba thứ cùng lúc: loại bài, số đáp án và độ dài. Nếu D về đúng chỗ thì chưa biết nhờ thứ nào.
- Câu kiểm đọc hiểu cùng nguồn Belebele với câu mẫu đọc hiểu. Khác đoạn văn, nhưng cùng kiểu câu hỏi. JointAcc đọc hiểu của `MIX` cao hơn `WIDE` là điều đương nhiên một phần.
- Các câu kiểm đã được chấm ở W2N, nên đây là bằng chứng bổ sung, không phải xác nhận độc lập. Tập xác nhận V6 không động tới.
