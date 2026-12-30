# Giao thức W2N: mô hình nén bằng câu mẫu ba đáp án có còn chọn được đáp án D không?

Viết ngày 29/12/2026, sau khi đọc W2L và trước mọi lượt của gói này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

Tới giờ, bằng chứng mạnh nhất của nhóm là: công cụ chính thức AutoRound, với công thức nó khuyên dùng, làm mô hình 2 bit viết nhầm chữ ở 100% câu khi đề đổi ký hiệu, và xáo nhãn đưa về 0%. Người nghe có thể hỏi ba câu mà nhóm chưa trả lời được:

1. **"Bình thường ai đổi A/B/C thành X/Y/Z?"** Cần một lỗi xảy ra với chữ A, B, C, D bình thường.
2. **"Chỉ có trên bộ câu hỏi của nhóm?"** Cần bộ dữ liệu công khai, với công cụ chính thức.
3. **"Mistral-7B với công thức khuyên dùng mới có một tập câu mẫu."** Cần đủ ba tập.

Dấu hiệu cho câu 1 đã có trong W2H, nhưng mới là thăm dò, một tập, với LoaQ-R: Mistral-7B nén bằng câu cặp ba đáp án, rồi hỏi câu đọc hiểu bốn đáp án A–D. Nó chỉ chọn D ở 5,5% số câu [4,3; 6,8] (bản gốc 26,3%), và chỉ trúng 13,8% khi D là đáp án đúng (bản gốc 72,8%). Có xáo ký hiệu thì chọn D 22,5% và trúng 41,6%. Qwen3-4B với LoaQ-R thì không mất D (30,0%), nhưng LoaQ-R cũng chỉ gây lỗi nhẹ trên Qwen, còn AutoRound thì gây lỗi 100%.

## Thiết kế

Công cụ: AutoRound 0.17.0, bản phát hành, `W2A16`, công thức khuyên dùng cho 2 bit (`auto-round-best`, `auto_round_v2`, 1.000 bước). Không sửa dòng nào.

| Tên | Câu mẫu |
|---|---|
| `K012@best` | Cách thường làm: 768 câu cặp (NLI), luôn A/B/C, một thứ tự nghĩa. Đúng tệp của V4, như W2L |
| `WIDE@best` | Đúng các câu đó, mỗi câu đổi ký hiệu: chữ in hoa A–W, chữ thường, chữ số 4–9, chữ Hy Lạp, từ chỉ màu. Đúng tệp của W2L |

Cả hai tập câu mẫu đều **chỉ có câu ba đáp án**. Vì vậy khác biệt giữa hai bản nén là do ký hiệu, không phải do số đáp án.

**Hai mô hình × ba tập × hai cách = 12 lượt nén**, cộng hai bản gốc. Thứ tự: Qwen3-4B trước, Mistral-7B sau.

**Câu hỏi bốn đáp án: 531 câu Belebele chưa từng chấm.** Đây là ba tập câu mẫu của W2H. W2H chỉ dùng chúng để nén, không kèm đáp án, và chưa mô hình nào của dự án được chấm trên đó. Các bản nén ở gói này không thấy chúng. Mỗi câu hỏi bằng tiếng Anh và tiếng Việt, đáp án đúng ở hai vị trí, nên mỗi chữ đúng ở 25% số câu. Ba bộ ký hiệu: A/B/C/D, W/X/Y/Z, 1/2/3/4. Chương trình tự kiểm: cùng mã viết đề phải ra lại đúng từng token các đề của W2H.

**Câu cặp:** đúng các câu của W2L (200 tiền đề, tập dev đã mở), để lấy đủ ba tập cho Mistral-7B và để so lại với W2L.

## Luật

Mọi số là phần trăm. "Chọn D": câu trả lời tự viết đúng là chữ D. "Trúng D": tỉ lệ đúng ở các câu mà D là đáp án đúng.

**Luật 1, đáp án D với chữ bình thường.** Từng mô hình:
- `LOST`: ở cả ba tập, bản `K012@best` chọn D không quá **một nửa** bản gốc.
- `LOST_AND_KEPT`: có `LOST`, và bản `WIDE@best` đạt cả ba điều: (a) chọn D lệch bản gốc không quá 8 điểm, tính trung bình; (b) trúng D cao hơn bản `K012@best` ở cả ba tập và ít nhất 10 điểm tính trung bình; (c) JointAcc A–D không thấp hơn quá 3 điểm.
- `LOST_NOT_KEPT`: có `LOST` nhưng thiếu một điều. `NOT_LOST`: không tập nào mất. Còn lại `UNCLEAR`.

Chung: `BOTH` nếu cả hai mô hình `LOST_AND_KEPT`, `ONE` nếu một, `NO` nếu không. Kèm theo, không quyết định luật: JointAcc A–D của bản xáo so với bản không xáo, `BETTER` nếu hơn từ 3 điểm và hơn ở cả ba tập.

**Luật 2, cùng câu hỏi với W/X/Y/Z và 1/2/3/4.** Đúng luật 4 của W2L: `FAULT_CURED` nếu ở cả ba tập `K012@best` lạc nhiều hơn `WIDE@best` từ 10 điểm, và `WIDE@best` viết nhầm chữ ≤ 2%, lạc không quá bản gốc cộng 2 điểm, JointAcc cao hơn ở cả ba tập, JointAcc A–D không kém quá 3 điểm.

**Luật 3, câu cặp với X/Y/Z và 1/2/3.** Cũng luật đó, nay đủ ba tập cho Mistral-7B. Mistral-7B chưa nén dưới cổng 45 ở câu cặp, nên ở đó chỉ xét chuyện viết nhầm và lạc.

Bản gốc phải có JointAcc A–D ≥ 45 và lạc ≤ 10% thì mới xét luật 1.

## Điểm dừng

Sau hai lượt đầu (Qwen3-4B, tập 1009, khoảng 40 phút), hai tập còn lại của Qwen3-4B chỉ chạy nếu: bản `K012@best` chọn D không quá một nửa bản gốc, bản `WIDE@best` trúng D cao hơn ít nhất 10 điểm, và JointAcc không kém quá 3 điểm.

Mistral-7B chạy trong mọi trường hợp, vì sáu lượt đó còn trả lời câu 3 ở trên.

Bản gốc phải trả lời câu cặp trùng W2L ít nhất 99,5%, không thì dừng. Các bản nén đã có trong W2L được so lại và báo tỉ lệ trùng, không phải điều kiện dừng.

## Dự đoán, ghi trước khi chạy

- **Điểm dừng đạt:** khoảng 78%.
- **Luật 1:** Qwen3-4B `LOST_AND_KEPT` khoảng 65%, Mistral-7B khoảng 62%. Chung: `BOTH` 45%, `ONE` 37%, `NO` 18%. Lý do tin: với AutoRound, bản nén theo cách thường làm chỉ còn viết A, B, C ở mọi loại câu hỏi đã thử, kể cả câu hỏi yes/maybe/no. Lý do ngờ: câu đọc hiểu khác hẳn câu cặp, và Qwen3-4B với LoaQ-R không mất D.
- **JointAcc A–D `BETTER`:** Qwen3-4B khoảng 65%, Mistral-7B khoảng 50%. Ở W2H, Mistral-7B có lại D nhưng mất một phần ở chữ khác, nên tổng chỉ hơn 2,3 điểm.
- **Luật 2 `FAULT_CURED`:** Qwen3-4B khoảng 75%, Mistral-7B khoảng 72%.
- **Luật 3 `FAULT_CURED`:** Mistral-7B khoảng 88%.

Nếu luật 1 ra `NO` thì phải nói: với chữ A–D bình thường, chưa thấy lỗi ở công cụ chính thức. Dấu hiệu của W2H khi đó chỉ là chuyện riêng của LoaQ-R trên Mistral-7B.

## Thời gian, ước lượng từ W2L và W2H

Qwen3-4B khoảng 20 phút một lượt, sáu lượt khoảng 2 giờ. Mistral-7B khoảng 43 phút một lượt, sáu lượt khoảng 4,3 giờ. Cộng hai bản gốc: khoảng 6,5 giờ. Dừng sớm thì còn khoảng 5,1 giờ.

## Giới hạn

Một công cụ, một công thức, 2 bit, hai mô hình, một bộ câu bốn đáp án. Câu mẫu và câu hỏi là hai loại bài khác nhau, nên cả hai bản nén đều có thể kém bản gốc nhiều ở JointAcc; luật 1 chỉ xét chữ D. Trong tập xáo có W và 4, nên W/X/Y/Z và 1/2/3/4 không mới hoàn toàn. Hai mô hình có thể đã thấy Belebele khi huấn luyện. Đây không phải tập xác nhận V6, tập đó vẫn để dành.
