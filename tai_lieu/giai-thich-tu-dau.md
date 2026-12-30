# Giải thích từ đầu

Dành cho người chưa biết gì về nén mô hình ngôn ngữ. Đọc hết khoảng 15 phút. Số liệu đầy đủ nằm ở [ket_qua/README.md](../ket_qua/README.md).

| Mục ở đây | Trang slide |
|---|---|
| 2. Năm khái niệm cần biết | 2, 5, 8, 9 |
| 3. Bài kiểm tra và cách chấm | 11, 12 |
| 4. Lỗi | 3, 6, 14, 15 |
| 5. Cách chữa | 4, 7 |
| 6. Vì sao cách này chữa được | 10, D13 |
| 7. Thí nghiệm được làm thế nào | 13, D7, D14 |

## 1. Cả bài trong một phút

- **Bối cảnh.** Mô hình ngôn ngữ rất nặng, nên người ta nén lại để chạy được trên máy nhỏ hơn. Bài này xét mức nén mạnh: mỗi trọng số chỉ còn 2 bit, tức chỉ còn 4 giá trị.
- **Lỗi.** Thuật toán nén cần xem trước vài trăm câu mẫu. Nếu câu mẫu nào cũng dùng đáp án A, B, C thì mô hình nén xong cứ viết A, B, C, kể cả khi đề cho X, Y, Z.
- **Cách chữa: xáo nhãn.** Mỗi câu mẫu dùng ba ký hiệu khác nhau, và thứ tự nghĩa của ba ký hiệu cũng thay đổi.
- **Kết quả.** Khi nén bằng AutoRound 2 bit với 1.000 bước và dùng nhãn cố định, Qwen3-4B và Llama-SEA-LION-8B viết nhầm chữ ở 100% số câu, Mistral-7B ở 99,8% trên đề X/Y/Z và 1/2/3. Sau khi xáo nhãn, tỷ lệ này về 0% trên cả ba mô hình. Cả hai cách đều dùng 768 câu mẫu mỗi lượt.
- **Còn thiếu.** Mô hình nén vẫn trả lời kém bản gốc, nhất là ở câu đọc hiểu.

## 2. Năm khái niệm cần biết

**Mô hình ngôn ngữ** là chương trình đoán chữ tiếp theo. Cho nó đoạn "Thủ đô của Việt Nam là", nó đoán tiếp "Hà Nội". Trả lời câu hỏi cũng là đoán chữ tiếp theo, lặp lại nhiều lần.

**Token** là mảnh chữ nhỏ nhất mà mô hình đọc và viết: một từ, một phần của từ, hoặc một chữ cái. Bài này chấm bằng token **đầu tiên** mô hình viết ra.

**Trọng số** là những con số bên trong mô hình, quyết định nó đoán gì. Qwen3-4B có khoảng 4 tỷ trọng số, Mistral-7B khoảng 7 tỷ.

**Nén 2 bit** (lượng tử hóa) là làm tròn từng trọng số về một trong 4 mức cho sẵn. Bản gốc dùng 16 bit cho mỗi trọng số, tức khoảng 65 nghìn mức. Ví dụ với bốn mức −0,6; −0,3; 0 và 0,3:

| Trọng số gốc | 0,31 | −0,12 | 0,05 | −0,48 | 0,22 | −0,27 |
|---|---|---|---|---|---|---|
| Sau khi nén | 0,3 | 0 | 0 | −0,6 | 0,3 | −0,3 |

Qwen3-4B nặng khoảng 8 GB, nén xuống 2 bit còn khoảng 1,8 GB. Phần được nén nhỏ đi 6,9 lần, còn bảng từ vựng nặng 0,8 GB vẫn giữ 16 bit.

**Hiệu chuẩn** là bước cho thuật toán nén xem trước vài trăm câu mẫu. Chẳng hạn, AutoRound so sánh tín hiệu đầu ra của từng khối trong mô hình gốc với khối đang nén, rồi điều chỉnh cách làm tròn để giảm chênh lệch. Vì đã có tín hiệu của bản gốc để đối chiếu, nhóm không cần đưa đáp án đúng vào câu mẫu.

**Ví dụ để nhớ.** Bạn phải chuyển sang căn phòng nhỏ hơn nhiều. Người dọn nhà theo dõi bạn một tuần rồi quyết định giữ món nào. Nếu tuần đó không mưa, cái ô bị bỏ lại. Tập hiệu chuẩn chính là tuần theo dõi đó: thứ gì không xuất hiện trong tuần thì dễ mất.

## 3. Bài kiểm tra và cách chấm

**Bài chính là suy luận câu cặp (NLI).** Mô hình đọc một câu cho trước, gọi là tiền đề, và một câu cần xét, gọi là giả thuyết. Nó phải nói giả thuyết có quan hệ gì với tiền đề. Ví dụ với tiền đề "Lan đang đọc sách trong thư viện":

| Giả thuyết | Quan hệ đúng |
|---|---|
| Lan đang ở trong thư viện | Suy ra được |
| Lan sắp có bài kiểm tra | Không rõ |
| Lan đang bơi ngoài biển | Mâu thuẫn |

Đề quy định mỗi quan hệ ứng với một ký hiệu, chẳng hạn A = suy ra được, B = không rõ, C = mâu thuẫn. Mô hình chỉ được trả lời bằng một ký hiệu. Để biết nó có thật sự đọc đề không, đề kiểm đổi ký hiệu sang X/Y/Z hoặc 1/2/3. Với người đọc, câu hỏi không khó hơn chút nào.

**Bài thứ hai là đọc hiểu Belebele:** đọc một đoạn văn rồi chọn một trong bốn đáp án. Mọi câu đều được hỏi bằng cả tiếng Anh và tiếng Việt.

Có hai cách đọc câu trả lời:

- **Tự viết:** lấy đúng token đầu tiên mô hình viết ra, giống như khi hỏi thật. Đây là cách chấm chính của bài.
- **Ép chọn:** chỉ so điểm của các ký hiệu đề cho rồi lấy ký hiệu cao nhất. Cách này quen dùng nhưng không bao giờ thấy lỗi viết nhầm chữ, vì mô hình không có cơ hội viết chữ khác.

| Con số | Nghĩa |
|---|---|
| Viết nhầm chữ | Phần trăm câu trả lời là một chữ cái đề không cho. Càng thấp càng tốt |
| Trả lời lạc | Phần trăm câu trả lời không phải ký hiệu nào đề cho, gồm cả những từ như "The". Càng thấp càng tốt |
| JointAcc | Phần trăm câu trả lời đúng ở **cả hai** bản Anh và Việt. Lúc nào cũng chọn một chữ thì được 33%, hoặc 25% ở câu bốn đáp án |
| +27,3 [+19,9; +34,7] | Mức tăng trung bình là 27,3 điểm phần trăm. Khoảng tin cậy 95% cho mức tăng trung bình là từ 19,9 đến 34,7 điểm. Nếu khoảng này chứa 0 thì chưa đủ bằng chứng để kết luận có tăng |

## 4. Lỗi: bản nén viết chữ của câu mẫu

Đề cho X = suy ra được, Y = không rõ, Z = mâu thuẫn. Bản gốc trả lời Z. Bản nén 2 bit theo cách thường làm trả lời C, một chữ không có trong đề. C đứng thứ ba trong A, B, C, giống như Z trong X, Y, Z.

Ba điều cần nắm:

1. **Chữ viết nhầm thay đổi theo câu mẫu.** Trong [thí nghiệm W2G](../ket_qua/W2G.md), nhóm nén Mistral-7B bằng LoaQ-R và giữ nguyên đề kiểm tra. Khi thay A/B/C trong câu mẫu bằng K/P/R, mô hình viết K, P hoặc R ở 37,2% số câu và không lần nào viết A, B hoặc C.
2. **Không đổi ký hiệu cũng gặp lỗi.** Hỏi câu bốn đáp án A/B/C/D bình thường, bản nén theo cách thường làm gần như không bao giờ chọn D: 0 lần trên Qwen3-4B, 2 lần trên Mistral-7B và 4 lần trên Llama-SEA-LION-8B, trong 6.372 câu trả lời của mỗi mô hình, dù D đúng ở một phần tư số câu.
3. **Ép chọn có thể che mất lỗi.** Giả sử đề cho X, Y, Z và đáp án đúng là Z. Mô hình cho C điểm cao nhất, tiếp theo là Z. Nếu chỉ xét X, Y, Z thì câu này vẫn được tính đúng, dù khi tự trả lời mô hình sẽ viết C. Với nhãn cố định và đề dùng ký hiệu mới, JointAcc khi tự viết làm tròn đến một chữ số thập phân là 0,0% ở cả ba mô hình. Khi ép chọn, JointAcc đạt 40,7% trên Qwen3-4B, 38,7% trên Mistral-7B và 36,9% trên Llama-SEA-LION-8B.

## 5. Cách chữa: xáo nhãn

| Cách làm | Câu mẫu 1 | Câu mẫu 2 | Câu mẫu 3 |
|---|---|---|---|
| **Thường làm** | A = suy ra được, B = không rõ, C = mâu thuẫn | như câu 1 | như câu 1 |
| **Xáo nhãn** | K = suy ra được, T = không rõ, M = mâu thuẫn | gold = không rõ, green = mâu thuẫn, blue = suy ra được | 9 = mâu thuẫn, 6 = suy ra được, 5 = không rõ |

Xáo nhãn gồm hai phần:

- **Đổi ký hiệu.** Câu này dùng chữ in hoa, câu khác dùng số, câu khác nữa dùng từ. Phần này chữa lỗi viết nhầm chữ.
- **Đổi thứ tự nghĩa.** Ký hiệu đầu tiên lúc thì là "suy ra được", lúc thì là "mâu thuẫn". Phần này giúp mô hình đọc đúng ký hiệu nào mang nghĩa nào.

Vẫn đúng các câu cũ, vẫn 768 câu, không cần đáp án và không phải sửa thuật toán nén. Thư viện [xao_nhan](../xao_nhan) làm đúng việc này.

## 6. Vì sao cách này chữa được

1. Thuật toán nén chỉ lo sao cho mô hình xử lý các câu mẫu gần giống như cũ.
2. Nếu câu mẫu nào cũng cho A, B, C, thuật toán không bao giờ thấy ký hiệu thay đổi. Khả năng "xem đề đang cho ký hiệu nào" có hỏng thì nó cũng không biết.
3. Với 2 bit, mỗi trọng số chỉ có 4 mức nên sai số lớn, và phần không được trông chừng dễ hỏng hẳn. Với 3 bit, sai số nhỏ hơn và lỗi nhẹ hẳn.
4. Khi ký hiệu thay đổi giữa các câu mẫu, thuật toán có thêm cơ hội phát hiện chênh lệch giữa tín hiệu của bản nén và bản gốc để điều chỉnh cách làm tròn.

Có thể nhìn thẳng vào bên trong mô hình. Lấy hai câu hỏi chỉ khác nhau một thứ, đo xem tín hiệu bên trong khác nhau bao nhiêu, mức của bản gốc là 100%:

| Phần còn giữ được: cách thường làm → xáo nhãn | Qwen3-4B | Mistral-7B | Llama-SEA-LION-8B |
|---|---|---|---|
| Chỉ đổi chữ đáp án | 8% → 76% | 13% → 82% | 35% → 82% |
| Chỉ đổi nội dung câu | 76% → 67% | 80% → 72% | 71% → 57% |

Cách thường làm giữ được nội dung nhưng mất phần nhìn xem đề cho chữ nào. Xáo nhãn trả lại phần nhìn chữ, đổi lại phần nội dung giảm một ít. Phép đo này giúp hiểu lỗi, nhưng không dùng để báo trước lỗi được.

## 7. Thí nghiệm được làm thế nào

Mỗi phép so sánh chỉ khác nhau đúng một thứ là câu mẫu. Mô hình, thuật toán nén và đề kiểm giữ nguyên.

1. Lấy một mô hình gốc 16 bit.
2. Nén nó xuống 2 bit hai lần: một lần với câu mẫu A/B/C, một lần với câu mẫu đã xáo nhãn.
3. Hỏi cả ba bản cùng một bộ đề, rồi đếm số câu viết nhầm chữ và số câu đúng.
4. Làm lại với các bộ câu mẫu khác, vì kết quả có phần may rủi tùy câu mẫu được chọn.
5. So với luật chấm đã khóa từ trước khi chạy.

| Mô hình | Là gì |
|---|---|
| Qwen3-4B | Mô hình công khai của Alibaba, bản Qwen3-4B-Instruct-2507 |
| Mistral-7B | Mô hình công khai của Mistral AI, bản Mistral-7B-Instruct-v0.3 |
| Llama-SEA-LION-8B | Mô hình công khai của AI Singapore, bản Llama-SEA-LION-v3-8B-IT, dựng trên Llama 3.1 8B và học thêm các tiếng Đông Nam Á |
| Qwen, Mistral của nhóm | Hai mô hình đầu, được nhóm tinh chỉnh thêm cho bài câu cặp Anh–Việt |

| Thuật toán nén | Là gì |
|---|---|
| GPTQ | Làm tròn từng cột trọng số, rồi chỉnh các cột còn lại để bù phần sai |
| GPTAQ-R | Cải tiến GPTQ: bù cả phần sai do các lớp trước gây ra |
| LoaQ-R | Đi thêm một bước: bù cả phần sai tích lại trên đường đi chính của tín hiệu qua các lớp |
| ACBQ-R | Chia mỗi khối của mô hình thành hai phần để nén, và giữ cho các khối khớp nhau |
| AutoRound | Công cụ chính thức của Intel, dùng nguyên bản 0.17.0, không sửa dòng nào |

Đuôi "-R" nghĩa là nhóm tự viết lại theo bài báo, nên có thể chưa tốt bằng bản của tác giả.

| Mục | Giá trị |
|---|---|
| Tập hiệu chuẩn | 128 tiền đề × 3 giả thuyết × 2 ngôn ngữ = 768 câu. Bản trộn: 552 câu cặp và 216 câu đọc hiểu |
| Đề câu cặp cho mỗi bộ ký hiệu | 200 tiền đề × 3 giả thuyết × 3 thứ tự nghĩa × 2 ngôn ngữ = 3.600 câu |
| Đề đọc hiểu cho mỗi bộ ký hiệu | 531 câu Belebele × 2 vị trí của đáp án đúng × 2 ngôn ngữ = 2.124 câu |
| Kiểu nén | 2 bit, cứ 128 trọng số dùng chung một bộ mức |
| Máy | Một card RTX 5090, 32 GB |

**Khóa luật trước khi chạy.** Thế nào là "bị lỗi" và thế nào là "chữa được" được viết sẵn rồi khóa bằng mã băm: sửa một chữ trong tệp là mã đổi. Nhờ vậy không ai đổi được luật sau khi thấy số. Mỗi thư mục trong [thi_nghiem](../thi_nghiem) có luật của gói đó, ở tệp `PROTOCOL.md`. "Chữa được" cần đủ bốn điều, câu chữ chính xác nằm ở từng gói:

- viết nhầm chữ còn 2% trở xuống;
- trả lời lạc không quá bản gốc cộng 2 điểm;
- JointAcc với ký hiệu mới tăng ở mọi bộ câu mẫu;
- JointAcc với A/B/C không giảm quá 3 điểm.

## 8. Bảng thuật ngữ

| Từ | Nghĩa |
|---|---|
| Lượng tử hóa (quantization) | Tên kỹ thuật của việc nén bằng cách làm tròn trọng số |
| PTQ | Lượng tử hóa sau khi mô hình đã học xong, không dạy lại |
| BF16 | Kiểu số 16 bit của bản gốc. Trong bảng số, BF16 là bản chưa nén |
| Hiệu chuẩn (calibration) | Cho thuật toán nén xem trước câu mẫu để chọn cách làm tròn |
| Damping | Mức hãm, giúp phép tính khi nén ổn định hơn và bớt phụ thuộc vào câu mẫu |
| Bộ câu mẫu, seed | Một lần bốc ngẫu nhiên câu mẫu. Số như 1009 hay 1031 là tên của lần bốc đó |
| NLI, XNLI | Bài suy luận câu cặp, và bộ đề nhiều ngôn ngữ dùng cho bài này |
| Belebele | Bộ đề đọc hiểu trắc nghiệm bốn đáp án, có tiếng Anh và tiếng Việt |
| C4 | Bộ văn bản lấy từ web, thường dùng để hiệu chuẩn |
| Độ rối (perplexity) | Mô hình bất ngờ tới đâu trước văn bản thường. Càng thấp càng tốt |
