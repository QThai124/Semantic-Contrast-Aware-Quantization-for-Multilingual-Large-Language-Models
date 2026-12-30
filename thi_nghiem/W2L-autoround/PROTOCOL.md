# Giao thức W2L: chữa nốt chỗ công cụ chính thức chưa đạt, và thử cả công thức nó khuyên dùng

> Bản chép có sửa vài câu chữ. Luật, ngưỡng, thông số và dự đoán giữ nguyên. SHA-256 của bản gốc đã khóa: `fd48ad8c64f03916515ffa33a32f44155b42129ef19c5be3e8e223b2147941c9`.

Chốt ngày 28/12/2026, sau khi đọc W2J và trước mọi lượt của gói này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

W2J dùng AutoRound 0.17.0, bản phát hành, 2 bit. Xáo chữ in hoa đưa lỗi viết nhầm chữ trên Qwen từ 100% về 0%, nhưng còn hai chỗ hở.

**Chỗ hở 1: chưa đạt luật đã khóa.** Luật ra `NOT_CURED`, vì còn 2,3% câu trả lời ngoài ký hiệu cho sẵn (giới hạn 2,0%). Đọc lại câu trả lời của W2J thì thấy:

- Phần còn sót chỉ có ở câu dùng **chữ số** 1/2/3 (5,1; 1,9; 6,9%), không có ở X/Y/Z.
- Khi hỏi bằng **từ** yes/maybe/no, Qwen chưa nén viết đúng từ ở 100% câu. Hiệu chuẩn bằng A/B/C thì nó viết A, B hoặc C ở 99,9–100% câu. Hiệu chuẩn bằng chữ in hoa ngẫu nhiên thì 52% là đúng từ nhưng viết hoa ("Yes"), 28% là một chữ "M", 19% là "The", chỉ 1,9% đúng từ đã cho.

Cả hai đều khớp với một cách giải thích: mô hình 2 bit thuộc luôn thứ không bao giờ đổi trong tập hiệu chuẩn. Ở tập xáo của W2J, thứ đó là "đáp án là **một chữ in hoa**". Vậy phải đổi cả loại ký hiệu. Đây là giả thuyết rút ra sau khi xem dữ liệu, nên phải kiểm bằng lượt mới.

**Chỗ hở 2: công thức.** W2J dùng công thức mặc định (200 bước). Tài liệu của chính AutoRound khuyên công thức khác cho 2 bit: `auto-round-best` với thuật toán `auto_round_v2` (1000 bước, có tìm hệ số ban đầu). Người phản biện sẽ hỏi: dùng đúng công thức được khuyên thì còn lỗi không? W2J chưa trả lời được.

## Câu hỏi

1. Xáo cả loại ký hiệu thì công cụ chính thức đã đạt luật của W2J chưa?
2. Khi đó hỏi bằng yes/maybe/no có dùng được không?
3. Văn bản thường, loại dữ liệu công cụ dùng khi người dùng không đưa gì, cho kết quả thế nào so với câu hỏi có xáo?
4. Với công thức được khuyên dùng cho 2 bit: cách hiệu chuẩn thường làm có còn hỏng không, xáo có chữa được không, và độ đúng có cao hơn không?

## 17 lượt nén, bốn chặng

Công cụ là bản phát hành, cấu hình `W2A16`, lô 8, seed 42, không sửa dòng nào. Ba tập hiệu chuẩn (seed 1009, 1031, 1201) và cách chấm như W2J.

| Chặng | Lượt | Ước lượng |
|---|---|---|
| 1 | Tập 1009: `WIDE` trên Qwen và Mistral; `K012@best`, `WIDE@best` trên Qwen. Sau đó **tự chấm điểm dừng** | khoảng 1 giờ |
| 2 | Bốn lượt đó trên hai tập còn lại | khoảng 2 giờ |
| 3 | `TEXT` trên Qwen, ba tập | khoảng 1,7 giờ |
| 4 | `K012@best`, `WIDE@best` trên Mistral, tập 1009 | khoảng 1,6 giờ |

| Tên | Dữ liệu hiệu chuẩn |
|---|---|
| `K012` | Cách thường làm: câu hỏi của bài, A/B/C, một thứ tự nghĩa. Đúng từng token như W2G và W2J |
| `WIDE` | Đúng các câu hỏi đó, ba mã nhãn thay phiên. Mỗi câu chọn một loại trong sáu loại ký hiệu, rồi chọn ba ký hiệu của loại đó |
| `TEXT` | 128 đoạn C4 dài 2048 token (nửa tiếng Anh, nửa tiếng Việt), đúng số đoạn và độ dài mặc định của công cụ, không có câu hỏi nào |

Đuôi `@best` là công thức được khuyên dùng: `recipe="auto-round-best"`, `alg_configs="auto_round_v2"`, 1000 bước, bước học 0,002 do công cụ tự tính. Không có đuôi là công thức mặc định: 200 bước, bước học 0,005. Chương trình đọc lại thông số thật từ công cụ, sai thì dừng.

Sáu loại ký hiệu: chữ in hoa A–W, chữ thường a–w, chữ số 4–9, chữ Hy Lạp, mười từ chỉ màu viết thường, mười từ đó viết hoa. **X, Y, Z, 1, 2, 3, yes, maybe, no không có trong bất kỳ tập nào.** Chương trình tự kiểm: cùng mã viết đề phải ra lại đúng từng token hai tập `CYC` và `MULTI` của W2G.

`TEXT` chỉ chạy trên Qwen, vì Mistral chưa nén dưới cổng 45 nên không xét JointAcc được. Mặc định của công cụ là tập pile-10k (chủ yếu tiếng Anh). Ở đây dùng C4 Anh–Việt đã có sẵn trên máy, nên phải gọi là "loại dữ liệu mặc định", không phải "dữ liệu mặc định".

Các lượt `K012`, `CYC`, `MULTI` với công thức mặc định là của W2J, đọc từ `old/`, ghim bằng SHA-256. Việc đầu tiên là chạy lại bản chưa nén: trùng đáp án W2J dưới 99,5% thì dừng.

## Điểm dừng sau chặng 1

Sau bốn lượt của tập 1009, gói so với `MULTI` của W2J **trên cùng tập đó** và chỉ chạy tiếp nếu đạt cả năm điều:

1. `WIDE`, cả hai mô hình: viết nhầm chữ ≤ 2%, và lạc trên X/Y/Z cùng 1/2/3 không nhiều hơn `MULTI` quá 1 điểm.
2. `WIDE`, Qwen: JointAcc không kém `MULTI` quá 3 điểm, cả trên ký hiệu mới lẫn trên A/B/C.
3. `K012@best` lạc nhiều hơn `WIDE@best` ít nhất 10 điểm. Không đạt nghĩa là công thức khuyên dùng tự hết lỗi, và cách trình bày ý tưởng phải đổi trước khi tốn thêm giờ máy.
4. `WIDE@best`: như điều 1.
5. `WIDE@best`: như điều 2.

Không đạt thì gói tự dừng, vẫn xuất kết quả bốn lượt đó, và bốn luật dưới đây không được chấm.

## Luật

**Luật 1, đúng luật của W2J**, thay `MULTI` bằng `WIDE`. *Chữa được* khi: viết nhầm chữ ≤ 2%; trả lời ngoài ký hiệu cho sẵn không quá BF16 cộng 2 điểm; JointAcc với X/Y/Z và 1/2/3 cao hơn `CYC` ở cả ba tập; JointAcc A/B/C không kém `CYC` quá 3 điểm. Hai điều cuối chỉ xét khi BF16 ≥ 45. Chung: `CURED` nếu cả hai mô hình đạt, `PARTLY` nếu một, `NOT_CURED` nếu không.

**Luật 2, hỏi bằng yes/maybe/no.** Chỉ xét khi bản chưa nén trả lời ngoài ba từ này ≤ 10% (Mistral chưa nén là 96,5% vì nó viết hoa, nên sẽ là `UNREADABLE`). `WORKS`: `WIDE` không quá BF16 cộng 2 điểm và JointAcc cao hơn `CYC` ở cả ba tập. `LESS`: chưa đạt nhưng ít lạc hơn `MULTI` ở cả ba tập. Còn lại `NO`. Tính nghiêm: "Yes" không được tính là "yes". Bản không phân biệt hoa thường được báo kèm, không có luật.

**Luật 3, câu hỏi có xáo so với văn bản thường.** JointAcc của `WIDE` trừ `TEXT`, riêng cho ký hiệu mới và cho A/B/C. `SHUFFLED_BETTER`: hơn từ 3 điểm và hơn ở cả ba tập. `TEXT_BETTER`: ngược lại. `ALIKE`: chênh dưới 3 điểm. Còn lại `UNCLEAR`.

**Luật 4, công thức được khuyên dùng (Qwen, ba tập).** `FAULT_CURED`: ở cả ba tập `K012@best` lạc nhiều hơn `WIDE@best` từ 10 điểm, và `WIDE@best` đạt luật 1 khi so với `K012@best`. `FAULT_NOT_CURED`: có lỗi như vậy nhưng chưa đạt luật 1. `NO_FAULT`: `K012@best` lạc không quá BF16 cộng 2 điểm. Còn lại `UNCLEAR`. Kèm theo: JointAcc của `WIDE@best` trừ `WIDE`, `BETTER` nếu hơn từ 3 điểm và hơn ở cả ba tập. Mistral chỉ có một tập nên chỉ báo số, ghi `ONE_SET`, không có kết luận.

## Bằng chứng thử nhỏ trên laptop

Tối 28/12 nhóm viết lại công thức mặc định của AutoRound cho Qwen3-0.6B và thử `WIDE` trước khi chạy gói này: hai bài, mỗi bài ba tập hiệu chuẩn, tiêu chí ghi trước. Đây không phải công cụ chính thức, và mô hình nhỏ hơn bảy lần.

| Câu trả lời lạc, % | Bản chưa nén | `MULTI` | `WIDE` | `TEXT` |
|---|---|---|---|---|
| Câu cặp, X/Y/Z | 8,5 | 73,9 | 29,1 | không thử |
| Câu cặp, 1/2/3 | 0,4 | 100,0 | 15,4 | không thử |
| Câu cặp, yes/maybe/no | 0,0 | 100,0 | 0,0 | không thử |
| Đọc hiểu, W/X/Y/Z | 4,0 | 33,5 | 21,7 | 96,0 |
| Đọc hiểu, 1/2/3/4 | 0,0 | 99,9 | 1,1 | 100,0 |
| Đọc hiểu, A/B/C/D | 58,6 | 28,1 | 42,7 | 42,2 |

**Phép thử này chỉ là dấu hiệu, không phải bằng chứng.** Có ba điều đặt trước mà nó phải lặp lại được từ mô hình lớn, và nó chỉ lặp lại được hai: khi hỏi yes/maybe/no, mô hình nhỏ viết "Based" hoặc "The" chứ không viết A, B, C như Qwen3-4B. Dấu hiệu cùng hướng ở cả sáu tập: `WIDE` lạc ít hơn `MULTI` ở ký hiệu mới, và khi bắt chọn thì đúng ngang nhau (21,3 so với 21,4%). Hai điều cần để ý trên mô hình lớn: lỗi với chữ cái chỉ giảm một phần, và ở A/B/C/D `WIDE` lạc nhiều hơn `MULTI`.

Phần thử công thức được khuyên dùng chưa có số lúc chốt giao thức này.

## Dự đoán, ghi trước khi chạy

- **Điểm dừng:** đạt cả năm điều khoảng 60%. Riêng từng điều: 1 khoảng 82%, 2 khoảng 85%, 3 khoảng 92%, 4 khoảng 85%, 5 khoảng 90%.
- **Luật 1:** Qwen đạt khoảng 78%, Mistral khoảng 82%. Chung `CURED` 65%, `PARTLY` 30%, `NOT_CURED` 5%.
- **Luật 2 trên Qwen:** `WORKS` 60%, `LESS` 36%, `NO` 4%.
- **Luật 3 trên Qwen:** `SHUFFLED_BETTER` khoảng 82% với ký hiệu mới và 75% với A/B/C. Ở 2 bit, văn bản thường làm hỏng nhiều cả với LoaQ-R (W2E) lẫn trong phép thử nhỏ. Nhưng ở đây văn bản nhiều hơn và mô hình lớn hơn, nên có thể khác.
- **Luật 4 trên Qwen:** `FAULT_CURED` 70%, `FAULT_NOT_CURED` 18%, `NO_FAULT` 4%, `UNCLEAR` 8%. Lý do nghĩ rằng lỗi vẫn còn: nhiều bước hơn nghĩa là khớp với tập hiệu chuẩn kỹ hơn, mà tập đó chỉ có A/B/C.
- **Độ đúng của công thức khuyên dùng so với mặc định:** `BETTER` ở ký hiệu mới khoảng 60%. Theo bảng của tác giả AutoRound (2 bit, nhóm 64, bài khác), nó tăng độ đúng trung bình 5,6 điểm trên Qwen3-8B và 7,2 điểm trên Llama-3.1-8B.
- Nếu luật 3 ra `TEXT_BETTER` thì phải nói rõ: với công cụ này, cứ dùng văn bản thường, và ý tưởng xáo nhãn chỉ cần khi hiệu chuẩn bằng câu hỏi của bài. Nếu luật 4 ra `NO_FAULT` thì phải nói: lỗi chỉ có ở công thức mặc định.

## Giới hạn

Một công cụ, hai công thức, 2 bit, bài NLI, hai mô hình. Câu hỏi kiểm là tập dev đã mở, cùng câu với W2J, không phải tập xác nhận V6. `WIDE` có chữ số và từ trong kho, nên 1/2/3 và yes/maybe/no là *ký hiệu* mới nhưng không phải *loại* mới. Không so hơn kém giữa AutoRound và LoaQ-R. `WIDE` và `WIDE@best` khác nhau cả số bước, thuật toán và hệ số ban đầu, nên không biết phần nào tạo ra chênh lệch.
