# Giao thức W2O: cho chữ sẽ dùng vào kho xáo có chữa nốt hai bài phụ không?

Viết ngày 29/12/2026, khi W2N đang chạy và trước mọi lượt của gói này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Vì sao có gói này

Xáo nhãn đã chữa được bài chính (câu cặp NLI). Hai bài phụ thì chưa đạt luật "chữa được":

- **`mc`, chọn câu chắc chắn đúng** (W2G): Mistral-7B còn 14,8% câu trả lời lạc, bản gốc 0,8%.
- **`bele`, đọc hiểu Belebele** (W2H): Mistral-7B còn 10,1%, bản gốc 0%.

Xem lại số đã lưu thì câu lạc nằm gần hết ở **những chữ không có trong kho xáo**. Kho của hai gói đó là A–W và A–V, còn đề kiểm hỏi bằng X/Y/Z và W/X/Y/Z:

| Mistral-7B, LoaQ-R 2 bit, có xáo | Chữ ngoài kho | A/B/C(/D) |
|---|---|---|
| `mc` | 22,1; 39,2; 26,8 | 0,0; 0,0; 0,1 |
| `bele` | 23,0; 13,9; 22,1 | 0,1; 0,0; 0,0 |

Thử nhỏ trên Qwen3-0.6B trưa 29/12: thêm W, X, Y, Z vào kho thì câu lạc ở bốn chữ này giảm từ 73,7% xuống 1,9%. Mô hình nhỏ chỉ để chọn hướng, nên cần kiểm trên hai mô hình thật.

## Thay đổi đúng một thứ

Kho chữ: A–W (`mc`) và A–V (`bele`) thành **A–Z**. Tên lượt mới là `MULTI26`.

Câu hỏi, thứ tự câu, chuỗi số ngẫu nhiên, số token, thuật toán nén và cách chấm giữ nguyên như W2G và W2H. Chương trình tự chứng minh: cùng mã đó với kho cũ phải ra lại tệp của W2G và W2H, đúng từng byte. Tập câu mẫu chỉ có câu hỏi, không có đáp án.

## Các lượt, tất cả LoaQ-R 2 bit, nhóm 128

| Phần | Lượt |
|---|---|
| Hai bản gốc trả lời lại cả hai bài | 2 |
| Nén lại một lượt W2G (Mistral-7B, `mc`, tập 1277) và một lượt W2H (Qwen3-4B, `bele`, tập 1) với kho cũ | 2 |
| `MULTI26`: 2 bài × 2 mô hình × 3 tập, Mistral-7B trước | 12 |

Bốn lượt đầu phải trùng câu trả lời đã lưu ít nhất 99,5%, không thì dừng. Nhờ vậy các bản nén cũ (`CYC`: chữ cố định, `MULTI`: kho cũ) dùng để so được mà không phải chạy lại.

**Điểm dừng, sau khoảng 25 phút.** Sau lượt đầu của mỗi bài trên Mistral-7B: bài nào mà câu lạc ở các chữ ngoài kho cũ không giảm còn một nửa thì bài đó dừng hẳn.

## Luật

"Lạc": chữ mô hình tự viết ra không phải ký hiệu đề cho. Mọi số là phần trăm, trung bình ba tập.

**Luật 1, riêng các chữ ngoài kho cũ.** Mỗi ô là một bài trên một mô hình:
- `NOTHING_TO_CURE`: kho cũ vốn đã không quá bản gốc cộng 2 điểm.
- `GONE`: với kho A–Z, câu lạc không quá bản gốc cộng 2 điểm, và giảm ở mọi tập từng quá mức đó.
- `LESS`: chưa tới mức đó nhưng giảm ở mọi tập từng quá mức, và còn không quá một nửa. Còn lại là `STAYS`.

Chung: `YES` nếu mọi ô có lỗi đều `GONE`, `PARTLY` nếu một phần, `NO` nếu không ô nào.

**Luật 2, cả bài phụ.** Giữ các điều kiện của W2G và W2H, tính trên chữ lạ và chữ số gộp lại. `CURED` khi đủ cả bốn:
- Viết nhầm chữ ≤ 2%.
- Lạc không quá bản gốc cộng 2 điểm.
- JointAcc ký hiệu mới cao hơn cách dùng chữ cố định ở cả ba tập.
- JointAcc A/B/C(/D) không kém chữ cố định quá 3 điểm.

Có một chỗ nói rõ lại, vì luật W2H có lỗi: tập nào mà chữ cố định không gây lỗi (lạc không quá bản gốc cộng 2 điểm) thì không có gì để tăng, nên ở tập đó JointAcc chỉ cần không kém quá 3 điểm. Chỗ này sửa sau khi đã xem số của W2H và trước khi có số nào của gói này.

**Không có luật:** chữ số tính từ token đầu tiên. Với Mistral-7B, W2G và W2H viết sẵn dấu cách trước chữ số, nên không biết mô hình có tự viết tới đó không. Lần này đo thêm chỗ đó, nhưng chỉ có ở lượt mới và bản gốc.

## Được nói gì

| Kết quả | Được nói |
|---|---|
| `YES` | Cho mọi ký hiệu sẽ dùng vào kho xáo thì hai mô hình không còn trả lời lạc ở các ký hiệu đó, ở cả hai bài phụ |
| `PARTLY` | Chỉ nói cho ô đạt |
| `NO` | Rút lại lời giải thích "do chữ nằm ngoài kho" |

Dù kết quả thế nào, gói này **không** nói gì về chữ chưa từng có trong kho: X, Y, Z nay đã ở trong kho.

## Dự đoán, ghi trước khi chạy

- **Điểm dừng:** mỗi bài khoảng 91% được chạy tiếp.
- **Luật 1:** `mc` trên Mistral-7B `GONE` 80%, `bele` trên Mistral-7B 72%, `mc` trên Qwen3-4B 82%. Chung: `YES` 52%, `PARTLY` 38%, `NO` 10%.
- **Luật 2, `CURED`:** `mc` Mistral-7B 78%, `bele` Mistral-7B 55%, `mc` Qwen3-4B 70%, `bele` Qwen3-4B 80%. Đủ cả bốn ô khoảng 30%, ít nhất ba ô khoảng 62%. Ô khó nhất là `bele` Mistral-7B: ở W2H, xáo nhãn làm A/B/C/D kém 2,1 điểm [−10,5; +6,3], sát ngưỡng 3 điểm, và thêm chữ vào kho không sửa được chỗ này.

## Thời gian, tính từ W2G và W2H

Qwen3-4B khoảng 2,7 phút một lượt, Mistral-7B khoảng 5,5 phút. Cả gói khoảng 65 phút.

## Giới hạn

- Một thuật toán (LoaQ-R), hai mô hình, ba tập câu mẫu. Hai bài đều là trắc nghiệm.
- Câu hỏi kiểm đã mở ở W2G và W2H, và ý tưởng này ra đời sau khi xem số ở đó. Vì vậy đây là phép kiểm một nguyên nhân, không phải bằng chứng trên câu hỏi mới.
- Hai mô hình có thể đã thấy Belebele khi huấn luyện.
- Đây không phải tập xác nhận V6, tập đó vẫn để dành.
