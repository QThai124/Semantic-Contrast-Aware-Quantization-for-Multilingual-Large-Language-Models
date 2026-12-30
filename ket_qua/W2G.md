# W2G: vì sao phải xáo nhãn, và thuật toán nén nào bị lỗi

Trên slide: trang 6 (vì sao phải xáo), phụ lục D5 (thuật toán nào bị) và D17 (hai bài toán).

Gói W2F tình cờ cho thấy bản nén 2 bit viết A, B, C cả khi đề không có ba chữ đó. Gói này kiểm lại hiện tượng ấy với luật chốt trước khi chạy, trên hai mô hình công khai, và trả lời ba câu hỏi: lỗi có thật không, chữ viết nhầm từ đâu ra, và những thuật toán nén nào bị.

Chạy trên một RTX 5090 từ 9:35 tới 15:57 ngày 28/12/2026: 66 lượt nén và bốn bản gốc. Thuật toán chính là LoaQ-R, bản nhóm viết lại, nén 2 bit. Luật và ngưỡng được khóa từ lượt đầu, xem [PROTOCOL.md](../thi_nghiem/W2G-vi-sao-xao-nhan/PROTOCOL.md). Mọi bảng đã được tính lại từ câu trả lời gốc trên một máy khác.

Hai loại câu mẫu ở đây đều đã đổi thứ tự nghĩa, chỉ khác nhau ở chữ: loại "chữ cố định" luôn dùng A/B/C, loại "xáo chữ" dùng ba chữ khác nhau trong A–W ở mỗi câu.

## 1. Kết luận theo luật đã khóa

| Câu hỏi | Kết quả |
|---|---|
| Hai mô hình công khai có bị không, xáo chữ có chữa được không? | `PAPER`: cả hai đều bị, cả hai đều chữa được |
| Chữ viết nhầm có phải chữ của câu mẫu không? | Mistral-7B `CALIBRATION_LETTERS`: phải. Qwen3-4B `UNCLEAR`: quá ít lỗi để kết luận |
| Nén 3 bit thì sao? | `NOT_SEEN`: không thấy lỗi với LoaQ-R, hai bộ câu mẫu mỗi mô hình |

## 2. Số chính

Bài câu cặp, LoaQ-R 2 bit, đề dùng X/Y/Z và 1/2/3. Đơn vị %, trung bình sáu bộ câu mẫu (Qwen3-4B) và bốn bộ (Mistral-7B).

| | Qwen3-4B | Mistral-7B |
|---|---|---|
| Viết nhầm chữ, chữ cố định | 19,6 | 82,2 |
| Viết nhầm chữ, **xáo chữ** | **0,0** | **0,4** |
| JointAcc, bản gốc | 54,2 | 42,5 |
| JointAcc, chữ cố định | 34,4 | 4,0 |
| JointAcc, **xáo chữ** | **45,3** | **38,9** |
| JointAcc tăng nhờ xáo chữ | +11,0 [+4,6; +17,3] | +34,9 [+30,2; +39,5] |
| JointAcc khi hỏi bằng A/B/C, thay đổi | −1,9 [−3,1; −0,7] | +0,4 [−0,3; +1,1] |

**Cách chấm ép chọn không thấy lỗi này.** Bắt mô hình chọn trong ba ký hiệu đề cho thì hai loại câu mẫu gần như bằng nhau: 46,0 và 45,3 trên Qwen3-4B, 39,4 và 39,6 trên Mistral-7B. Phần lớn trường hợp mô hình vẫn biết đáp án nằm ở đâu, chỉ viết sai chữ: chữ viết nhầm đứng đúng vị trí mà bản gốc chọn ở 81% số lần trên Qwen3-4B và 70% trên Mistral-7B.

## 3. Chữ viết nhầm đến từ câu mẫu

Giữ nguyên câu hỏi trong câu mẫu, chỉ thay A/B/C bằng K/P/R cố định. Ba bộ câu mẫu, đơn vị %.

| | Viết K/P/R | Viết A/B/C | Cùng ba bộ đó, câu mẫu A/B/C |
|---|---|---|---|
| Mistral-7B | **37,2** (40,1; 36,5; 35,1) | 0,0 | 84,1 |
| Qwen3-4B | 1,4 (0,0; 0,0; 4,3) | 0,0 | 18,2 |

- Đổi chữ trong câu mẫu thì chữ viết nhầm đổi theo. Không lần nào mô hình quay về A/B/C.
- A/B/C gây lỗi nặng hơn K/P/R ở cả hai mô hình. Lỗi nặng nhất khi chữ vừa **cố định** vừa **quen**, đúng như cách A/B/C thường được dùng.

## 4. Thuật toán nào bị

Qwen3-4B, hai bộ câu mẫu, đơn vị %. Mũi tên: chữ cố định → xáo chữ.

| Thuật toán | Viết nhầm chữ | JointAcc |
|---|---|---|
| GPTQ | 15,4 → 0,0 | 32,5 → 37,5 |
| GPTAQ-R | 0,6 → 0,0 | 43,5 → 43,0 |
| LoaQ-R | 22,6 → 0,0 | 32,8 → 46,8 |

GPTQ hết viết nhầm chữ nhưng theo luật vẫn chưa tính là chữa được, vì khi hỏi bằng A/B/C thì JointAcc giảm 4,2 điểm, luật chỉ cho 3. Số của Mistral-7B và của ACBQ-R ở trang D5 lấy từ gói W2I, số của AutoRound lấy từ gói W2J.

## 5. Bài thứ hai: chọn câu chắc chắn đúng

Cho một đoạn và ba câu, chọn câu chắc chắn đúng theo đoạn đó. LoaQ-R, ba bộ câu mẫu, đơn vị %. Mũi tên: chữ cố định → xáo chữ.

| | Viết nhầm chữ | Trả lời lạc | JointAcc | Bản gốc |
|---|---|---|---|---|
| Qwen3-4B | 7,4 → 0,0 | 9,1 → 4,3 | 55,4 → 65,8 | 71,3 |
| Mistral-7B | 65,8 → 0,0 | 67,7 → 14,8 | 13,1 → 52,9 | 66,3 |

Hết viết nhầm chữ, nhưng theo luật vẫn **chưa chữa được**, vì mô hình còn trả lời lạc, tức mở đầu bằng thứ không phải ký hiệu đề cho. Gói W2O chữa được tiếp trên Mistral-7B, còn Qwen3-4B vẫn lạc 4,3%.

## 6. Điều không được nói quá

- Không phải thuật toán nào cũng bị: GPTAQ-R gần như không.
- Nếu ứng dụng luôn ép mô hình chọn trong các ký hiệu đề cho thì không gặp lỗi viết nhầm chữ.
- Trên Qwen3-4B, xáo chữ làm JointAcc khi hỏi bằng A/B/C giảm 1,9 điểm.
- Hai mô hình, hai ngôn ngữ, một nguồn văn bản. Đề kiểm là phần dùng để phát triển, không phải tập xác nhận cuối.

Bảng gốc: [bang/W2G](bang/W2G).

## Nhận xét

Điểm đáng chú ý trên Mistral-7B là khi thay A/B/C bằng K/P/R trong câu mẫu, mô hình vẫn trả lời ngoài đề, nhưng lần này lại viết K, P hoặc R. Trên cùng ba bộ câu mẫu, tỷ lệ viết nhầm giảm từ 84,1% xuống 37,2% và không còn lần nào mô hình viết A, B hoặc C. Như vậy, chỉ đổi sang một bộ chữ cố định khác vẫn chưa giải quyết được lỗi. Trên Qwen3-4B, tỷ lệ viết K/P/R chỉ là 1,4%, nên chưa đủ bằng chứng để kết luận giống như trên Mistral-7B.
