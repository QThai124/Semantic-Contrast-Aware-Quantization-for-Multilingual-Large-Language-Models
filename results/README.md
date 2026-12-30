# Kết quả

Mọi số ở đây tính bằng phần trăm, trung bình trên các tập câu mẫu khác nhau. Luật chấm và ngưỡng được khóa bằng mã băm trước khi chạy, trừ chỗ ghi "thăm dò". Số trong ngoặc vuông là khoảng tin cậy 95%.

- **Viết nhầm chữ:** mô hình trả lời bằng một chữ cái mà đề không cho.
- **Trả lời lạc:** chữ đầu tiên mô hình viết không phải ký hiệu nào đề cho, gồm cả những từ như "The".
- **JointAcc:** đúng ở cả bản tiếng Anh lẫn bản tiếng Việt của cùng một câu.
- **Ký hiệu mới:** đề dùng X/Y/Z và 1/2/3. Không ký hiệu nào trong số này có trong câu mẫu.
- **Llama-SEA-LION-8B:** viết gọn của Llama-SEA-LION-v3-8B-IT, mô hình của AI Singapore dựng trên Llama 3.1 8B.

Ba thí nghiệm có báo cáo riêng: [06, vì sao phải xáo nhãn](06_letter_copying.md), [15, trộn câu mẫu trên Mistral-7B](15_mixed_mistral.md) và [16, mô hình thứ ba](16_llama.md). Số thứ tự và nội dung từng thí nghiệm xem ở [experiments/README.md](../experiments/README.md).

## 1. AutoRound, công thức khuyên dùng cho 2 bit (thí nghiệm 10, 12, 16)

Công cụ bản phát hành 0.17.0, 1.000 bước, không sửa dòng nào. Chỉ đổi câu mẫu, ba tập mỗi dòng.

| Mô hình | Bản | Viết nhầm chữ | JointAcc, ký hiệu mới | JointAcc, A/B/C |
|---|---|---|---|---|
| Qwen3-4B | Gốc 16 bit | 0,0 | 54,3 | 55,1 |
| Qwen3-4B | 2 bit, câu mẫu A/B/C | 100,0 | 0,0 | 44,7 |
| Qwen3-4B | 2 bit, **xáo nhãn** | **0,0** | **48,2** | **48,8** |
| Mistral-7B | Gốc 16 bit | 0,0 | 42,5 | 40,1 |
| Mistral-7B | 2 bit, câu mẫu A/B/C | 99,8 | 0,0 | 37,6 |
| Mistral-7B | 2 bit, **xáo nhãn** | **0,0** | **43,4** | **42,0** |
| Llama-SEA-LION-8B | Gốc 16 bit | 0,0 | 53,9 | 53,4 |
| Llama-SEA-LION-8B | 2 bit, câu mẫu A/B/C | 100,0 | 0,0 | 47,3 |
| Llama-SEA-LION-8B | 2 bit, **xáo nhãn** | **0,0** | **52,2** | **51,7** |

Hỏi bằng chính A/B/C, xáo nhãn hơn cách thường làm 4,1 điểm [3,1; 5,1] trên Qwen3-4B, 4,3 điểm [1,8; 6,8] trên Mistral-7B và 4,4 điểm [0,7; 8,1] trên Llama-SEA-LION-8B. Thời gian nén Qwen3-4B là 906–951 giây có xáo, 906–949 giây không xáo.

## 2. Bốn đáp án A/B/C/D bình thường (thí nghiệm 12, 16)

Vẫn các bản nén ở mục 1. Đề là 531 câu đọc hiểu Belebele, mỗi mô hình trả lời 6.372 câu. D là đáp án đúng ở 25% số câu.

| Mô hình | Bản | Chọn D | Trúng khi D đúng | JointAcc |
|---|---|---|---|---|
| Qwen3-4B | Gốc 16 bit | 26,7 | 90,8 | 82,6 |
| Qwen3-4B | 2 bit, câu mẫu A/B/C | 0,0 | 0,0 | 38,5 |
| Qwen3-4B | 2 bit, **xáo nhãn** | 38,0 | **73,5** | **49,9** |
| Mistral-7B | Gốc 16 bit | 26,7 | 71,9 | 54,7 |
| Mistral-7B | 2 bit, câu mẫu A/B/C | 0,0 | 0,1 | 30,2 |
| Mistral-7B | 2 bit, **xáo nhãn** | 24,4 | **48,6** | **34,9** |
| Llama-SEA-LION-8B | Gốc 16 bit | 24,6 | 85,1 | 79,3 |
| Llama-SEA-LION-8B | 2 bit, câu mẫu A/B/C | 0,1 | 0,3 | 29,9 |
| Llama-SEA-LION-8B | 2 bit, **xáo nhãn** | 15,0 | **36,2** | **36,3** |

Bản nén theo cách thường làm không chọn D lần nào (Qwen3-4B), chọn 2 lần (Mistral-7B) và chọn 4 lần (Llama-SEA-LION-8B). Lỗi này xảy ra khi câu mẫu không có chữ D.

Chỉ Mistral-7B đạt trọn luật. Trên Qwen3-4B, bản xáo nhãn chọn D quá tay. Trên Llama-SEA-LION-8B, nó chọn D còn ít và thất thường: 22,1%, 15,0% và 7,9% số câu, tùy bộ câu mẫu. Mục 3 chữa chỗ này.

## 3. Trộn hai loại câu mẫu, và nén 3, 4 bit (thí nghiệm 14, 15, 16)

Qwen3-4B, AutoRound, công thức khuyên dùng. Bản trộn vẫn có 768 câu mẫu: 552 câu cặp và 216 câu đọc hiểu, đoạn văn không trùng đề kiểm. JointAcc ở 2 bit, ba tập:

| 768 câu mẫu gồm | Câu cặp: A/B/C | Câu cặp: X/Y/Z, 1/2/3 | Đọc hiểu: A/B/C/D | Đọc hiểu: W/X/Y/Z, 1/2/3/4 |
|---|---|---|---|---|
| Bản gốc 16 bit, chưa nén | 55,1 | 54,3 | 82,6 | 80,7 |
| Câu cặp, chữ cố định | 44,7 | 0,0 | 38,5 | 0,0 |
| Câu cặp, xáo nhãn | 48,8 | 48,2 | 49,9 | 45,4 |
| Trộn hai loại, chữ cố định | 48,0 | 0,0 | 73,8 | 0,7 |
| **Trộn hai loại, xáo nhãn** | **48,7** | **48,3** | **73,4** | **70,6** |

- Trộn mà giữ chữ quen: đổi ký hiệu là trả lời lạc ở 100,0% số câu cặp và 97,8% số câu đọc hiểu.
- Trộn và xáo đạt cả bốn điều đặt trước. Đọc hiểu A/B/C/D +23,4 [+16,9; +29,9] điểm so với bản chỉ xáo câu cặp, câu cặp +0,0 [−0,5; +0,6] điểm, chọn D 27,1%.
- Ở câu A/B/C/D, phần tăng là nhờ trộn. Xáo nhãn quyết định khi đổi ký hiệu.

Hai mô hình còn lại, cùng câu mẫu và cùng luật:

| Mô hình | 768 câu mẫu gồm | Câu cặp: A/B/C | Câu cặp: X/Y/Z, 1/2/3 | Đọc hiểu: A/B/C/D | Đọc hiểu: W/X/Y/Z, 1/2/3/4 |
|---|---|---|---|---|---|
| Mistral-7B | Bản gốc 16 bit, chưa nén | 40,1 | 42,5 | 54,7 | 58,4 |
| Mistral-7B | Câu cặp, chữ cố định | 37,6 | 0,0 | 30,2 | 5,3 |
| Mistral-7B | Câu cặp, xáo nhãn | 42,0 | 43,4 | 34,9 | 34,6 |
| Mistral-7B | Trộn hai loại, chữ cố định | 40,0 | 4,2 | 48,7 | 21,7 |
| Mistral-7B | **Trộn hai loại, xáo nhãn** | **43,0** | **43,4** | **45,9** | **49,1** |
| Llama-SEA-LION-8B | Bản gốc 16 bit, chưa nén | 53,4 | 53,9 | 79,3 | 77,7 |
| Llama-SEA-LION-8B | Câu cặp, chữ cố định | 47,3 | 0,0 | 29,9 | 1,6 |
| Llama-SEA-LION-8B | Câu cặp, xáo nhãn | 51,7 | 52,2 | 36,3 | 30,1 |
| Llama-SEA-LION-8B | **Trộn hai loại, xáo nhãn** | **51,1** | **51,9** | **63,6** | **60,1** |

- **Trộn và xáo đạt cả bốn điều đặt trước trên cả ba mô hình.** Chọn D ở 27,1% (Qwen3-4B), 22,4% (Mistral-7B) và 22,3% (Llama-SEA-LION-8B) số câu, bản gốc là 26,7%, 26,7% và 24,6%.
- **Cái giá của xáo nhãn:** nếu đề đọc hiểu luôn là A/B/C/D thì bản trộn có xáo kém bản trộn giữ chữ quen 0,4 điểm trên Qwen3-4B và 2,7 điểm trên Mistral-7B.
- Llama-SEA-LION-8B không có lượt trộn mà giữ chữ quen, nên ở mô hình này chưa tách được phần nào nhờ trộn, phần nào nhờ xáo.

Nén 3 và 4 bit, câu mẫu chỉ có câu cặp:

| Bản | Số bộ câu mẫu | Viết nhầm chữ, % | JointAcc, ký hiệu mới | JointAcc, A/B/C | JointAcc, đọc hiểu A/B/C/D |
|---|---|---|---|---|---|
| Bản gốc 16 bit | | 0,0 | 54,3 | 55,1 | 82,6 |
| 4 bit, chữ cố định | 1 | 0,0 | 54,8 | 55,4 | 80,6 |
| 3 bit, chữ cố định | 3 | 9,5 | 48,8 | 54,5 | 76,7 |
| 3 bit, xáo nhãn | 3 | 0,0 | 52,6 | 53,7 | 76,4 |
| 2 bit, chữ cố định | 3 | 100,0 | 0,0 | 44,7 | 38,5 |
| 2 bit, xáo nhãn | 3 | 0,0 | 48,2 | 48,8 | 49,9 |

Theo luật đã khóa, 3 bit còn dấu hiệu nhẹ, chưa đủ để tính là lỗi, còn 4 bit không thấy lỗi nhưng mới một tập. Ở 3 bit, lỗi nằm gọn ở câu X/Y/Z (17–21% số câu).

## 4. Các cách sửa khác (thí nghiệm 08)

LoaQ-R 2 bit, hai tập. Mọi dòng đều đã đổi thứ tự nghĩa. Số là tỷ lệ viết nhầm chữ khi đề dùng ký hiệu mới.

| Câu mẫu | Qwen3-4B | Mistral-7B | Chữa được? |
|---|---|---|---|
| A/B/C cố định | 22,6 | 89,8 | |
| Gấp ba số câu mẫu | 19,5 | 94,4 | không |
| Tăng damping 10 lần | 21,7 | 94,3 | không |
| Tăng damping 100 lần | 69,7 | 99,3 | không |
| Thay nửa số câu bằng văn bản web | 35,2 | 89,8 | không |
| Chữ lạ nhưng cố định, K/P/R | 0,0 | 38,3 | một phần |
| Xáo chữ ở 1/8 số câu | 0,5 | 28,3 | chỉ Qwen3-4B |
| **Xáo chữ ở mọi câu** | **0,0** | **0,0** | **cả hai** |

## 5. So với các cách nén hiện có (thí nghiệm 01–04)

JointAcc khi hỏi bằng A/B/C và ép chọn trong ba đáp án, trung bình sáu thứ tự nghĩa, hai tập. Hai mô hình của nhóm, 2 bit.

| Cách nén | Qwen | Mistral |
|---|---|---|
| Gốc 16 bit | 75,2 | 62,4 |
| Văn bản web C4, thuật toán tốt nhất | 32,9 | 33,9 |
| ACBQ-R | 46,4 | 25,0 |
| GPTQ, lưới tốt nhất | 58,9 | 44,8 |
| LoaQ-R | 65,9 | 41,9 |
| GPTAQ-R | 67,0 | 48,2 |
| GPTAQ-R, **xáo thứ tự nghĩa** | 70,5 | 57,4 |
| LoaQ-R, **xáo thứ tự nghĩa** | **70,9** | **58,6** |

## 6. Hai bài phụ, kho xáo đủ chữ A–Z (thí nghiệm 13)

LoaQ-R 2 bit, ba tập, đề dùng ký hiệu mới. Mũi tên: chữ cố định → kho cũ (A–W hoặc A–V) → kho A–Z.

| Bài | Mô hình | Trả lời lạc | JointAcc | Gốc | Theo luật |
|---|---|---|---|---|---|
| Chọn câu chắc chắn đúng | Mistral-7B | 67,7 → 14,8 → **1,1** | 13,1 → 52,9 → **65,8** | 66,3 | chữa được |
| Đọc hiểu Belebele | Mistral-7B | 37,7 → 10,1 → **0,1** | 24,3 → 38,6 → **44,4** | 56,8 | chữa được |
| Đọc hiểu Belebele | Qwen3-4B | 5,2 → 0,3 → **0,1** | 60,4 → 66,8 → **68,3** | 82,8 | chữa được |
| Chọn câu chắc chắn đúng | Qwen3-4B | 9,1 → 4,3 → 4,3 | 55,4 → 65,8 → **66,3** | 71,3 | còn thiếu, luật cho 3,5 |

## 7. Vì sao có lỗi

- **Đổi chữ trong câu mẫu thì chữ viết nhầm đổi theo** ([thí nghiệm 06](06_letter_copying.md)). Trên Mistral-7B, câu mẫu cố định K/P/R làm bản nén viết K, P hoặc R ở 37,2% số câu, không lần nào viết A, B, C.
- **Bản nén vẫn hiểu câu nhưng gần như không nhìn xem đề cho chữ nào** (thăm dò, thí nghiệm 10, 12 và 16). Lấy hai câu hỏi chỉ khác nhau một thứ, đo xem tín hiệu bên trong khác nhau bao nhiêu, bản gốc là 100%:

| Đổi một thứ trong đề, A/B/C → xáo nhãn | Qwen3-4B | Mistral-7B | Llama-SEA-LION-8B |
|---|---|---|---|
| Đổi chữ đáp án | 8 → 76 | 13 → 82 | 35 → 82 |
| Đổi nội dung câu | 76 → 67 | 80 → 72 | 71 → 57 |

Phép đo này giúp hiểu lỗi, nhưng không dùng để báo trước lỗi được: luật khóa ở thí nghiệm 08 cho kết quả "yếu".

## 8. Giới hạn

- Bản 2 bit vẫn kém bản gốc. Ở câu đọc hiểu bốn đáp án, bản tốt nhất còn thua 9,2 điểm (Qwen3-4B), 8,8 điểm (Mistral-7B) và 15,7 điểm (Llama-SEA-LION-8B).
- Trên văn bản web, mọi bản 2 bit đều kém xa bản gốc: độ rối gấp 1,4–1,7 lần trên Mistral-7B và 2,8–3,8 lần trên Llama-SEA-LION-8B. Xáo nhãn không làm kém thêm. Qwen3-4B chưa đo.
- Không phải thuật toán nào cũng bị. GPTAQ-R chỉ viết nhầm chữ ở 0,6% (Qwen3-4B) và 4,3% (Mistral-7B).
- ACBQ-R bản nhóm viết lại chưa chữa được theo luật trên mô hình nào: bản 2 bit gần như không còn đọc đề.
- GPTQ trên Qwen3-4B: chữ viết nhầm từ 15,4% về 0,0%, nhưng JointAcc với A/B/C giảm 4,2 điểm, luật chỉ cho 3.
- Kho xáo cần có đủ ký hiệu sẽ dùng. Ký hiệu chưa từng có trong kho vẫn có thể làm mô hình trả lời lạc.
- Ghép LoaQ-R với cách chỉnh của ACBQ không hơn LoaQ-R trên Qwen3-4B: −0,3 điểm [−1,6; +1,0], nên thí nghiệm 11 dừng sau 3 lượt.
- Mọi số đo trên phần đề dùng để phát triển. Tập xác nhận cuối vẫn khóa.

## Bảng gốc

Thư mục [tables](tables) có bảng tổng hợp do chương trình viết ra cho cả 16 thí nghiệm, 334 lượt nén. Tên thư mục trùng với tên trong [experiments](../experiments). Đọc `summary.txt` trước, `decision.json` ghi kết luận theo luật. Thí nghiệm 11 dừng sớm nên chỉ có `first.txt`.
