# Thí nghiệm 15: trộn hai loại câu mẫu và xáo nhãn trên Mistral-7B

Thí nghiệm 14 cho thấy trên Qwen3-4B, trộn thêm câu đọc hiểu vào câu mẫu giúp nhiều, nhưng vẫn phải xáo nhãn. Thí nghiệm này kiểm xem Mistral-7B có như vậy không.

Chạy trên một RTX 5090 từ 0:45 tới 5:39 ngày 30/12/2026: sáu lượt nén và một bản gốc. Mô hình Mistral-7B-Instruct-v0.3, công cụ AutoRound 0.17.0, công thức khuyên dùng, 2 bit. Luật, ngưỡng và dự đoán được khóa trước lượt đầu, xem [PROTOCOL.md](../experiments/15_mixed_mistral/PROTOCOL.md).

Mọi bảng đã được tính lại từ câu trả lời gốc trên một máy khác, và chấm lại bằng một chương trình viết riêng. Cả hai lần đều ra đúng các số dưới đây.

## 1. Kết luận theo luật đã khóa

| Câu hỏi | Kết quả |
|---|---|
| Trộn hai loại câu mẫu mà giữ chữ quen thì hết lỗi không? | `STILL_FAULTY`: không, vẫn lỗi ở cả hai loại câu hỏi |
| Trộn và xáo nhãn thì sao? | `ALL_HOLD`: đạt đủ bốn điều đặt trước |
| Xáo nhãn có làm mô hình kém đi trên văn bản web không? | `NO_HARM`: không, độ rối gần như y nguyên |

Qwen3-4B đã ra đúng hai kết luận đầu ở thí nghiệm 14. Vậy trên cả hai mô hình, trộn câu mẫu mà giữ nhãn cố định thì vẫn lỗi, còn trộn và xáo nhãn thì đạt cả bốn điều.

## 2. Trộn hai loại câu mẫu

JointAcc (%), trung bình ba bộ câu mẫu:

| 768 câu mẫu gồm | Câu cặp: A/B/C | Câu cặp: X/Y/Z, 1/2/3 | Đọc hiểu: A/B/C/D | Đọc hiểu: W/X/Y/Z, 1/2/3/4 |
|---|---|---|---|---|
| Bản gốc 16 bit, chưa nén | 40,1 | 42,5 | 54,7 | 58,4 |
| Câu cặp, chữ cố định | 37,6 | 0,0 | 30,2 | 5,3 |
| Câu cặp, xáo nhãn | 42,0 | 43,4 | 34,9 | 34,6 |
| Trộn hai loại, chữ cố định | 40,0 | 4,2 | 48,7 | 21,7 |
| **Trộn hai loại, xáo nhãn** | **43,0** | **43,4** | **45,9** | **49,1** |

Trả lời lạc là viết bất cứ thứ gì không có trong đề. Số trong ngoặc là từng bộ câu mẫu.

| | Lạc: câu cặp, ký hiệu mới | Lạc: đọc hiểu, ký hiệu mới | Chọn D | Trúng khi D đúng |
|---|---|---|---|---|
| Bản gốc 16 bit | 0,0 | 0,0 | 26,7 | 71,9 |
| Trộn, chữ cố định | 88,5 (87,6; 80,3; 97,5) | 49,4 (42,8; 49,0; 56,4) | 27,4 | 67,0 |
| Trộn, xáo nhãn | 0,0 (0,0; 0,0; 0,0) | 0,1 (0,0; 0,1; 0,1) | 22,4 | 57,1 |

- **So với bản chỉ xáo câu cặp:** đọc hiểu A/B/C/D +11,0 [+9,2; +12,9] điểm, câu cặp +0,4 [−2,7; +3,4] điểm.
- **Khi đề đổi ký hiệu, xáo so với không xáo:** đọc hiểu +27,4 [+16,2; +38,7] điểm, câu cặp +39,2 [+32,2; +46,2] điểm.
- **Khác Qwen3-4B ở mức độ:** bản trộn giữ chữ quen của Mistral-7B chưa về hẳn 0 ở câu đọc hiểu đổi ký hiệu.
- **Giá phải trả:** vẫn 768 câu nhưng dài hơn, 149–154 nghìn token thay vì 109–113 nghìn. Nén mất 2.609–2.703 giây thay vì 1.888–2.228 giây.

## 3. Xáo nhãn có mất gì không

**Có, khi đề đọc hiểu luôn là A/B/C/D.** So sánh này nằm ngoài luật đã khóa:

| Xáo nhãn trừ nhãn cố định, đều đã trộn | Mistral-7B | Qwen3-4B (thí nghiệm 14) |
|---|---|---|
| JointAcc đọc hiểu A/B/C/D | **−2,7 [−4,5; −1,0]** | −0,4 [−2,1; +1,3] |
| Trúng khi D đúng | **−9,9 [−13,0; −6,8]** | −0,8 [−3,9; +2,3] |
| JointAcc câu cặp A/B/C | +3,0 [+1,6; +4,4] | +0,8 [−2,2; +3,8] |

Vì vậy phải nói đủ hai vế: ký hiệu có thể đổi thì nên xáo; đề chắc chắn luôn là A/B/C/D thì trộn mà giữ nhãn cố định nhỉnh hơn một chút ở câu đọc hiểu.

**Không, trên văn bản web.** Độ rối (perplexity, thấp là tốt) trên 128 đoạn C4 mỗi thứ tiếng:

| | Tiếng Anh | Tiếng Việt |
|---|---|---|
| Bản gốc 16 bit | 9,28 | 4,08 |
| Trộn, chữ cố định | 15,39 | 5,77 |
| Trộn, xáo nhãn | 15,35 | 5,73 |

Cả hai bản nén đều kém xa bản gốc trên văn bản web, vì câu mẫu không có văn bản thường. Đó là cái giá chung của cách hiệu chuẩn này, không phải của việc xáo nhãn.

## 4. Dự đoán ghi trước

| Dự đoán | Xác suất ghi trước | Kết quả |
|---|---|---|
| Trộn mà giữ chữ quen vẫn lỗi | 90% | Đúng |
| Trộn và xáo đạt cả bốn điều | 62% | Đúng |
| Văn bản web không kém đi | 88% | Đúng |
| Độ rối của mọi bản nén cao hơn bản gốc từ 1,5 lần | 85% | **Sai**: tiếng Việt chỉ 1,39–1,42 lần |

## 5. Điều không được nói quá

- Bản trộn có xáo khác bản chỉ xáo câu cặp ở ba thứ cùng lúc: loại bài, số đáp án và độ dài câu.
- Câu mẫu đọc hiểu và câu kiểm đọc hiểu cùng lấy từ Belebele, khác đoạn văn. Phần tăng ở đọc hiểu vì vậy một phần là đương nhiên.
- Phần tăng ở cột A/B/C/D là nhờ trộn, không phải nhờ xáo.
- Mistral-7B gốc vốn yếu ở câu cặp, nên "ngang bản gốc" ở đây không có nghĩa là làm bài tốt.
- Các câu kiểm đã được chấm ở thí nghiệm 12, nên đây là bằng chứng bổ sung.

Bảng gốc: [tables/15_mixed_mistral](tables/15_mixed_mistral).
