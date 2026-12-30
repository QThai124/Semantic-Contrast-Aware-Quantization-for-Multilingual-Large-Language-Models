# Thí nghiệm 16: mô hình thứ ba, thuộc họ Llama

Hai mô hình đầu là Qwen3-4B và Mistral-7B. Thí nghiệm này lặp lại phép thử trên một mô hình thuộc họ khác, với đúng các câu hỏi, câu mẫu, công cụ và ngưỡng cũ, để xem lỗi và cách chữa có phải chỉ là chuyện của hai mô hình đó không.

**Mô hình:** [Llama-SEA-LION-v3-8B-IT](https://huggingface.co/aisingapore/Llama-SEA-LION-v3-8B-IT) của AI Singapore, dựng trên Llama 3.1 8B và huấn luyện tiếp cho các tiếng Đông Nam Á, trong đó có tiếng Việt. Đây không phải bản do Meta phát hành. Nhóm chọn mô hình này trước khi có bất kỳ kết quả nào và chỉ chọn một mô hình.

Chạy trên một RTX 5090 từ 8:18 tới 13:14 ngày 30/12/2026: chín lượt nén và một bản gốc. Công cụ AutoRound 0.17.0, công thức khuyên dùng, 2 bit. Luật, ngưỡng và dự đoán được khóa trước lượt đầu, xem [PROTOCOL.md](../experiments/16_llama/PROTOCOL.md).

Mọi bảng đã được tính lại từ câu trả lời gốc trên một máy khác, và chấm lại bằng một chương trình viết riêng từ trước khi có số. Cả hai lần đều ra đúng các số dưới đây.

## 1. Kết luận theo luật đã khóa

| Câu hỏi | Kết quả |
|---|---|
| Câu cặp, đề dùng X/Y/Z và 1/2/3: có lỗi không, xáo nhãn có chữa được không? | `FAULT_CURED`: có lỗi ở cả ba bộ câu mẫu, xáo nhãn chữa được |
| Đọc hiểu, đề dùng W/X/Y/Z và 1/2/3/4? | `FAULT_CURED`: cũng vậy |
| Câu A/B/C/D bình thường: có bỏ đáp án D không? | `LOST_NOT_KEPT`: có bỏ, xáo nhãn mới lấy lại được một phần |
| Trộn hai loại câu mẫu và xáo nhãn? | `ALL_HOLD`: đạt đủ bốn điều |
| Xáo nhãn có làm mô hình kém đi trên văn bản web không? | `NO_HARM`: không |

Vậy ở cả ba mô hình công khai, thuộc ba họ khác nhau, cách hiệu chuẩn thường làm gây ra lỗi này và xáo nhãn chữa được. Kết luận này dành cho mức 2 bit, công cụ AutoRound và hai loại bài đã thử.

## 2. JointAcc

JointAcc (%), trung bình ba bộ câu mẫu:

| Bản | Câu cặp: A/B/C | Câu cặp: X/Y/Z, 1/2/3 | Đọc hiểu: A/B/C/D | Đọc hiểu: W/X/Y/Z, 1/2/3/4 |
|---|---|---|---|---|
| Bản gốc 16 bit | 53,4 | 53,9 | 79,3 | 77,7 |
| 2 bit, câu cặp, chữ cố định | 47,3 | 0,0 | 29,9 | 1,6 |
| 2 bit, câu cặp, xáo nhãn | 51,7 | 52,2 | 36,3 | 30,1 |
| **2 bit, trộn hai loại, xáo nhãn** | **51,1** | **51,9** | **63,6** | **60,1** |

- **Xáo nhãn so với cách thường làm, cùng các câu cặp:** ký hiệu mới +52,2 [+49,8; +54,6] điểm; hỏi bằng chính A/B/C vẫn +4,4 [+0,7; +8,1] điểm.
- **Trộn thêm câu đọc hiểu so với chỉ xáo câu cặp:** đọc hiểu A/B/C/D +27,3 [+19,9; +34,7] điểm, câu cặp −0,4 [−3,4; +2,6] điểm.

## 3. Viết nhầm chữ và đáp án D

Đơn vị %. "Nhầm chữ" là viết một chữ A–W không có trong đề, "lạc" là viết bất cứ thứ gì không có trong đề.

| Bản | Nhầm chữ, câu cặp | Lạc, câu cặp | Lạc, đọc hiểu | Chọn D | Trúng khi D đúng |
|---|---|---|---|---|---|
| Bản gốc 16 bit | 0,0 | 0,0 | 0,0 | 24,6 | 85,1 |
| 2 bit, câu cặp, chữ cố định | 100,0 | 100,0 | 85,3 | 0,1 | 0,3 |
| 2 bit, câu cặp, xáo nhãn | 0,0 | 0,0 | 0,0 | 15,0 | 36,2 |
| 2 bit, trộn hai loại, xáo nhãn | 0,0 | 0,0 | 0,0 | 22,3 | 69,2 |

- **Đề cho X/Y/Z hay 1/2/3, bản nén theo cách thường làm vẫn viết B, C hoặc A** ở cả ba bộ câu mẫu. Bảo nó trả lời yes, maybe hay no, nó vẫn viết A, B hoặc C ở hơn 99% số câu.
- **Đáp án D:** trong 6.372 câu trả lời, bản nén theo cách thường làm chọn D 4 lần, dù D đúng ở một phần tư số câu.
- **Chỗ chưa đạt:** bản xáo câu cặp chọn D ở 22,1%, 15,0% và 7,9% số câu, tùy bộ câu mẫu. Trung bình lệch bản gốc 9,6 điểm, luật cho 8. Trộn thêm câu đọc hiểu thì còn lệch 2,3 điểm.

## 4. Văn bản web

Độ rối (perplexity, thấp là tốt) trên 128 đoạn C4 mỗi thứ tiếng:

| Bản | Tiếng Anh | Tiếng Việt |
|---|---|---|
| Bản gốc 16 bit | 12,05 | 8,89 |
| 2 bit, câu cặp, chữ cố định | 42,98 | 34,18 |
| 2 bit, câu cặp, xáo nhãn | 42,78 | 33,41 |
| 2 bit, trộn hai loại, xáo nhãn | 33,98 | 25,07 |

Xáo nhãn không làm kém thêm, nhưng mọi bản nén đều kém xa bản gốc: độ rối gấp 2,8 tới 3,8 lần. Trên Mistral-7B chỉ gấp khoảng 1,4 tới 1,7 lần. Vì vậy các kết quả ở đây chỉ nói về câu trắc nghiệm, không nói bản 2 bit này viết văn bản tốt.

## 5. Dự đoán ghi trước

| Dự đoán | Xác suất ghi trước | Kết quả |
|---|---|---|
| Có lỗi ở cả ba bộ câu mẫu | 80% | Đúng |
| Có lỗi thì xáo nhãn chữa được, câu cặp | 70% | Đúng |
| Xáo nhãn chữa được cả ở câu đọc hiểu | 50% | Đúng |
| Bỏ đáp án D | 70% | Đúng |
| Bỏ D và xáo nhãn lấy lại đủ D | 35% | **Không** |
| Trộn và xáo đạt cả bốn điều | 45% | Đúng |
| Văn bản web không kém đi | 78% | Đúng |

## 6. Điều không được nói quá

- Ở câu đọc hiểu A/B/C/D, bản tốt nhất vẫn thua bản gốc 15,7 điểm. Trên Qwen3-4B và Mistral-7B chỉ thua 9,2 và 8,8 điểm.
- Thí nghiệm này không có bản trộn mà giữ chữ cố định, nên ở mô hình này chưa tách được phần nào là nhờ trộn, phần nào là nhờ xáo khi hỏi câu A/B/C/D.
- Các câu kiểm đã dùng cho hai mô hình trước, không phải tập xác nhận cuối.

Thời gian nén một bản: 1.486–1.657 giây với câu cặp, 1.670–1.678 giây khi trộn. Bảng gốc: [tables/16_llama](tables/16_llama).
