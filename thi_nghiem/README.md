# Các gói thí nghiệm

Mỗi thư mục là mã của một gói, đúng như đã chạy trên một RTX 5090.

| Gói | Câu hỏi cần trả lời | Số lượt nén |
|---|---|---|
| `W2G-vi-sao-xao-nhan` | Chữ viết nhầm từ đâu ra? Lỗi có ở GPTQ, GPTAQ-R, LoaQ-R và ở bài toán thứ hai không? | 66 |
| `W2I-cac-cach-sua` | Thêm câu mẫu, tăng damping hay pha văn bản web có thay được xáo nhãn không? Lỗi có ở GPTQ, GPTAQ-R, LoaQ-R, ACBQ-R không? | 80 |
| `W2L-autoround` | Công cụ AutoRound bản phát hành, chạy đúng công thức nó khuyên dùng cho 2 bit, có bị lỗi không và xáo nhãn có chữa được không? | 17 |
| `W2N-bon-dap-an` | Hỏi bốn đáp án A/B/C/D bình thường thì bản nén có dùng được D không? | 12 |
| `W2O-kho-du-chu` | Ở hai bài phụ, cho mọi chữ sẽ dùng vào kho xáo thì có hết trả lời lạc không? | 14 |
| `W2P-tron-cau-mau` | Trộn hai loại câu mẫu đã đủ chưa, hay vẫn phải xáo nhãn? Nén 3 và 4 bit có bị không? | 13 |
| `W2Q-tron-cau-mau-mistral` | Trên Mistral-7B, trộn câu mẫu có cho cùng kết luận không? Xáo nhãn có làm kém đi trên văn bản web không? | 6 |
| `W2R-mo-hinh-thu-ba` | Mô hình thứ ba, thuộc họ Llama, có bị cùng lỗi không và xáo nhãn có chữa được không? | 9 |

Hai gói khác không chép vào đây: W2H dùng đúng phần mã nén của W2G, còn W2J là bản đầu của W2L. Bảng số của chúng nằm trong thư mục [ket_qua](../ket_qua/README.md).

## Đọc một gói

| Tệp | Nội dung |
|---|---|
| `PROTOCOL.md` | Câu hỏi, luật chấm và dự đoán, viết trước khi chạy |
| `protocol.json` | Mọi ngưỡng và thông số, chương trình đọc trực tiếp từ đây |
| `design.py` | Danh sách lượt chạy và khóa: sửa mã, dữ liệu hay ngưỡng sau lượt đầu thì gói từ chối chạy tiếp |
| `prepare.py` | Viết câu mẫu |
| `worker.py` | Nén một mô hình rồi hỏi nó |
| `report.py` | Chấm theo luật, viết bảng |
| `replay.py` | Tính lại mọi bảng từ câu trả lời đã lưu, trên máy khác |

Thuật toán nén nằm ở `solver.py` (GPTQ), `arms.py` (GPTAQ-R, LoaQ-R) và `acbq.py` (ACBQ-R, chỉ có trong W2I). Đuôi "-R" là bản nhóm viết lại theo bài báo, có thể kém bản của tác giả. AutoRound thì gọi thẳng công cụ chính thức, xem hàm `compress` trong `W2L-autoround/worker.py`.

## Tên các tập câu mẫu

| Trong gói | Trong thư viện `xao_nhan` | Ký hiệu | Thứ tự nghĩa |
|---|---|---|---|
| `K012` | `co_dinh` | luôn A/B/C | luôn một thứ tự, cách thường làm |
| `CYC` | `xao_nghia` | luôn A/B/C | ba thứ tự thay phiên |
| `MULTI` | `xao_chu` | ba chữ A–W, mỗi câu một bộ | ba thứ tự thay phiên |
| `WIDE` | `xao_loai` | đổi cả loại ký hiệu ở mỗi câu | ba thứ tự thay phiên |

Từ gói W2P có thêm hai tập trộn 552 câu cặp với 216 câu đọc hiểu: `MIXFIX` giữ A/B/C/D, `MIX` xáo nhãn. Gói W2R chỉ chạy `MIX`. Gói W2G có thêm `KPR`: chữ cố định K/P/R.

Đuôi `@best` nghĩa là AutoRound chạy công thức khuyên dùng cho 2 bit: 1.000 bước, `auto_round_v2`.

## Thiếu gì so với gói gốc

- Câu hỏi, câu trả lời từng câu và trọng số không nằm trong repo. Vì vậy các gói này để đọc và đối chiếu, chưa chạy lại được ngay. Phần chạy được ngay là thư viện `xao_nhan` ở thư mục gốc.
- `SHA256SUMS` là danh sách của gói gốc, nên có tên những tệp không ở đây.
- `PROTOCOL.md` của W2G và W2L có sửa vài câu chữ. Đầu tệp ghi mã băm của bản gốc.

## Dữ liệu

- Câu cặp: [XNLI](https://huggingface.co/datasets/facebook/xnli), phần train. Bản tiếng Việt là dịch máy. Câu mẫu và câu kiểm không chung tiền đề nào.
- Câu đọc hiểu: [Belebele](https://huggingface.co/datasets/facebook/belebele), do người viết và người dịch, giấy phép CC BY-SA 4.0.
- Mô hình: Qwen3-4B-Instruct-2507, Mistral-7B-Instruct-v0.3 và [Llama-SEA-LION-v3-8B-IT](https://huggingface.co/aisingapore/Llama-SEA-LION-v3-8B-IT) công khai, cùng hai bản nhóm tinh chỉnh cho bài NLI từ hai mô hình đầu.
- Văn bản web để đo độ rối: 128 đoạn C4 mỗi thứ tiếng.
