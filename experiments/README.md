# Các thí nghiệm

Mỗi thư mục là mã của một thí nghiệm, đúng như đã chạy trên một GPU RTX 5090. Số thứ tự theo trình tự thực hiện, tổng cộng 334 lần lượng tử hóa. Mã gói là tên dùng bên trong mã nguồn và trong `PROTOCOL.md`; không có gói W2K. Cột mô hình ghi "fine-tune" là hai mô hình của nhóm, "công khai" là Qwen3-4B và Mistral-7B bản phát hành.

| Thư mục | Mã gói | Câu hỏi nghiên cứu | Mô hình | Số lần chạy |
|---|---|---|---|---|
| [00_finetuning](00_finetuning) | | Tạo hai mô hình fine-tune cho bài toán NLI | | |
| [01_baselines](01_baselines) | W2B | Các thuật toán hiện có giữ được bao nhiêu ở 2 bit? | fine-tune | 12 |
| [02_label_order](02_label_order) | W2C | Đổi thứ tự nghĩa của A/B/C trong câu mẫu có giúp không? | Mistral fine-tune | 4 |
| [03_label_order_confirm](03_label_order_confirm) | W2D | Kết quả của thí nghiệm 02 có đúng với mô hình và thuật toán khác không? | fine-tune | 10 |
| [04_web_text](04_web_text) | W2E | Hiệu chuẩn bằng văn bản web thì sao? Ký hiệu mới còn mất bao nhiêu? | fine-tune | 16 |
| [05_letter_copying_pilot](05_letter_copying_pilot) | W2F | Thử nghiệm đầu tiên cho thấy bản 2 bit viết chữ của câu mẫu | cả hai loại | 38 |
| [06_letter_copying](06_letter_copying) | W2G | Chữ viết nhầm có đổi theo câu mẫu không? Thuật toán nào gặp lỗi? | cả hai loại | 66 |
| [07_belebele](07_belebele) | W2H | Lỗi có ở bài đọc hiểu bốn đáp án không? | công khai | 16 |
| [08_other_fixes](08_other_fixes) | W2I | Thêm câu mẫu, tăng damping hay thêm văn bản web có thay được xáo nhãn không? | cả hai loại | 80 |
| [09_autoround_default](09_autoround_default) | W2J | AutoRound với cấu hình mặc định có gặp lỗi không? | công khai | 18 |
| [10_autoround_best](10_autoround_best) | W2L | AutoRound với công thức khuyên dùng cho 2 bit có gặp lỗi không? Phần nào của xáo nhãn có tác dụng? | công khai | 17 |
| [11_loaq_acbq](11_loaq_acbq) | W2M | Ghép LoaQ-R với cách tối ưu của ACBQ có hơn không? Dừng sớm vì không hơn | Qwen3-4B | 3 |
| [12_four_options](12_four_options) | W2N | Với prompt A/B/C/D thông thường, bản 2 bit có chọn được D không? | công khai | 12 |
| [13_symbol_pool](13_symbol_pool) | W2O | Kho ký hiệu đủ A–Z có giảm trả lời lạc ở hai bài toán phụ không? | công khai | 14 |
| [14_mixed_calibration](14_mixed_calibration) | W2P | Trộn hai loại câu mẫu đã đủ chưa? Bản 3 và 4 bit có gặp lỗi không? | Qwen3-4B | 13 |
| [15_mixed_mistral](15_mixed_mistral) | W2Q | Kết luận của thí nghiệm 14 có đúng trên Mistral-7B không? | Mistral-7B | 6 |
| [16_llama](16_llama) | W2R | Mô hình thứ ba, thuộc họ Llama, có gặp lỗi và có chữa được không? | Llama-SEA-LION-8B | 9 |

Bảng kết quả nằm trong [results/tables](../results/tables), cùng tên thư mục.

## Cấu trúc một thí nghiệm

| Tệp | Nội dung |
|---|---|
| `PROTOCOL.md` | Câu hỏi, điều kiện đánh giá và dự đoán, viết trước khi chạy |
| `protocol.json` | Mọi ngưỡng và thông số, chương trình đọc trực tiếp từ đây |
| `README.md` | Hướng dẫn chạy của gói gốc |
| `design.py` | Danh sách lần chạy và khóa: sửa mã, dữ liệu hay ngưỡng sau lần chạy đầu thì chương trình từ chối chạy tiếp |
| `prepare.py`, `make_cal.py` | Viết câu mẫu |
| `worker.py` | Lượng tử hóa một mô hình rồi đưa prompt kiểm tra cho nó |
| `run.py`, `launch.sh`, `session.sh`, `start-tmux.sh` | Chạy lần lượt các cấu hình, chạy tiếp được khi bị ngắt |
| `report.py` | Đánh giá theo điều kiện đã khóa, viết bảng |
| `replay.py` | Tính lại mọi bảng từ câu trả lời đã lưu, trên một máy khác |
| `test_*.py` | Kiểm thử của gói |
| `SHA256SUMS` | Mã băm từng tệp của gói gốc |

Mười mô-đun dùng ở nhiều gói chỉ giữ một bản trong [shared](shared): GPTQ ở `solver.py`, GPTAQ-R và LoaQ-R ở `arms.py`, ACBQ-R ở `acbq.py`. Đuôi "-R" là bản nhóm cài đặt lại theo bài báo, có thể kém bản của tác giả. AutoRound thì gọi thẳng công cụ chính thức, xem hàm `compress` trong [10_autoround_best/worker.py](10_autoround_best/worker.py).

## Ráp lại gói gốc

Lúc chạy, mỗi gói là một thư mục tự đủ và gọi nhau theo tên thư mục. `assemble.py` tìm từng tệp theo mã băm rồi ráp lại đúng gói đó:

```bash
python experiments/assemble.py --check                                    # cả 16 gói còn đủ mã, đúng mã băm lúc chạy
python experiments/assemble.py 06_letter_copying ~/NLP-Quantization-W2G   # ráp một gói
```

Gói ráp lại còn thiếu tệp dữ liệu (câu hỏi đã tách token) nên chưa chạy ngay được. Muốn lặp lại một cấu hình AutoRound, hãy dùng lệnh `python -m label_shuffle quantize`, xem [README chính](../README.md). `PROTOCOL.md` của thí nghiệm 06 và 10 đã sửa vài câu chữ; đầu tệp ghi mã băm của bản gốc.

## Tên các tập câu mẫu

| Trong mã thí nghiệm | Tùy chọn `--labels` | Ký hiệu | Thứ tự nghĩa |
|---|---|---|---|
| `K012` | `fixed` | luôn A/B/C | luôn một thứ tự, cách thường làm |
| `CYC` | `meaning` | luôn A/B/C | ba thứ tự thay phiên |
| `MULTI` | `letters` | ba chữ A–W, mỗi câu một bộ | ba thứ tự thay phiên |
| `WIDE` | `symbols` | đổi cả loại ký hiệu ở mỗi câu | ba thứ tự thay phiên |
| `MIXFIX` | `fixed --mixed` | trộn câu cặp và câu đọc hiểu, luôn A/B/C và A/B/C/D | luôn một thứ tự |
| `MIX` | `symbols --mixed` | trộn câu cặp và câu đọc hiểu, đổi ký hiệu | ba thứ tự thay phiên |

Thí nghiệm 06 và 08 có thêm `KPR`: chữ cố định K/P/R. Đuôi `@best` là AutoRound với công thức khuyên dùng cho 2 bit: 1.000 bước, `auto_round_v2`.
