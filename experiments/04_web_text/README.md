# W2E: 16 lượt kiểm tra văn bản thường và nhãn mới

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Gói cần đúng môi trường của W2D, tokenizer gốc của hai mô hình trong `~/NLP-Quantization-*/work/cache`, và 26 GiB VRAM trống. Dự kiến khoảng 2 giờ trên RTX 5090, tính từ thời gian đo ở W2D.

## Văn bản cho 8 lượt sau

Đặt hai tệp này vào thư mục `text/`. Gói **không tự tải** và không kèm nội dung C4. 8 lượt đầu không cần chúng.

| Tệp trên `allenai/c4`, phiên bản `1588ec45` | Dung lượng |
|---|---|
| `en/c4-validation.00000-of-00008.json.gz` | 38,6 MiB |
| `multilingual/c4-vi-validation.tfrecord-00000-of-00004.json.gz` | 27,1 MiB |

Dung lượng và SHA-256 được kiểm theo `protocol.json`. Sai thì gói từ chối dùng.

## Chạy trên máy GPU, trong `~/NLP-Quantization-W2E`

| Lệnh | Việc |
|---|---|
| `bash launch.sh tests` | Kiểm thử trên CPU |
| `bash launch.sh prepare` | Dựng nhãn mới, chỉ dùng CPU |
| `bash launch.sh text` | Cắt đoạn văn bản C4, chỉ dùng CPU, chạy được cả khi GPU đang bận với gói này |
| `bash start-tmux.sh check` | Chỉ chấm BF16 trên nhãn mới, khoảng 7 phút |
| `bash start-tmux.sh run` | Toàn bộ. Chưa có đoạn văn bản thì dừng sau 8 lượt đầu. Chạy lại lệnh này để tiếp tục |
| `bash launch.sh status` | Xem tiến độ |

Kết quả: `work/reports-w2e.zip`. Tính lại mọi bảng từ logits, chỉ cần NumPy: `python replay.py reports-w2e.zip thu-muc-moi`. Đọc `tables/summary.txt` trước.

| Tệp | Nội dung |
|---|---|
| `cells.csv` | Từng cách hiệu chuẩn: điểm trên A/B/C, phần mất do mã, điểm trên nhãn mới |
| `scores.csv` | JointAcc, EN, VI, KL theo seed và mã |
| `letters.csv` | Tỷ lệ trả lời bằng ký hiệu mà mã 012 sẽ dùng |
| `cost.csv` | Thời gian, VRAM đỉnh |

Gói chứa dữ liệu và logits nội bộ, không công khai.
