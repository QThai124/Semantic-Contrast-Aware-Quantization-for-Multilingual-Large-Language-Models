# W2F: 38 lượt kiểm tra hiệu chuẩn đa ký hiệu

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Dự kiến khoảng 4 giờ trên RTX 5090, tính từ thời gian đo ở W2E.

Gói **không tải gì từ mạng**. Nó đọc, sau khi kiểm SHA-256, những thứ đã có trên máy 5090:

| Thứ cần | Nơi đọc |
|---|---|
| Môi trường Python, Qwen của nhóm, Qwen3-4B-Instruct-2507 gốc | `~/NLP-Quantization-5090` |
| Mistral của nhóm | `~/NLP-Quantization-V3` |
| Tập hiệu chuẩn seed 1709 và 1721 | `~/NLP-Quantization-V5.1/data` |
| Đoạn văn bản và hai tệp C4 | `~/NLP-Quantization-W2E` |

## Chạy trong `~/NLP-Quantization-W2F`

| Lệnh | Việc |
|---|---|
| `bash launch.sh tests` | Kiểm thử trên CPU |
| `bash launch.sh prepare` | Dựng nhãn và tập hiệu chuẩn, chỉ dùng CPU |
| `bash start-tmux.sh check` | Chỉ chấm BF16 của ba mô hình, khoảng 10 phút |
| `bash start-tmux.sh run` | Toàn bộ. Bị ngắt thì chạy lại lệnh này để tiếp tục |
| `bash launch.sh status` | Xem tiến độ |

Cần 26 GiB VRAM trống. Kết quả: `work/reports-w2f.zip`. Tính lại mọi bảng từ logits, chỉ cần NumPy: `python replay.py reports-w2f.zip thu-muc-moi`. Đọc `tables/summary.txt` trước.

| Tệp | Nội dung |
|---|---|
| `cells.csv` | Từng mô hình, cách hiệu chuẩn và bộ nhãn: điểm, dao động theo seed, phần mất so với BF16, tỷ lệ trả lời đúng định dạng |
| `scores.csv` | JointAcc, EN, VI theo từng lượt và mã |
| `shift.csv` | Phép cộng ba con số |
| `cost.csv` | Thời gian, VRAM đỉnh |

Gói chứa dữ liệu và logits nội bộ, không công khai.
