# W2G: xác nhận mô hình 2 bit viết chữ của tập hiệu chuẩn

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Dự kiến khoảng 7 giờ trên RTX 5090, tính từ thời gian đo ở W2F.

Gói **không tải gì từ mạng**. Nó đọc, sau khi kiểm SHA-256, những thứ đã có trên máy 5090:

| Thứ cần | Nơi đọc |
|---|---|
| Môi trường Python, Qwen của nhóm, Qwen3-4B-Instruct-2507 gốc | `~/NLP-Quantization-5090` |
| Mistral của nhóm, Mistral-7B-Instruct-v0.3 gốc | `~/NLP-Quantization-V3` |
| Chín tập hiệu chuẩn chưa dùng ở 2 bit | `~/NLP-Quantization-V4/data` |

## Chạy trong `~/NLP-Quantization-W2G`

| Lệnh | Việc |
|---|---|
| `bash launch.sh tests` | Kiểm thử trên CPU |
| `bash launch.sh prepare` | Dựng mọi câu hỏi, chỉ dùng CPU |
| `bash start-tmux.sh check` | Chỉ chấm BF16 của bốn mô hình, khoảng 10 phút |
| `bash start-tmux.sh run` | Toàn bộ. Bị ngắt thì chạy lại lệnh này để tiếp tục |
| `bash launch.sh status` | Xem tiến độ |

Cần 26 GiB VRAM và 16 GiB RAM trống. Muốn lấy lại máy giữa chừng thì `tmux kill-session -t nlpw2g`, chỉ mất lượt đang chạy (tối đa khoảng 8 phút).

Kết quả: `work/reports-w2g.zip`. Tính lại mọi bảng từ câu trả lời đã lưu, chỉ cần NumPy: `python replay.py reports-w2g.zip thu-muc-moi`. Đọc `tables/summary.txt` trước.

| Tệp | Nội dung |
|---|---|
| `runs.csv` | Từng lượt, bài toán và bộ ký hiệu: JointAcc tự viết và ép chọn, tỷ lệ viết nhầm chữ, tỷ lệ ngoài ký hiệu cho sẵn |
| `layers.csv` | Còn viết nhầm bao nhiêu khi trả trọng số BF16 cho từng nhóm lớp |
| `cost.csv` | Thời gian, VRAM đỉnh |

Gói chứa dữ liệu và logits nội bộ, không công khai.
