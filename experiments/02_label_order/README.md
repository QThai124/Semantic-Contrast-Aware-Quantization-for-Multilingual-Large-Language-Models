# W2C: 4 lượt kiểm tra mã nhãn của tập hiệu chuẩn

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Gói cần đúng môi trường đã dùng cho W2B: Python V1 ở `~/NLP-Quantization-5090/.venv5090`, mô hình Mistral ở `~/NLP-Quantization-V3/work/teacher/merged`, và 26 GiB VRAM trống.

Dự kiến khoảng 35 phút trên RTX 5090, tính từ thời gian đo ở W2B (480 giây mỗi lượt).

Chạy trên máy GPU, trong `~/NLP-Quantization-W2C`:

| Lệnh | Việc |
|---|---|
| `bash launch.sh tests` | Kiểm thử trên CPU |
| `bash start-tmux.sh run` | Kiểm tra mô hình, mốc BF16, 4 lượt, báo cáo. Chạy lại lệnh này để tiếp tục nếu bị ngắt |
| `bash launch.sh status` | Xem tiến độ |

Kết quả: `work/reports-w2c.zip`. Tính lại mọi bảng từ logits, chỉ cần NumPy: `python replay.py reports-w2c.zip thu-muc-moi`. Đọc `tables/summary.txt` trước.

| Tệp | Nội dung |
|---|---|
| `changes.csv` | Thay đổi so với K012 theo từng mã, kèm khoảng tin cậy |
| `scores.csv` | JointAcc, EN, VI, KL theo từng seed và mã |
| `letters.csv` | Tỷ lệ trả lời bằng chữ cái mà mã 012 hoặc 210 sẽ dùng |
| `calibration.csv` | Prompt hiệu chuẩn so với dev cùng mã |

Gói chứa dữ liệu và logits nội bộ, không công khai.
