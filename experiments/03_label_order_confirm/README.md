# W2D: 10 lượt kiểm tra tính tổng quát của hiệu chuẩn nhiều mã nhãn

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Gói cần đúng môi trường của W2B: Python V1 ở `~/NLP-Quantization-5090/.venv5090`, Qwen ở `~/NLP-Quantization-5090/work/teacher/merged`, Mistral ở `~/NLP-Quantization-V3/work/teacher/merged`, và 26 GiB VRAM trống.

Dự kiến khoảng 55 phút trên RTX 5090, tính từ thời gian đo ở V6 và W2B.

Chạy trên máy GPU, trong `~/NLP-Quantization-W2D`:

| Lệnh | Việc |
|---|---|
| `bash launch.sh tests` | Kiểm thử trên CPU |
| `bash start-tmux.sh run` | Kiểm tra mô hình, các mốc, 10 lượt, báo cáo. Chạy lại lệnh này để tiếp tục nếu bị ngắt |
| `bash launch.sh status` | Xem tiến độ |

Kết quả: `work/reports-w2d.zip`. Tính lại mọi bảng từ logits, chỉ cần NumPy: `python replay.py reports-w2d.zip thu-muc-moi`. Đọc `tables/summary.txt` trước.

| Tệp | Nội dung |
|---|---|
| `cells.csv` | Từng ô: phần mất do mã trước và sau, mức tăng, khoảng tin cậy |
| `changes.csv` | Thay đổi ở từng mã |
| `scores.csv` | JointAcc, EN, VI, KL theo seed và mã |
| `letters.csv` | Tỷ lệ trả lời bằng chữ cái mà mã 012 sẽ dùng |
| `calibration.csv` | Prompt hiệu chuẩn so với dev cùng mã |

Gói chứa dữ liệu và logits nội bộ, không công khai.
