# W2L: xáo cả loại ký hiệu với công cụ chính thức AutoRound

Đọc `PROTOCOL.md` trước. Cần máy RTX 5090 đã chạy W2E, W2G và W2J (gói đọc câu hỏi, tập hiệu chuẩn và văn bản C4 từ các thư mục đó, có kiểm SHA-256) và môi trường `~/NLP-Quantization-AR/venv`. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh data       # CPU, viết và kiểm mọi tệp đầu vào
bash start-tmux.sh        # GPU, chặng đầu 4 lượt khoảng 1 giờ rồi tự chấm; đạt thì chạy nốt 13 lượt (tổng khoảng 6–7 giờ, ước lượng). Chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2l.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2l.zip thu-muc-moi`.
