# W2J: kiểm ý tưởng xáo nhãn bằng công cụ chính thức AutoRound

Đọc `PROTOCOL.md` trước. Cần máy RTX 5090 đã chạy W2G (gói đọc câu hỏi, token trả lời và tập hiệu chuẩn từ thư mục W2G và V4, có kiểm SHA-256) và môi trường `~/NLP-Quantization-AR/venv`. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh data       # CPU, kiểm mọi tệp đầu vào
bash start-tmux.sh        # GPU, khoảng 3,5 giờ, chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2j.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2j.zip thu-muc-moi`.
