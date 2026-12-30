# W2O: cho chữ sẽ dùng vào kho xáo

Đọc `PROTOCOL.md` trước. Cần máy có RTX 5090 đã chạy V4, W2G và W2H (gói đọc câu hỏi từ các thư mục đó) và môi trường V1. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh prepare    # CPU, viết tập câu mẫu
bash start-tmux.sh        # GPU, khoảng 65 phút, có điểm dừng sau khoảng 25 phút. Chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2o.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2o.zip thu-muc-moi`.
