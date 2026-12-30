# W2M: ghép LoaQ-R với cách chỉnh của ACBQ

Đọc `PROTOCOL.md` trước. Cần máy có RTX 5090 đã chạy W2G (gói đọc câu hỏi kiểm và token trả lời từ thư mục đó) và môi trường V1. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh prepare    # CPU, viết tập câu mẫu
bash start-tmux.sh        # GPU, 25 phút rồi có điểm dừng; nếu đạt thì tổng cộng khoảng 3 giờ 40 phút. Chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2m.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2m.zip thu-muc-moi`.
