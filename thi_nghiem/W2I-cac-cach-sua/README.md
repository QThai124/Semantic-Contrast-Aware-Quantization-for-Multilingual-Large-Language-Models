# W2I: chứng minh ý tưởng xáo nhãn khi hiệu chuẩn

Đọc `PROTOCOL.md` trước. Cần máy có RTX 5090 đã chạy W2G (gói đọc câu hỏi kiểm và token trả lời từ thư mục đó), môi trường V1 và hai tệp C4 của W2E. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh prepare    # CPU, viết tập hiệu chuẩn
bash start-tmux.sh        # GPU, khoảng 10 giờ, chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2i.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2i.zip thu-muc-moi`.
