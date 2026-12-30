# W2P: 3 và 4 bit, và trộn hai loại câu mẫu, với công cụ chính thức AutoRound

Đọc `PROTOCOL.md` trước. Cần máy RTX 5090 đã chạy W2G, W2H, W2L và W2N (gói đọc câu hỏi, câu mẫu và mã token từ các thư mục đó và từ V4, có kiểm SHA-256) và môi trường `~/NLP-Quantization-AR/venv`. Không tải gì từ mạng.

```bash
bash launch.sh tests      # CPU
bash launch.sh data       # CPU, viết và kiểm mọi tệp đầu vào
bash start-tmux.sh        # GPU, khoảng 2 tới 5,5 giờ (ước lượng), tùy các điều kiện trong PROTOCOL.md. Chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2p.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2p.zip thu-muc-moi`.

Câu hỏi đọc hiểu: Belebele (Bandarkar và cộng sự), CC BY-SA 4.0, xem `data/SOURCE.md`.
