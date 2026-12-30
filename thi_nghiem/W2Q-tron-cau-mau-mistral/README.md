# W2Q: trộn hai loại câu mẫu và xáo nhãn trên Mistral-7B, với công cụ chính thức AutoRound

Đọc `PROTOCOL.md` trước. Cần máy RTX 5090 đã chạy W2E, W2G, W2H, W2L, W2N và W2P (gói đọc câu hỏi, câu mẫu, văn bản và mã token từ các thư mục đó và từ V4, có kiểm SHA-256) và môi trường `~/NLP-Quantization-AR/venv`. Không tải gì từ mạng. Cần khoảng 30 GB đĩa trống, giữ lại khoảng 13 GB trọng số nén trong `work/nen`.

```bash
bash launch.sh tests      # CPU
bash launch.sh data       # CPU, viết và kiểm mọi tệp đầu vào
bash start-tmux.sh        # GPU, khoảng 5 giờ (ước lượng), hoặc 1,8 giờ nếu dừng sớm. Chạy tiếp được nếu bị ngắt
bash launch.sh status
```

Kết quả: `work/reports-w2q.zip` và `.sha256`. Tính lại trên máy thường: `python replay.py reports-w2q.zip thu-muc-moi`.

Câu hỏi đọc hiểu: Belebele (Bandarkar và cộng sự), CC BY-SA 4.0, xem `data/SOURCE.md`. Văn bản thường: C4 (allenai/c4), ODC-BY 1.0, không kèm trong gói.
