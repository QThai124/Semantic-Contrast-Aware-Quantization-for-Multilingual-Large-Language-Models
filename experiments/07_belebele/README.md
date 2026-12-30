# W2H: hiện tượng viết nhầm chữ trên Belebele

Câu hỏi, ngưỡng và cách kết luận nằm trong [PROTOCOL.md](PROTOCOL.md). Dự kiến khoảng 2 giờ trên RTX 5090, tính từ thời gian đo ở W2G.

Gói **không tải gì từ mạng**. Nó đọc, sau khi kiểm SHA-256, những thứ đã có trên máy 5090:

| Thứ cần | Nơi đọc |
|---|---|
| Môi trường Python, Qwen3-4B-Instruct-2507 gốc | `~/NLP-Quantization-5090` |
| Mistral-7B-Instruct-v0.3 gốc | `~/NLP-Quantization-V3` |
| Câu hỏi NLI và kết quả của W2G | `~/NLP-Quantization-W2G/work` |

**W2G phải chạy xong trước**, vì lượt đầu tiên so từng bit với kết quả của nó.

## Chạy

```bash
bash launch.sh tests       # kiểm thử, chỉ dùng CPU
bash launch.sh prepare     # viết mọi câu hỏi, chỉ dùng CPU
bash start-tmux.sh run     # chạy 16 lượt trong tmux nlpw2h
bash launch.sh status      # xem đã xong bao nhiêu
```

Dừng bằng `tmux kill-session -t nlpw2h`. Chạy lại lệnh `run` thì tiếp tục từ lượt đang dở.

Kết quả: `work/reports-w2h.zip` và tệp `.sha256`. Tính lại trên máy khác, chỉ cần NumPy:

```bash
python replay.py reports-w2h.zip thu-muc-moi
```

Sáu tệp `arms.py codec.py common.py engine.py net.py solver.py` giữ nguyên từng byte từ W2B, và kiểm thử xác nhận điều đó.

Không công bố câu hỏi, logits hay trọng số trong gói này khi nhóm chưa quyết định.
