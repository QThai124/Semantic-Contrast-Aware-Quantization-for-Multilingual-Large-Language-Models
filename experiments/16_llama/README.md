# W2R: mô hình công khai thứ ba, họ Llama

Một câu hỏi: lỗi nhãn đáp án của bản nén 2 bit và cách chữa bằng xáo nhãn có lặp lại ở một mô hình thuộc họ khác không? Thiết kế, luật và dự đoán nằm trong `PROTOCOL.md`, viết trước khi chạy.

## Cần có trên máy

- Môi trường `~/NLP-Quantization-AR/venv` (AutoRound 0.17.0, đúng các phiên bản trong `protocol.json`).
- Mô hình ở `~/NLP-Quantization-models/Llama-SEA-LION-v3-8B-IT`, đúng mã SHA-256 trong `protocol.json`.
- Các tệp câu hỏi và câu mẫu của V4, W2E, W2G, W2H, W2L, W2N, W2P, W2Q. Gói chỉ đọc, kiểm mã trước khi dùng, không sửa.
- Card còn trống 28 GiB. Thiếu thì chương trình chờ.

## Chạy

```bash
bash launch.sh tests                          # chỉ CPU
bash launch.sh data                           # chỉ CPU, viết và kiểm mọi câu
bash start-tmux.sh run                        # chạy ngay
bash start-tmux.sh run "2026-12-30 01:00 UTC" # hẹn giờ
bash launch.sh status
```

Ngắt giữa chừng thì chạy lại đúng lệnh cũ, lượt đã xong không chạy lại. Xong thì có `work/reports-w2r.zip` kèm mã SHA-256.

## Dựng lại bảng trên máy khác, không cần GPU

```bash
python replay.py reports-w2r.zip thu-muc-moi
```

## Tệp

| Tệp | Việc |
|---|---|
| `protocol.json` | Mọi thông số, ngưỡng, mã SHA-256 |
| `prepare.py` | Viết câu cho mô hình mới, sau khi viết lại đúng từng mã các tệp của hai mô hình trước |
| `worker.py` | Một lượt: nén bằng công cụ chính thức ở một tiến trình riêng, rồi hỏi |
| `report.py` | Bảng, năm luật, ba điều kiện |
| `run.py` | Thứ tự chạy, khóa, xuất kết quả |
| `test_w2r.py` | Kiểm thử |

Bản nén được giữ lại ở `work/nen` (khoảng 2,3 GB một bản) để sau này hỏi thêm mà không phải nén lại. Câu hỏi, câu mẫu, văn bản và trọng số không nằm trong tệp kết quả.

Mô hình: AI Singapore, Llama 3.1 Community License. Belebele: CC BY-SA 4.0. C4: ODC-BY 1.0.
