# W2B: 12 lượt baseline mạnh ở W2 trên RTX 5090

Gói này trả lời một câu hỏi: **phần JointAcc mất ở W2 là do W2 khó, hay do GPTQ cũ dùng lưới quá yếu?** Có 3 nhánh (`GPTQ-clip`, `GPTAQ-R`, `LoaQ-R`) × 2 mô hình × 2 tập hiệu chuẩn. BF16, GPTQ và ACBQ-R dùng lại logits V6. Thiết kế và luật quyết định nằm trong [PROTOCOL.md](PROTOCOL.md).

**Dự kiến 1–2 giờ** (ước tính từ thời gian chạy V6, chưa đo trên 5090). Cần ít nhất 26 GiB VRAM trống và khoảng 1 GiB đĩa. Trọng số nén không được lưu lại.

## 1. Cần có sẵn trên máy GPU

Giống V6, không phải tải thêm gì:

| Thứ cần | Vị trí |
|---|---|
| Môi trường V1 | `~/NLP-Quantization-5090/.venv5090/bin/python` |
| Qwen3-4B, bước 576 | `~/NLP-Quantization-5090/work/teacher/merged` |
| Mistral-7B, bước 768 | `~/NLP-Quantization-V3/work/teacher/merged` |

Gói cài vào thư mục riêng `~/NLP-Quantization-W2B` và không sửa gì trong thư mục V1–V6. Không chạy cùng lúc với V6 vì chung một GPU.

## 2. Chạy

Mở PowerShell tại thư mục chứa `NLP-Quantization-W2B` và `dist`. Đổi `USER@HOST` thành địa chỉ SSH của máy GPU.

```powershell
.\NLP-Quantization-W2B\Start-W2B.ps1 -Server USER@HOST
```

Script kiểm tra SHA-256, chép gói sang máy GPU rồi mở phiên tmux `nlpw2b`. Trình tự: kiểm tra mô hình, đối chiếu BF16 với V6, chạy 12 lượt, xuất báo cáo. Lượt nặng nhất (Mistral, LoaQ-R) chạy đầu tiên để lộ sớm lỗi thiếu bộ nhớ.

- Rời tmux mà vẫn để máy chạy: **Ctrl+B**, thả ra, rồi bấm **D**.
- Chỉ kiểm tra máy và mốc BF16 trước: thêm `-Stage check`. Đạt rồi thì chạy lại với `-Resume`.

## 3. Xem tiến độ, chạy tiếp

```powershell
.\NLP-Quantization-W2B\Start-W2B.ps1 -Server USER@HOST -Status
```

```powershell
.\NLP-Quantization-W2B\Start-W2B.ps1 -Server USER@HOST -Resume
```

Nếu bị ngắt, `-Resume` giữ các lượt đã xong và chạy lại lượt dở từ đầu. Đừng sửa mã hay cấu hình giữa chừng: khóa giao thức sẽ từ chối chạy tiếp.

## 4. Lấy kết quả

Chờ dòng `Completed run`, rồi:

```powershell
.\NLP-Quantization-W2B\Get-W2B.ps1 -Server USER@HOST
```

Script tải `reports-w2b.zip`, kiểm SHA-256 và tính lại mọi bảng từ logits. Cần Python 3.10 trở lên có NumPy (dùng `-PythonBin` để chỉ đường dẫn khác). Đọc `summary.txt` trước. Các bảng còn lại:

| Tệp | Nội dung |
|---|---|
| `recovery.csv` | Phần lấy lại của từng nhánh, kèm khoảng tin cậy |
| `comparisons.csv` | Hiệu từng cặp nhánh, theo 6 mã và theo mã 012 |
| `scores.csv` | JointAcc, EN, VI và KL theo từng seed, từng mã |
| `calibration.csv` | Tập hiệu chuẩn so với dev, để xem mức khớp quá mức |
| `cost.csv` | Thời gian, VRAM đỉnh, số bit thực mỗi trọng số |

## 5. Khi có lỗi

| Thông báo | Cách xử lý |
|---|---|
| `Need 26 GiB free` | Tắt tiến trình khác trên GPU rồi `-Resume` |
| `BF16 no longer matches V6` | Dừng lại. Số cũ và mới không còn so được với nhau, cần xem lại driver hoặc môi trường |
| `Checkpoint mismatch` | Mô hình trên máy khác bản V6 đã dùng |
| `Stale run lock` | Mã hoặc cấu hình đã bị sửa sau khi bắt đầu |

Nhật ký đầy đủ ở `~/NLP-Quantization-W2B/work/run-w2b.log`. Gói chứa dữ liệu và logits nội bộ, không công khai.

Kiểm thử trên CPU, từ thư mục gói trên máy GPU: `bash launch.sh tests`.
