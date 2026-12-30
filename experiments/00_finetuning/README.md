# Fine-tune hai mô hình cho bài toán NLI

Thí nghiệm 01–04 và một phần thí nghiệm 05, 06, 08 dùng hai mô hình riêng của nhóm, fine-tune từ Qwen3-4B-Instruct-2507 và Mistral-7B-Instruct-v0.3 cho bài toán NLI Anh–Việt. Các kết quả chính trong báo cáo dùng mô hình công khai nên không cần bước này.

| | Qwen | Mistral |
|---|---|---|
| Phương pháp | LoRA hạng 8, alpha 16, dropout 0,05, rồi gộp vào trọng số gốc | như Qwen |
| Dữ liệu huấn luyện | 12.288 câu XNLI phần train, mỗi câu có bản Anh và bản Việt | cùng các câu đó |
| Dữ liệu chọn mô hình | 2.190 câu XNLI phần validation | cùng các câu đó |
| Learning rate, seed | 0,0001; 1234 | 0,0001; 1234 |
| Batch × gộp gradient | 4 × 8 | 2 × 16 |
| Bước được chọn | 576 | 768 |

| Tệp | Nội dung |
|---|---|
| `finetune.py` | Viết dữ liệu từ XNLI, đối chiếu mã băm rồi gọi `tune.py` |
| `tune.py` | Vòng huấn luyện và chọn mô hình, giữ nguyên như lúc tạo hai mô hình |
| `config.json` | Thông số huấn luyện và mã băm của dữ liệu |
| `xnli_ids.json` | Số thứ tự các dòng XNLI đã dùng |

```bash
pip install -r requirements.txt peft==0.18.0
python experiments/00_finetuning/finetune.py qwen --output outputs/qwen3-4b-nli --check-data   # chỉ kiểm dữ liệu, chạy trên CPU
python experiments/00_finetuning/finetune.py qwen --output outputs/qwen3-4b-nli                # huấn luyện, cần GPU 32 GB
```

Mô hình cuối nằm ở `outputs/qwen3-4b-nli/teacher/merged`. Đổi `qwen` thành `mistral` để tạo mô hình thứ hai.

**Đã kiểm tới đâu.** `finetune.py` dựng lại đúng từng byte hai tệp dữ liệu của Qwen. Nhóm chưa chạy lại quá trình huấn luyện sau khi gom mã vào thư mục này, và chưa đối chiếu dữ liệu của Mistral. Nếu dữ liệu viết ra khác bản gốc, chương trình dừng trước khi huấn luyện.
