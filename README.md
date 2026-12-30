# Xáo nhãn khi hiệu chuẩn

*Semantic-Contrast-Aware Quantization for Multilingual Large Language Models*

Nén mô hình ngôn ngữ xuống 2 bit làm nó nhỏ đi gần 7 lần, nhưng có thể làm hỏng một việc rất cơ bản: trả lời bằng đúng ký hiệu mà đề cho. Repo này gồm cách chữa lỗi đó, mã thí nghiệm và kết quả của nhóm trên bài suy luận câu cặp (NLI) Anh–Việt.

## Lỗi

Đề quy định X = suy ra được, Y = không rõ, Z = mâu thuẫn, và yêu cầu trả lời bằng X, Y hoặc Z. Bản nén 2 bit lại viết A, B hoặc C, vì mọi câu mẫu dùng lúc nén đều cho A, B, C.

Lỗi này có cả ở AutoRound, công cụ nén chính thức của Intel, chạy đúng công thức mà tài liệu của nó khuyên dùng cho 2 bit. Cả ba mô hình công khai đã thử, thuộc ba họ Qwen, Mistral và Llama, đều bị: 100% số câu trên Qwen3-4B và Llama-SEA-LION-8B, 99,8% trên Mistral-7B.

## Cách chữa

Thuật toán nén xem trước vài trăm câu mẫu (tập hiệu chuẩn) để biết phần nào của mô hình cần giữ. Thứ gì giống hệt nhau ở mọi câu mẫu thì thuật toán không biết là cần giữ. Vì vậy, mỗi câu mẫu nên dùng ba ký hiệu khác nhau và đổi luôn thứ tự nghĩa:

| | Câu mẫu 1 | Câu mẫu 2 | Câu mẫu 3 |
|---|---|---|---|
| Thường làm | A = suy ra được, B = không rõ, C = mâu thuẫn | như câu 1 | như câu 1 |
| Xáo nhãn | K = suy ra được, T = không rõ, M = mâu thuẫn | gold = không rõ, green = mâu thuẫn, blue = suy ra được | 9 = mâu thuẫn, 6 = suy ra được, 5 = không rõ |

Vẫn đúng các câu đó, không cần đáp án, và không phải sửa thuật toán nén.

## Kết quả chính

AutoRound 0.17.0, công thức khuyên dùng cho 2 bit, trung bình ba tập câu mẫu. Đề dùng X/Y/Z và 1/2/3, là những ký hiệu không có trong câu mẫu nào. JointAcc là phần trăm câu đúng ở cả bản tiếng Anh lẫn bản tiếng Việt.

| Mô hình | Viết nhầm chữ: câu mẫu A/B/C → xáo nhãn | JointAcc: câu mẫu A/B/C → xáo nhãn | JointAcc của bản gốc |
|---|---|---|---|
| Qwen3-4B | 100% → **0%** | 0,0 → **48,2** | 54,3 |
| Mistral-7B | 99,8% → **0%** | 0,0 → **43,4** | 42,5 |
| Llama-SEA-LION-8B | 100% → **0%** | 0,0 → **52,2** | 53,9 |

![Cách thường làm viết nhầm chữ ở gần như mọi câu trên cả ba mô hình, xáo nhãn thì không còn câu nào](bieu_do/1-ky-hieu-moi.svg)

**Hỏi A/B/C/D bình thường cũng gặp lỗi.** Bản nén dùng câu mẫu A/B/C gần như không bao giờ chọn D. Có xáo nhãn thì nó trả lời đúng 73,5% (Qwen3-4B), 48,6% (Mistral-7B) và 36,2% (Llama-SEA-LION-8B) số câu có đáp án D.

**Trộn thêm câu đọc hiểu vào câu mẫu và vẫn xáo nhãn thì tốt nhất.** JointAcc ở câu bốn đáp án:

| Mô hình | Chỉ có câu cặp, xáo nhãn | Trộn hai loại, xáo nhãn | Bản gốc |
|---|---|---|---|
| Qwen3-4B | 49,9 | **73,4** | 82,6 |
| Mistral-7B | 34,9 | **45,9** | 54,7 |
| Llama-SEA-LION-8B | 36,3 | **63,6** | 79,3 |

Trộn mà giữ chữ quen thì chưa đủ. Đề đổi ký hiệu là bản đó lại hỏng: JointAcc ở câu đọc hiểu chỉ còn 0,7 (Qwen3-4B) và 21,7 (Mistral-7B). Llama-SEA-LION-8B chưa chạy cách này.

**Lỗi nhẹ đi khi nén ít hơn.** Cùng công thức trên Qwen3-4B, bản 3 bit viết nhầm chữ ở 9,5% số câu, bản 4 bit 0% (mới một tập câu mẫu).

**Còn thiếu:** bản 2 bit vẫn kém bản gốc, nhất là ở câu đọc hiểu và khi đọc văn bản web. Đủ bảng và phần giới hạn: [ket_qua/README.md](ket_qua/README.md).

## Trang slide nào, xem ở đâu

| Trang slide | Nội dung | Mã | Kết quả |
|---|---|---|---|
| 4–7 | Pipeline, chuẩn bị và xáo câu mẫu | `xao_nhan/cau_mau.py`, `vi_du.py` | |
| 6, D5, D17 | Vì sao phải xáo, thuật toán nén nào bị | `thi_nghiem/W2G-vi-sao-xao-nhan` | [W2G.md](ket_qua/W2G.md) |
| 8–10 | Nén 2 bit và cách làm tròn | `solver.py`, `arms.py` trong W2G và W2I; `worker.py` trong `W2L-autoround` | |
| 11, 12 | Kiểm tra bản nén, chấm điểm | `xao_nhan/cham.py` | |
| 14, D1, D15 | Kết quả 1: nhầm chữ về 0% | `W2L-autoround`, `W2N-bon-dap-an` | [mục 1](ket_qua/README.md) |
| 15, D2, D12 | Kết quả 2: đáp án D | `W2N-bon-dap-an` | [mục 2](ket_qua/README.md) |
| 16, D11, D16 | Kết quả 3: trộn thêm câu đọc hiểu | `W2P-tron-cau-mau`, `W2Q-tron-cau-mau-mistral` | [mục 3](ket_qua/README.md), [W2Q.md](ket_qua/W2Q.md) |
| 17, D4, D18 | Kết quả 4: các cách sửa khác | `W2I-cac-cach-sua` | [mục 4](ket_qua/README.md) |
| D3 | Hai bài phụ | `W2O-kho-du-chu` | [mục 6](ket_qua/README.md) |
| D19 | So với các cách nén hiện có | | [mục 5](ket_qua/README.md) |
| D10 | Bài liên quan | | [bai-lien-quan.md](tai_lieu/bai-lien-quan.md) |
| D13, D20 | Bên trong mô hình, giới hạn | | [mục 7 và 8](ket_qua/README.md) |
| Không có trên slide | Mô hình thứ ba, thuộc họ Llama | `W2R-mo-hinh-thu-ba` | [W2R.md](ket_qua/W2R.md), [báo cáo](bao_cao/Bao-cao-xao-nhan.pdf) |
| Các trang còn lại | Dữ liệu, luật chốt trước, các bước đã đi | [thi_nghiem](thi_nghiem/README.md) | [hoi-dap.md](tai_lieu/hoi-dap.md) |

Kiểm thử `tests/test_so_lieu.py` tính lại số trên 15 trang slide từ bảng gốc: 6, 14–17, D2, D3, D5, D11, D12, D15–D19.

## Chạy thử

Cần Python 3.10 trở lên. Không cần cài thêm thư viện và không cần GPU.

```bash
python vi_du.py                      # in câu mẫu trước và sau khi xáo, rồi chấm thử
python -m unittest discover tests    # kiểm thử, có so số trên slide và tài liệu với bảng gốc
python bieu_do/ve_bieu_do.py         # vẽ lại bốn biểu đồ từ bảng gốc
```

Viết câu mẫu cho dữ liệu của mình:

```python
from xao_nhan import calibration

premises = [
    [("Lan is reading a book in the library.",
      ["Lan is indoors.", "Lan is reading a novel.", "Lan is swimming in the sea."])],
]
prompts = calibration(premises, "xao_loai", seed=1009)
```

Đưa các câu này qua mẫu hội thoại của mô hình rồi dùng làm tập hiệu chuẩn cho thuật toán nén. Khi dùng thật, hãy tự khai báo kho ký hiệu (tham số `pools`) sao cho có đủ mọi ký hiệu sẽ gặp, và cho mọi loại câu hỏi sẽ gặp vào câu mẫu.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `xao_nhan/` | Thư viện nhỏ: viết câu mẫu có xáo nhãn, chấm câu trả lời |
| `vi_du.py`, `tests/` | Ví dụ và kiểm thử, chạy trên CPU |
| `thi_nghiem/` | Mã của tám gói thí nghiệm, đúng như đã chạy trên RTX 5090 |
| `ket_qua/` | Kết quả, giới hạn và bảng tổng hợp của từng gói |
| `bieu_do/` | Bốn biểu đồ và chương trình vẽ chúng |
| `tai_lieu/` | [Giải thích từ đầu](tai_lieu/giai-thich-tu-dau.md) cho người mới, [hỏi và đáp](tai_lieu/hoi-dap.md), [bài liên quan](tai_lieu/bai-lien-quan.md) |
| `slide/` | Slide thuyết trình ngày 30/12/2026, viết bằng Beamer, biên dịch bằng XeLaTeX |
| `bao_cao/` | [Báo cáo](bao_cao/Bao-cao-xao-nhan.pdf) của nhóm, 13 trang, kèm nguồn LaTeX. Có cả ba mô hình |

Với cùng các câu của thí nghiệm, hàm `calibration` viết lại đúng từng token các tập câu mẫu đã dùng (đã đối chiếu trên ba tập của Qwen3-4B). Câu hỏi, câu trả lời từng câu và trọng số không nằm trong repo; nguồn dữ liệu ghi ở [thi_nghiem/README.md](thi_nghiem/README.md).

## Nhóm thực hiện

Bài tập lớn môn Xử lí ngôn ngữ tự nhiên, Trường Đại học Công nghệ, ĐHQGHN.

| Họ và tên | Mã sinh viên |
|---|---|
| Nguyễn Thiên Trường | 24022480 |
| Tống Quang Thái | 24022450 |
| Nguyễn Đức Mạnh | 24022394 |

## Tài liệu tham khảo

- ACBQ: Adaptive Cross-Block Quantization of Large Language Models. [ACL 2026](https://aclanthology.org/2026.acl-long.1971/)
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration. [arXiv 2504.02692](https://arxiv.org/abs/2504.02692)
- LoaQ: Layer-wise Output Approximation Quantization. [arXiv 2509.06297](https://arxiv.org/abs/2509.06297)
- AutoRound: Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs. [arXiv 2309.05516](https://arxiv.org/abs/2309.05516)
- XNLI: Evaluating Cross-lingual Sentence Representations. [arXiv 1809.05053](https://arxiv.org/abs/1809.05053)
- The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. [arXiv 2308.16884](https://arxiv.org/abs/2308.16884)
