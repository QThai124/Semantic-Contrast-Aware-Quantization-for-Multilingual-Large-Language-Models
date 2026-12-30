# Xáo nhãn trong tập hiệu chuẩn khi lượng tử hóa mô hình ngôn ngữ xuống 2 bit

*Semantic-Contrast-Aware Quantization for Multilingual Large Language Models*

Lượng tử hóa 2 bit có thể khiến mô hình ngôn ngữ không còn trả lời bằng đúng ký hiệu đáp án trong prompt. Kho mã này gồm phương pháp **xáo nhãn** để khắc phục lỗi đó, mã nguồn của toàn bộ thí nghiệm, kết quả và báo cáo của nhóm trên bài toán suy luận ngôn ngữ tự nhiên (NLI) và đọc hiểu, bằng tiếng Anh và tiếng Việt.

**[Báo cáo (PDF)](report/report.pdf)** · [Kết quả đầy đủ](results/README.md) · [Các thí nghiệm](experiments/README.md) · [Giải thích cho người mới](docs/introduction.md) · [Hỏi và đáp](docs/faq.md)

## Mục lục

1. [Vấn đề và phương pháp](#1-vấn-đề-và-phương-pháp)
2. [Kết quả chính](#2-kết-quả-chính)
3. [Cài đặt](#3-cài-đặt)
4. [Sử dụng](#4-sử-dụng)
5. [Tái lập kết quả](#5-tái-lập-kết-quả)
6. [Cấu trúc kho mã](#6-cấu-trúc-kho-mã)
7. [Dữ liệu và mô hình](#7-dữ-liệu-và-mô-hình)
8. [Giới hạn](#8-giới-hạn)
9. [Nhóm thực hiện](#9-nhóm-thực-hiện)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

## 1. Vấn đề và phương pháp

**Lỗi.** Prompt quy định X = suy ra được, Y = không rõ, Z = mâu thuẫn và yêu cầu trả lời bằng X, Y hoặc Z. Bản 2 bit lại viết A, B hoặc C, vì mọi câu mẫu dùng khi lượng tử hóa đều có đáp án A, B, C. Lỗi này xuất hiện cả với AutoRound, công cụ chính thức của Intel, chạy đúng công thức khuyên dùng cho 2 bit.

**Nguyên nhân.** Chữ viết nhầm đến từ tập hiệu chuẩn, tức vài trăm câu mẫu mà thuật toán dựa vào để chọn cách làm tròn trọng số. Khi nhóm đổi A/B/C trong câu mẫu thành K/P/R và lượng tử hóa Mistral-7B bằng LoaQ-R, bản 2 bit viết K, P hoặc R ở 37,2% số câu và không lần nào viết A, B, C. Nếu mọi câu mẫu dùng cùng một bộ ký hiệu, thuật toán không có dấu hiệu nào để giữ lại phần đọc ký hiệu trong prompt.

**Xáo nhãn.** Mỗi câu mẫu dùng một bộ ký hiệu khác nhau, và thứ tự nghĩa của ba ký hiệu cũng thay đổi:

| | Câu mẫu 1 | Câu mẫu 2 | Câu mẫu 3 |
|---|---|---|---|
| Nhãn cố định | A = suy ra được, B = không rõ, C = mâu thuẫn | như câu 1 | như câu 1 |
| **Xáo nhãn** | K = suy ra được, T = không rõ, M = mâu thuẫn | gold = không rõ, green = mâu thuẫn, blue = suy ra được | 9 = mâu thuẫn, 6 = suy ra được, 5 = không rõ |

Cách này giữ nguyên nội dung và số lượng câu mẫu, không cần đáp án và không sửa thuật toán lượng tử hóa.

## 2. Kết quả chính

AutoRound 0.17.0 với công thức khuyên dùng cho 2 bit, trung bình trên ba tập câu mẫu, đơn vị %. *Ký hiệu mới* là X/Y/Z và 1/2/3, không xuất hiện trong câu mẫu nào. *Nhầm chữ* là viết một chữ cái không có trong prompt. *JointAcc* là tỷ lệ câu trả lời đúng ở cả bản tiếng Anh và bản tiếng Việt.

| Mô hình | Nhầm chữ, nhãn cố định | Nhầm chữ, xáo nhãn | JointAcc, nhãn cố định | JointAcc, xáo nhãn | JointAcc, gốc 16 bit |
|---|---|---|---|---|---|
| Qwen3-4B | 100,0 | **0,0** | 0,0 | **48,2** | 54,3 |
| Mistral-7B | 99,8 | **0,0** | 0,0 | **43,4** | 42,5 |
| Llama-SEA-LION-8B | 100,0 | **0,0** | 0,0 | **52,2** | 53,9 |

![Với nhãn cố định, cả ba mô hình viết nhầm chữ ở gần như mọi câu; với xáo nhãn thì không còn câu nào](figures/01_new_symbols.svg)

**Prompt A/B/C/D thông thường cũng gặp lỗi.** Với nhãn cố định, bản 2 bit gần như không bao giờ chọn D: 0, 2 và 4 lần trong 6.372 câu trả lời của mỗi mô hình, dù D đúng ở một phần tư số câu. Với xáo nhãn, tỷ lệ trả lời đúng khi D đúng đạt 73,5% trên Qwen3-4B, 48,6% trên Mistral-7B và 36,2% trên Llama-SEA-LION-8B.

**Trộn thêm câu đọc hiểu vào câu mẫu giúp bài đọc hiểu, nhưng vẫn cần xáo nhãn.** JointAcc với prompt đọc hiểu:

| Mô hình | Prompt | Câu cặp, xáo nhãn | Trộn hai loại, nhãn cố định | Trộn hai loại, xáo nhãn | Gốc 16 bit |
|---|---|---|---|---|---|
| Qwen3-4B | A/B/C/D | 49,9 | 73,8 | 73,4 | 82,6 |
| Qwen3-4B | Ký hiệu mới | 45,4 | 0,7 | **70,6** | 80,7 |
| Mistral-7B | A/B/C/D | 34,9 | 48,7 | 45,9 | 54,7 |
| Mistral-7B | Ký hiệu mới | 34,6 | 21,7 | **49,1** | 58,4 |
| Llama-SEA-LION-8B | A/B/C/D | 36,3 | – | 63,6 | 79,3 |
| Llama-SEA-LION-8B | Ký hiệu mới | 30,1 | – | **60,1** | 77,7 |

Với A/B/C/D, phần tăng là nhờ trộn. Khi prompt dùng ký hiệu mới (W/X/Y/Z và 1/2/3/4), chỉ bản xáo nhãn còn dùng được. Llama-SEA-LION-8B không chạy cấu hình trộn với nhãn cố định.

## 3. Cài đặt

Cần Python 3.10 trở lên. In câu mẫu, chạy kiểm thử và vẽ biểu đồ chỉ dùng thư viện chuẩn, không cần cài gì thêm.

Để lượng tử hóa và đánh giá mô hình, cần GPU NVIDIA hỗ trợ bfloat16 và các thư viện trong `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

| Mô hình | Bộ nhớ GPU khi lượng tử hóa | Bộ nhớ GPU khi đánh giá | Thời gian lượng tử hóa trên RTX 5090 |
|---|---|---|---|
| Qwen3-4B | 4,5–5,4 GiB | 9,4 GiB | 14–17 phút |
| Mistral-7B | 11,0–15,6 GiB | 15,8 GiB | 31–45 phút |
| Llama-SEA-LION-8B | 8,8–10,2 GiB | 18,9 GiB | 25–28 phút |

## 4. Sử dụng

### Xem câu mẫu trước và sau khi xáo nhãn

```bash
python -m label_shuffle demo
```

### Lượng tử hóa một mô hình bằng một lệnh

```bash
python -m label_shuffle quantize --model Qwen/Qwen3-4B-Instruct-2507 --output outputs/qwen3-4b-symbols
```

Lệnh này tải dữ liệu và mô hình nếu chưa có, viết 768 câu mẫu đã xáo nhãn, lượng tử hóa xuống 2 bit bằng AutoRound, rồi đánh giá mô hình vừa tạo với prompt A/B/C, X/Y/Z và 1/2/3. Kết quả lưu ở `outputs/qwen3-4b-symbols/scores.json`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--labels` | `symbols` (mặc định): xáo nhãn. `fixed`: nhãn cố định. `meaning`: chỉ đổi thứ tự nghĩa. `letters`: chỉ xáo chữ in hoa và thứ tự nghĩa |
| `--mixed` | Trộn 108 câu đọc hiểu vào tập câu mẫu |
| `--seed` | Tập câu mẫu: `1009` (mặc định), `1031` hoặc `1201` |
| `--bits` | `2` (mặc định), `3` hoặc `4` |
| `--recipe` | `best` (mặc định): công thức khuyên dùng, 1.000 bước. `default`: cấu hình mặc định, 200 bước |
| `--reading` | Đánh giá thêm bằng câu đọc hiểu bốn đáp án |
| `--packed` | Lưu thêm bản đóng gói ở `<output>/packed`, cần cài `auto-round` để mở |
| `--data` | Thư mục dữ liệu, mặc định là `data` |

Mặc định, trọng số đã làm tròn được lưu ở dạng bfloat16 để mở bằng `transformers` như mô hình thường. Tệp này vẫn nặng bằng bản gốc; dùng `--packed` nếu cần tệp nhỏ.

### Đánh giá một mô hình có sẵn

```bash
python -m label_shuffle evaluate --model Qwen/Qwen3-4B-Instruct-2507 --reading
```

### Dùng xáo nhãn cho dữ liệu và công cụ khác

```python
from label_shuffle import calibration

premises = [
    [("Lan is reading a book in the library.",
      ["Lan is indoors.", "Lan is reading a novel.", "Lan is swimming in the sea."])],
]   # ba giả thuyết theo thứ tự: suy ra được, không rõ, mâu thuẫn
prompts = calibration(premises, "symbols", seed=1009)
```

Đưa các prompt này qua mẫu hội thoại của mô hình rồi dùng làm tập hiệu chuẩn cho thuật toán bất kỳ. Khi áp dụng thực tế, nên khai báo kho ký hiệu (tham số `pools`) có đủ mọi ký hiệu sẽ gặp, và đưa mọi loại câu hỏi sẽ gặp vào câu mẫu.

## 5. Tái lập kết quả

**Đối chiếu số liệu trên CPU, dưới một phút.**

```bash
python -m unittest discover tests             # tính lại số trong báo cáo và tài liệu từ bảng gốc
python figures/plot_results.py                # vẽ lại bốn biểu đồ
python experiments/assemble.py --check        # mã của 16 thí nghiệm còn đúng mã băm lúc chạy
```

**Chạy lại các cấu hình AutoRound.** Mỗi hàng dưới đây là một cấu hình trong báo cáo; chạy với cả ba giá trị `--seed` rồi lấy trung bình.

| Trong báo cáo | Lệnh `python -m label_shuffle quantize --model … --output …` thêm |
|---|---|
| Kết quả chính, nhãn cố định | `--labels fixed --reading` |
| Kết quả chính, xáo nhãn | `--labels symbols --reading` |
| Trộn hai loại, nhãn cố định | `--labels fixed --mixed --reading` |
| Trộn hai loại, xáo nhãn | `--labels symbols --mixed --reading` |
| Số bit | `--labels fixed` hoặc `symbols`, thêm `--bits 3` hoặc `--bits 4` |
| Vai trò của từng phần xáo nhãn | `--recipe default`, lần lượt với `fixed`, `meaning`, `letters`, `symbols` |

Lệnh này dựng lại các tập câu mẫu và prompt kiểm tra giống bản đã dùng từng token (đã đối chiếu mã băm với tokenizer của Qwen3-4B).

**Chạy các thuật toán khác.** GPTQ, GPTAQ-R, LoaQ-R và ACBQ-R nằm trong mã gốc của từng thí nghiệm. Xem [experiments/README.md](experiments/README.md) để biết cách ráp lại một gói, và [experiments/00_finetuning](experiments/00_finetuning/README.md) để tạo hai mô hình fine-tune.

## 6. Cấu trúc kho mã

```text
label_shuffle/     Thư viện và lệnh chung
  prompts.py         viết câu mẫu và prompt kiểm tra, xáo nhãn
  data.py            tải XNLI và Belebele, dựng lại hoặc chọn mới các tập câu
  quantization.py    lượng tử hóa bằng AutoRound
  evaluation.py      đưa prompt cho mô hình và đọc câu trả lời
  scoring.py         tính nhầm chữ, trả lời lạc, JointAcc và khoảng tin cậy
experiments/       Mã của 16 thí nghiệm, đánh số theo trình tự, và mã fine-tune
results/           Kết quả, giới hạn và bảng gốc của từng thí nghiệm
figures/           Bốn biểu đồ và chương trình vẽ
report/            Báo cáo 13 trang (PDF và nguồn LaTeX)
docs/              Giải thích cho người mới, hỏi và đáp, các nghiên cứu liên quan
tests/             Kiểm thử thư viện và đối chiếu số liệu, chạy trên CPU
```

Biên dịch báo cáo: chạy `xelatex report.tex` hai lần trong thư mục `report`.

## 7. Dữ liệu và mô hình

| Tên | Dùng để | Nguồn và phiên bản |
|---|---|---|
| XNLI, tiếng Anh và tiếng Việt | Câu mẫu, prompt kiểm tra NLI, fine-tune | [facebook/xnli](https://huggingface.co/datasets/facebook/xnli) `b8dd5d7` |
| Belebele, tiếng Anh và tiếng Việt | Câu mẫu và prompt đọc hiểu | [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) `c8e56b6`, giấy phép CC BY-SA 4.0 |
| Qwen3-4B | Mô hình | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) `cdbee75` |
| Mistral-7B | Mô hình | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) `c170c70` |
| Llama-SEA-LION-8B | Mô hình của AI Singapore, dựng trên Llama 3.1 8B | [aisingapore/Llama-SEA-LION-v3-8B-IT](https://huggingface.co/aisingapore/Llama-SEA-LION-v3-8B-IT) `8c47429` |

Kho mã không chứa nội dung câu hỏi, câu trả lời của từng câu và trọng số mô hình. `python -m label_shuffle data` tải dữ liệu từ nguồn gốc rồi đối chiếu SHA-256; kho chỉ lưu số thứ tự của các câu đã dùng. Câu mẫu và prompt kiểm tra không có chung tiền đề hay đoạn văn nào. Để chọn tiền đề mới từ XNLI, thêm `--select <số tiền đề>`.

## 8. Giới hạn

- Bản 2 bit vẫn kém bản gốc, nhất là ở câu đọc hiểu và văn bản web. Với prompt đọc hiểu A/B/C/D, bản tốt nhất còn kém 9,2 điểm phần trăm trên Qwen3-4B, 8,8 trên Mistral-7B và 15,7 trên Llama-SEA-LION-8B.
- Nếu prompt đọc hiểu luôn dùng A/B/C/D thì xáo nhãn không có lợi: khi đã trộn hai loại câu mẫu, JointAcc thấp hơn nhãn cố định 0,4 điểm phần trăm trên Qwen3-4B và 2,7 trên Mistral-7B.
- Mức độ lỗi tùy thuật toán. GPTAQ-R chỉ nhầm chữ ở 0,6% (Qwen3-4B) và 4,3% (Mistral-7B). ACBQ-R, bản nhóm cài đặt lại, chưa được xáo nhãn khắc phục.
- Thí nghiệm chỉ gồm hai loại bài toán trắc nghiệm, hai ngôn ngữ, và chỉ xét token đầu tiên của câu trả lời.
- Lệnh `quantize` gom lại mã của các thí nghiệm AutoRound. Nhóm đã chạy thử trọn lệnh này trên Qwen3-0.6B, ở 2 bit với câu cặp và ở 3 bit với câu mẫu trộn, chưa chạy lại ba mô hình trong báo cáo.

Phân tích đầy đủ nằm trong [báo cáo](report/report.pdf) và [results/README.md](results/README.md).

## 9. Nhóm thực hiện

Nhóm 8, bài tập lớn môn Xử lí ngôn ngữ tự nhiên, Trường Đại học Công nghệ, ĐHQGHN.

| Họ và tên | Mã sinh viên |
|---|---|
| Nguyễn Thiên Trường | 24022480 |
| Tống Quang Thái | 24022450 |
| Nguyễn Đức Mạnh | 24022394 |

## 10. Tài liệu tham khảo

- ACBQ: Adaptive Cross-Block Quantization of Large Language Models. [ACL 2026](https://aclanthology.org/2026.acl-long.1971/)
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration. [arXiv 2504.02692](https://arxiv.org/abs/2504.02692)
- LoaQ: Layer-wise Output Approximation Quantization. [arXiv 2509.06297](https://arxiv.org/abs/2509.06297)
- AutoRound: Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs. [arXiv 2309.05516](https://arxiv.org/abs/2309.05516)
- XNLI: Evaluating Cross-lingual Sentence Representations. [arXiv 1809.05053](https://arxiv.org/abs/1809.05053)
- The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. [arXiv 2308.16884](https://arxiv.org/abs/2308.16884)

Các nghiên cứu gần nhất với đề tài: [docs/related_work.md](docs/related_work.md).
