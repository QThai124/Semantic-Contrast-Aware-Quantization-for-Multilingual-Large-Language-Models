# Xáo nhãn trong tập hiệu chuẩn giúp giảm lỗi sai ký hiệu đáp án ở mô hình ngôn ngữ 2 bit

*Semantic-Contrast-Aware Quantization for Multilingual Large Language Models*

Lượng tử hóa 2 bit có thể khiến mô hình ngôn ngữ không còn trả lời bằng đúng ký hiệu đáp án trong prompt. Kho mã này gồm phương pháp **xáo nhãn** để khắc phục lỗi đó, mã nguồn để chạy lại các kết quả, bảng số liệu và báo cáo, trên bài toán suy luận ngôn ngữ tự nhiên (NLI) và đọc hiểu bằng tiếng Anh và tiếng Việt.

**[Báo cáo (PDF)](report/report.pdf)** · [Bảng số liệu gốc](results/README.md)

## 1. Vấn đề và phương pháp

**Lỗi.** Prompt quy định X = suy ra được, Y = không rõ, Z = mâu thuẫn và yêu cầu trả lời bằng X, Y hoặc Z. Bản 2 bit lại viết A, B hoặc C, đúng bộ ký hiệu lặp lại ở mọi câu mẫu dùng khi lượng tử hóa. Lỗi này xuất hiện cả với AutoRound, công cụ chính thức của Intel, chạy đúng công thức khuyên dùng cho 2 bit.

**Nguyên nhân có thể.** Thuật toán dựa vào tập hiệu chuẩn, tức vài trăm câu mẫu, để chọn cách làm tròn trọng số. Khi nhóm đổi A/B/C trong câu mẫu thành K/P/R và lượng tử hóa Mistral-7B bằng LoaQ-R, bản 2 bit viết K, P hoặc R ở 37,2% số câu và không lần nào viết A, B, C. Giả thuyết của nhóm là khi mọi câu mẫu dùng cùng một bộ ký hiệu, việc mất phần đọc ký hiệu trong prompt hầu như không làm tăng sai số trên tập hiệu chuẩn, nên thuật toán không có lý do để giữ phần này.

**Xáo nhãn.** Mỗi câu mẫu dùng một bộ ký hiệu khác nhau, và thứ tự nghĩa của ba ký hiệu cũng thay đổi:

| | Câu mẫu 1 | Câu mẫu 2 | Câu mẫu 3 |
|---|---|---|---|
| Nhãn cố định | A = suy ra được, B = không rõ, C = mâu thuẫn | như câu 1 | như câu 1 |
| **Xáo nhãn** | K = suy ra được, T = không rõ, M = mâu thuẫn | gold = không rõ, green = mâu thuẫn, blue = suy ra được | 9 = mâu thuẫn, 6 = suy ra được, 5 = không rõ |

Cách này giữ nguyên nội dung và số lượng câu mẫu, không đưa đáp án vào câu mẫu và không sửa thuật toán lượng tử hóa.

## 2. Kết quả chính

AutoRound 0.17.0 với công thức khuyên dùng cho 2 bit, trung bình trên ba tập câu mẫu, đơn vị %. *Ký hiệu mới* là X/Y/Z và 1/2/3, không xuất hiện trong câu mẫu nào. *Nhầm chữ* là viết một chữ in hoa A–W không phải ký hiệu đáp án của prompt. *JointAcc* là tỷ lệ câu trả lời đúng ở cả bản tiếng Anh và bản tiếng Việt.

| Mô hình | Nhầm chữ, nhãn cố định | Nhầm chữ, xáo nhãn | JointAcc, nhãn cố định | JointAcc, xáo nhãn | JointAcc, gốc 16 bit |
|---|---|---|---|---|---|
| Qwen3-4B | 100,0 | **0,0** | 0,0 | **48,2** | 54,3 |
| Mistral-7B | 99,8 | **0,0** | 0,0 | **43,4** | 42,5 |
| Llama-SEA-LION-8B | 100,0 | **0,0** | 0,0 | **52,2** | 53,9 |

Nếu chỉ chấm trong các ký hiệu hợp lệ (ép chọn), bản nhãn cố định vẫn đạt JointAcc 36,9–40,7%, và xáo nhãn tăng thêm 7,5 điểm phần trăm trên Qwen3-4B, 4,7 trên Mistral-7B và 15,2 trên Llama-SEA-LION-8B.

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

Cần Python 3.11, 3.12 hoặc 3.13, GPU NVIDIA hỗ trợ bfloat16 và các thư viện trong `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

| Mô hình | Bộ nhớ GPU khi lượng tử hóa | Bộ nhớ GPU khi đánh giá | Thời gian lượng tử hóa trên RTX 5090 |
|---|---|---|---|
| Qwen3-4B | 4,5–5,4 GiB | 9,4 GiB | 14–17 phút |
| Mistral-7B | 11,0–15,6 GiB | 15,8 GiB | 31–45 phút |
| Llama-SEA-LION-8B | 8,8–10,2 GiB | 18,9 GiB | 25–29 phút |

## 4. Chạy lại kết quả

Mỗi bảng kết quả là một lệnh. Lệnh tự tải dữ liệu và mô hình, viết câu mẫu, lượng tử hóa, đánh giá, rồi in số đo cạnh số trong báo cáo. Các con số nằm trong lời văn của báo cáo, như mức tăng kèm khoảng tin cậy 95%, số lần chọn D và hệ số tương quan, được in ngay dưới bảng tương ứng:

```bash
python -m label_shuffle reproduce main                 # chạy cả bảng
python -m label_shuffle reproduce main --only qwen     # chỉ chạy Qwen3-4B
python -m label_shuffle reproduce main --list          # xem còn những lần chạy nào, không chạy
```

Mỗi lần chạy lưu thành một tệp trong `outputs/reproduce`, còn câu trả lời của từng câu nằm trong thư mục con `answers`. Hai thư mục này chỉ ở trên máy, Git bỏ qua chúng. Bị ngắt thì gọi lại để chạy tiếp. Hai bảng dùng chung một lần chạy thì chỉ chạy một lần; ví dụ chạy xong `main` là có luôn năm bảng khác.

| Bảng | Nội dung | Số lần chạy |
|---|---|---|
| `main` | Câu cặp: nhầm chữ, JointAcc, thay đổi của hidden state | 21 |
| `reading` | Câu đọc hiểu bốn đáp án, tỷ lệ chọn D | như `main` |
| `sets`, `examples` | Kết quả của từng tập câu mẫu; hai câu ví dụ | như `main` |
| `words`, `languages` | Prompt yes/maybe/no; kết quả theo ngôn ngữ và quan hệ | như `main` |
| `mixed` | Trộn câu cặp và câu đọc hiểu | 27 |
| `bits` | Bản 2, 3 và 4 bit | 14 |
| `perplexity` | Văn bản web | 17 |
| `ablation` | Vai trò của từng phần xáo nhãn, vị trí của chữ viết nhầm | 29 |
| `origin` | Đổi A/B/C trong câu mẫu thành K/P/R | 12 |
| `fixes` | Các cách khắc phục khác | 32 |
| `algorithms` | AutoRound, GPTQ, GPTAQ-R, LoaQ-R, ACBQ-R | 52 |
| `signal` | Tương quan giữa hệ số chiếu của hidden state và tỷ lệ nhầm chữ | 56 |
| `statements`, `reading-loaq` | Hai bài toán phụ với LoaQ-R | 20 và 20 |
| `finetuned` | ACBQ-R trên bản Mistral-7B đã fine-tune cho NLI | 4 |

Trên RTX 5090, một lần chạy AutoRound với công thức khuyên dùng, kể cả đánh giá, mất 17–20 phút với Qwen3-4B, 38–52 phút với Mistral-7B và 31–34 phút với Llama-SEA-LION-8B. GPTQ, GPTAQ-R và LoaQ-R chỉ mất 2–7 phút nhưng cần tới 12 GiB bộ nhớ GPU với Qwen3-4B và 22 GiB với Mistral-7B; riêng dòng "Gấp ba số câu mẫu" trên Mistral-7B mất 13 phút và cần 27 GiB; ACBQ-R trên Qwen3-4B mất 10–11 phút. Trọng số của các lần chạy AutoRound được xóa ngay sau khi đánh giá để không đầy ổ đĩa. Các lần chạy cần đo perplexity hoặc dùng văn bản web sẽ tự tải thêm hai tệp C4 (69 MB).

Bảng `finetuned` cần một mô hình tạo bằng LoRA:

```bash
pip install peft==0.18.0
python finetuning/finetune.py --output outputs/mistral-7b-nli
python -m label_shuffle reproduce finetuned --model mistral-nli=outputs/mistral-7b-nli/merged
```

Fine-tune mất khoảng 41 phút trên RTX 5090. Việc này không lặp lại y hệt được, kể cả khi giữ nguyên mã, dữ liệu và seed. Lần nhóm chạy lại, JointAcc trước khi lượng tử hóa gần như cũ (77,3% so với 77,5%), nhưng sau khi lượng tử hóa bằng ACBQ-R, xáo chữ chỉ giảm tỷ lệ nhầm chữ từ 100,0% xuống 90,9%, thay vì từ 99,7% xuống 62,0%.

### Chạy một cấu hình riêng

```bash
python -m label_shuffle quantize --model Qwen/Qwen3-4B-Instruct-2507 --output outputs/qwen3-4b-symbols
```

Lệnh này viết 768 câu mẫu đã xáo nhãn, lượng tử hóa xuống 2 bit bằng AutoRound, lưu mô hình, rồi đánh giá với prompt A/B/C, X/Y/Z và 1/2/3. Kết quả lưu ở `scores.json` trong thư mục mô hình.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--labels` | `symbols` (mặc định): xáo nhãn. `fixed`: nhãn cố định. `meaning`: chỉ đổi thứ tự nghĩa. `letters`: chỉ xáo chữ in hoa và thứ tự nghĩa |
| `--mixed` | Trộn 108 câu đọc hiểu vào tập câu mẫu |
| `--seed` | Tập câu mẫu: `1009` (mặc định), `1031` hoặc `1201` |
| `--bits` | `2` (mặc định), `3` hoặc `4` |
| `--method` | `autoround` (mặc định), `gptq` (lưới min/max), `gptq-clip` (lưới cắt), `gptaq-r`, `loaq-r` hoặc `acbq-r` |
| `--recipe` | Công thức của AutoRound. `best` (mặc định): công thức khuyên dùng, 1.000 bước. `default`: cấu hình mặc định, 200 bước |
| `--damping` | Damping của GPTQ, GPTAQ-R và LoaQ-R, mặc định là `0.01` |
| `--reading` | Đánh giá thêm bằng câu đọc hiểu bốn đáp án |

Để đánh giá một mô hình có sẵn, dùng `python -m label_shuffle evaluate --model <mô hình>`. Khi mở mô hình vừa lưu, Transformers 4.57.3 có thể báo `incorrect regex pattern`; cảnh báo này không làm đổi cách tách token.

### Kiểm thử trên CPU

```bash
python -m unittest discover tests     # kiểm thử thư viện, tính lại số trong báo cáo từ bảng gốc
```

Lệnh này chạy được khi chưa cài thư viện nào và xong trong vài giây. Một phép kiểm cần PyTorch sẽ được bỏ qua nếu chưa cài.

## 5. Cấu trúc kho mã

```text
label_shuffle/     Mã nguồn
  prompts.py         viết câu mẫu và prompt kiểm tra, xáo nhãn
  controls.py        các tập câu mẫu đối chứng: K/P/R, xáo 1/8 số câu, văn bản web, hai bài toán phụ
  data.py            tải XNLI, Belebele, C4 và dựng lại các tập câu; số thứ tự câu nằm ở hai tệp JSON
  quantization.py    lượng tử hóa bằng AutoRound, lưu và mở mô hình
  algorithms.py      thông số của GPTQ, GPTAQ-R, LoaQ-R, ACBQ-R
  solvers/           phần tính toán của bốn thuật toán đó
  evaluation.py      đưa prompt cho mô hình và đọc câu trả lời
  scoring.py         tính nhầm chữ, trả lời lạc và JointAcc
  measures.py        các phép đo của báo cáo, gồm thay đổi của hidden state và perplexity
  reproduce.py       danh sách lần chạy của từng bảng, kèm số trong báo cáo để so
  facts.py           các con số nằm trong lời văn của báo cáo
finetuning/        Fine-tune Mistral-7B, chỉ cần cho bảng `finetuned`
results/           Bảng số liệu gốc của các lần chạy
report/            Báo cáo (PDF và nguồn LaTeX)
tests/             Kiểm thử, chạy trên CPU
```

Biên dịch báo cáo: trong thư mục `report`, chạy `python plot_figures.py` để vẽ hai hình, rồi `xelatex report.tex` hai lần.

## 6. Dữ liệu và mô hình

| Tên | Dùng để | Nguồn và phiên bản |
|---|---|---|
| XNLI, tiếng Anh và tiếng Việt | Câu mẫu, prompt kiểm tra NLI, fine-tune | [facebook/xnli](https://huggingface.co/datasets/facebook/xnli) `b8dd5d7` |
| Belebele, tiếng Anh và tiếng Việt | Câu mẫu và prompt đọc hiểu | [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) `c8e56b6`, giấy phép CC BY-SA 4.0 |
| C4, tiếng Anh và tiếng Việt | Câu mẫu đối chứng, đo perplexity | [allenai/c4](https://huggingface.co/datasets/allenai/c4) `1588ec4`, giấy phép ODC-BY 1.0 |
| Qwen3-4B | Mô hình | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) `cdbee75` |
| Mistral-7B | Mô hình | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) `c170c70` |
| Llama-SEA-LION-8B | Mô hình của AI Singapore, dựng trên Llama 3.1 8B | [aisingapore/Llama-SEA-LION-v3-8B-IT](https://huggingface.co/aisingapore/Llama-SEA-LION-v3-8B-IT) `8c47429` |

Kho mã không chứa nội dung câu hỏi, câu trả lời của từng câu và trọng số mô hình; chỉ lưu số thứ tự của các câu đã dùng. Dữ liệu được tải từ nguồn gốc ở lần chạy đầu và đối chiếu SHA-256. Câu mẫu và prompt kiểm tra không có chung tiền đề hay đoạn văn nào.

## 7. Giới hạn

- Bản 2 bit vẫn kém bản gốc, nhất là ở câu đọc hiểu và văn bản web. Với prompt đọc hiểu A/B/C/D, bản tốt nhất còn kém 9,2 điểm phần trăm trên Qwen3-4B, 8,8 trên Mistral-7B và 15,7 trên Llama-SEA-LION-8B.
- Nếu prompt câu cặp giữ đúng A/B/C và thứ tự nghĩa của nhãn cố định, xáo nhãn không có lợi rõ rệt: JointAcc thay đổi −3,2 điểm phần trăm trên Qwen3-4B, +0,8 trên Mistral-7B và −1,6 trên Llama-SEA-LION-8B, khoảng tin cậy đều chứa số 0.
- Nếu prompt đọc hiểu luôn dùng A/B/C/D thì xáo nhãn không có lợi: khi đã trộn hai loại câu mẫu, JointAcc thấp hơn nhãn cố định 0,4 điểm phần trăm trên Qwen3-4B và 2,7 trên Mistral-7B.
- Mức độ lỗi tùy thuật toán. GPTAQ-R chỉ nhầm chữ ở 0,6% (Qwen3-4B) và 4,3% (Mistral-7B). Với ACBQ-R, bản nhóm cài đặt lại, xáo nhãn mới khắc phục được một phần lỗi.
- Thí nghiệm chỉ gồm hai loại bài toán trắc nghiệm, hai ngôn ngữ, và chỉ xét token đầu tiên của câu trả lời.
- Các lệnh trong kho gom lại mã đã dùng khi làm thí nghiệm (mã gốc của từng thí nghiệm nằm ở commit `834ace5`). Nhóm đã dùng chúng để chạy lại trên cùng GPU RTX 5090 bản gốc của ba mô hình và cả 71 cấu hình lượng tử hóa của chúng, mỗi cấu hình một tập câu mẫu. Trong 872.196 câu trả lời so được, 79 câu khác với lần chạy trong báo cáo ([rerun.csv](results/tables/rerun.csv) ghi từng lần chạy); JointAcc, tỷ lệ nhầm chữ và tỷ lệ trả lời lạc lệch nhiều nhất 0,14 điểm phần trăm ở một bộ ký hiệu. Trên GPU hoặc phiên bản thư viện khác, kết quả có thể lệch nhiều hơn.
- Với các tập câu mẫu còn lại của mỗi cấu hình, nhóm chưa chạy lại, mới kiểm được rằng câu mẫu trùng từng token với bản đã dùng.
- Phần chấm điểm và lập bảng đã được kiểm bằng câu trả lời thô của các lần chạy trong báo cáo. Các số đều khớp, trừ thời gian lượng tử hóa Qwen3-4B, giải thích ở [results/README.md](results/README.md).
- Kết quả trên bản Mistral-7B nhóm tự fine-tune thay đổi theo lần fine-tune (xem bảng `finetuned` ở mục 4).

Phân tích đầy đủ nằm trong [báo cáo](report/report.pdf).

## 8. Tài liệu tham khảo

- ACBQ: Adaptive Cross-Block Quantization of Large Language Models. [ACL 2026](https://aclanthology.org/2026.acl-long.1971/)
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration. [arXiv 2504.02692](https://arxiv.org/abs/2504.02692)
- LoaQ: Layer-wise Output Approximation Quantization. [arXiv 2509.06297](https://arxiv.org/abs/2509.06297)
- AutoRound: Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs. [arXiv 2309.05516](https://arxiv.org/abs/2309.05516)
- XNLI: Evaluating Cross-lingual Sentence Representations. [arXiv 1809.05053](https://arxiv.org/abs/1809.05053)
- The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. [arXiv 2308.16884](https://arxiv.org/abs/2308.16884)

Danh sách đầy đủ nằm trong báo cáo.
