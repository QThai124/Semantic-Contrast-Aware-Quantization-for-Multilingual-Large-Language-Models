# Xáo nhãn khi hiệu chuẩn

*Semantic-Contrast-Aware Quantization for Multilingual Large Language Models*

Nén mô hình ngôn ngữ xuống 2 bit làm nó nhỏ đi gần 7 lần, nhưng có thể làm hỏng một việc rất cơ bản: trả lời bằng đúng ký hiệu mà đề cho. Repo này gồm cách chữa lỗi đó và mã thí nghiệm của nhóm trên bài suy luận câu cặp (NLI) Anh–Việt.

## Lỗi

Đề quy định X = suy ra được, Y = không rõ, Z = mâu thuẫn, và yêu cầu trả lời bằng X, Y hoặc Z. Bản nén 2 bit lại viết A, B hoặc C, vì mọi câu mẫu dùng lúc nén đều cho A, B, C.

## Cách chữa

Thuật toán nén xem trước vài trăm câu mẫu (tập hiệu chuẩn) để biết phần nào của mô hình cần giữ. Thứ gì giống hệt nhau ở mọi câu mẫu thì thuật toán không biết là cần giữ. Vì vậy, mỗi câu mẫu nên dùng ba ký hiệu khác nhau và đổi luôn thứ tự nghĩa:

| | Câu mẫu 1 | Câu mẫu 2 | Câu mẫu 3 |
|---|---|---|---|
| Thường làm | A = suy ra được, B = không rõ, C = mâu thuẫn | như câu 1 | như câu 1 |
| Xáo nhãn | K = suy ra được, T = không rõ, M = mâu thuẫn | gold = không rõ, green = mâu thuẫn, blue = suy ra được | 9 = mâu thuẫn, 6 = suy ra được, 5 = không rõ |

Vẫn đúng các câu đó, không cần đáp án, và không phải sửa thuật toán nén.

## Chạy thử

Cần Python 3.10 trở lên. Không cần cài thêm thư viện và không cần GPU.

```bash
python vi_du.py                      # in câu mẫu trước và sau khi xáo, rồi chấm thử
python -m unittest discover tests    # kiểm thử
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

Đưa các câu này qua mẫu hội thoại của mô hình rồi dùng làm tập hiệu chuẩn cho thuật toán nén. Khi dùng thật, hãy tự khai báo kho ký hiệu (tham số `pools`) sao cho có đủ mọi ký hiệu sẽ gặp.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `xao_nhan/` | Thư viện nhỏ: viết câu mẫu có xáo nhãn, chấm câu trả lời |
| `vi_du.py`, `tests/` | Ví dụ và kiểm thử, chạy trên CPU |
| `thi_nghiem/` | Mã của bốn gói thí nghiệm, đúng như đã chạy trên RTX 5090 |

Với cùng các câu của thí nghiệm, hàm `calibration` viết lại đúng từng token các tập câu mẫu đã dùng (đã đối chiếu trên ba tập của Qwen3-4B). Câu hỏi, câu trả lời từng câu và trọng số không nằm trong repo; nguồn dữ liệu ghi ở [thi_nghiem/README.md](thi_nghiem/README.md).

## Tài liệu tham khảo

- ACBQ: Adaptive Cross-Block Quantization of Large Language Models. [ACL 2026](https://aclanthology.org/2026.acl-long.1971/)
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration. [arXiv 2504.02692](https://arxiv.org/abs/2504.02692)
- LoaQ: Layer-wise Output Approximation Quantization. [arXiv 2509.06297](https://arxiv.org/abs/2509.06297)
- AutoRound: Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs. [arXiv 2309.05516](https://arxiv.org/abs/2309.05516)
- XNLI: Evaluating Cross-lingual Sentence Representations. [arXiv 1809.05053](https://arxiv.org/abs/1809.05053)
- The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. [arXiv 2308.16884](https://arxiv.org/abs/2308.16884)
