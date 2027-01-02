# Bảng số liệu gốc

Các bảng trong [tables](tables) là số đo của các lần chạy trên một GPU RTX 5090. Báo cáo, hai hình của báo cáo và số "trong báo cáo" mà lệnh `reproduce` in ra đều lấy từ đây. Mỗi dòng là kết quả của một mô hình, một tập câu mẫu và một kiểu prompt. Tỷ lệ tính bằng %.

| Bảng | Nội dung | Phần dùng trong báo cáo |
|---|---|---|
| `qwen/nli.csv`, `qwen/four.csv` | Qwen3-4B, AutoRound công thức khuyên dùng, 2, 3 và 4 bit | Kết quả chính, đọc hiểu, trộn câu mẫu, số bit |
| `mistral/nli.csv`, `mistral/four.csv` | Mistral-7B, cùng công thức, 2 bit | Kết quả chính, đọc hiểu, trộn câu mẫu |
| `llama/nli.csv`, `llama/four.csv` | Llama-SEA-LION-8B, cùng công thức, 2 bit | Kết quả chính, đọc hiểu, trộn câu mẫu, yes/maybe/no |
| `mistral/text.csv`, `llama/text.csv` | Perplexity trên văn bản web | Văn bản web |
| `signal/qwen_mistral.csv`, `signal/llama.csv` | Hệ số chiếu của hidden state sau từng lớp, khi đổi một yếu tố trong prompt | Thay đổi của hidden state |
| `ablation.csv` | AutoRound công thức mặc định, và công thức khuyên dùng (đuôi `@best`) | Vai trò của từng phần xáo nhãn |
| `yes_maybe_no.csv` | Cách viết câu trả lời khi prompt dùng yes/maybe/no | Kết quả chính |
| `letter_copying.csv` | GPTQ, GPTAQ-R, LoaQ-R với chữ cố định hoặc xáo chữ | Nguyên nhân lỗi, mức độ lỗi theo thuật toán |
| `other_fixes.csv` | Các cách khắc phục khác với LoaQ-R; ACBQ-R; GPTQ và GPTAQ-R trên Mistral-7B | Cách khắc phục khác, mức độ lỗi theo thuật toán |
| `finetuned_again.csv` | ACBQ-R trên bản Mistral-7B fine-tune lại bằng mã trong kho. Số của bản fine-tune đầu nằm ở `other_fixes.csv` | Mức độ lỗi theo thuật toán |
| `autoround_default.csv` | AutoRound công thức mặc định, đổi thứ tự nghĩa hoặc xáo chữ | Mức độ lỗi theo thuật toán |
| `symbol_pool.csv` | Hai bài toán phụ với kho ký hiệu nhỏ và kho đủ A–Z | Hai bài toán phụ |
| `time/qwen_mistral.csv`, `time/llama.csv` | Thời gian (giây) và bộ nhớ GPU của từng lần chạy | Thời gian lượng tử hóa |

**Tên mô hình.** `pubqwen` là Qwen3-4B, `pubmistral` là Mistral-7B, `pubsealion` là Llama-SEA-LION-8B. `qwen` và `mistral` là hai bản nhóm đã fine-tune cho NLI; báo cáo chỉ nhắc tới bản Mistral.

**Tập câu mẫu** (cột `calibration`). Trong `letter_copying.csv`, tên có thêm loại câu ở trước: `nli-` là câu cặp, `mc-` là chọn câu chắc chắn đúng.

| Tên trong bảng | Tên trong lệnh | Nội dung |
|---|---|---|
| `BF16` | | Bản gốc 16 bit, không lượng tử hóa |
| `K012` | `fixed` | Luôn A/B/C, một thứ tự nghĩa |
| `CYC` | `meaning` | Luôn A/B/C, đổi thứ tự nghĩa |
| `MULTI` | `letters` | Xáo chữ in hoa, đổi thứ tự nghĩa |
| `WIDE` | `symbols` | Xáo nhãn: đổi cả loại ký hiệu, đổi thứ tự nghĩa |
| `MIXFIX`, `MIX` | `mixed-fixed`, `mixed-symbols` | Trộn câu cặp và câu đọc hiểu, nhãn cố định hoặc xáo nhãn |
| `KPR` | `KPR` | Luôn K/P/R, đổi thứ tự nghĩa |
| `X3`, `MIX16`, `TEXT` | `triple`, `eighth`, `half-web` | Gấp ba số câu; xáo chữ ở 1/8 số câu; thay nửa số câu bằng văn bản web. Trong `ablation.csv`, `TEXT` là chỉ dùng văn bản web (`web-passages`) |
| `DAMP10`, `DAMP100` | `meaning` | Như `CYC`, tăng damping 10 hoặc 100 lần |
| `MULTI26` | `statements-AZ`, `reading-AZ` | Kho ký hiệu đủ A–Z |

**Lưới của GPTQ.** Trên Qwen3-4B, GPTQ dùng lưới cắt bớt hai đầu (`gptq-clip` trong lệnh). Trên Mistral-7B, GPTQ dùng lưới min/max (`gptq`). GPTAQ-R và LoaQ-R luôn dùng lưới cắt.

**Các cột chính.** `wrong`: nhầm chữ. `invalid` hoặc `stray`: trả lời lạc. `free`: JointAcc. `forced`: JointAcc khi ép chọn trong các ký hiệu của prompt. `chosen1`–`chosen4`: tỷ lệ chọn đáp án thứ nhất tới thứ tư. `right1`–`right4`: tỷ lệ đúng khi đáp án nằm ở vị trí đó. `symbols`: ký hiệu trong prompt, `YNM` là yes/maybe/no. `usual`, `others`: JointAcc khi prompt giữ đúng thứ tự nghĩa của nhãn cố định, và ở năm thứ tự còn lại. `left`: hệ số chiếu *r* trong báo cáo, bản gốc là 1.

**Những số không có trong các bảng này.** Kho không lưu câu trả lời của từng câu, nên các số sau chỉ có khi chạy lại bằng lệnh `reproduce`:

| Trong báo cáo | Lệnh |
|---|---|
| Kết quả theo ngôn ngữ và quan hệ | `reproduce languages` |
| Hai câu ví dụ | `reproduce examples` |
| Bản nhãn cố định viết gì khi đáp án là D | `reproduce reading` |
| Tương quan giữa hệ số chiếu và tỷ lệ nhầm chữ | `reproduce signal` |

**So với báo cáo.** Khi đưa câu trả lời thô của các lần chạy trong báo cáo vào lệnh, mọi tỷ lệ in ra đều trùng báo cáo. Chỉ thời gian lượng tử hóa Qwen3-4B khác: lệnh in 14–15 phút, báo cáo ghi 14–16 phút vì tính cả các lần nhóm chạy lại cùng cấu hình.
