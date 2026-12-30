# Bài liên quan

Trên slide: trang D10. Danh sách này là kết quả của vài lượt tìm, chưa phải một tổng quan có hệ thống. Nhóm chưa tìm thấy bài nào xáo nhãn trong câu mẫu khi nén, hay báo cáo lỗi bản nén viết ký hiệu của câu mẫu.

## Thuật toán nén dùng trong bài

| Bài | Bài này dùng vào việc gì |
|---|---|
| [GPTQ](https://arxiv.org/abs/2210.17323) (ICLR 2023) | Thuật toán nền: làm tròn từng cột rồi bù sai |
| [GPTAQ](https://arxiv.org/abs/2504.02692) (ICML 2025) | Viết lại thành GPTAQ-R |
| [LoaQ](https://arxiv.org/abs/2509.06297) (2025) | Viết lại thành LoaQ-R |
| [ACBQ](https://aclanthology.org/2026.acl-long.1971/) (ACL 2026) | Viết lại thành ACBQ-R |
| [AutoRound](https://arxiv.org/abs/2309.05516) (Findings of EMNLP 2024) | Dùng thẳng công cụ chính thức |

## Dữ liệu

- [XNLI](https://arxiv.org/abs/1809.05053) (EMNLP 2018): suy luận câu cặp nhiều ngôn ngữ, có tiếng Anh và tiếng Việt.
- [Belebele](https://arxiv.org/abs/2308.16884) (ACL 2024): đọc hiểu bốn đáp án, 122 biến thể ngôn ngữ.

## Gần nhất về ý tưởng: đổi ký hiệu đáp án

- **[Symbol tuning](https://arxiv.org/abs/2305.08298)** (Wei và cộng sự, EMNLP 2023) thay nhãn tự nhiên bằng ký hiệu bất kỳ khi **tinh chỉnh**, để mô hình phải học cách nối câu hỏi với nhãn. Bài này cũng đổi ký hiệu, nhưng ở câu mẫu của bước **nén**, không dạy lại mô hình và không cần đáp án.
- **[Strengthened Symbol Binding](https://arxiv.org/abs/2406.01026)** (Xue và cộng sự, ACL 2024) cho thấy mô hình vẫn có thể thiên về một ký hiệu khi chưa gắn đúng ký hiệu với nội dung lựa chọn. Khi tinh chỉnh, phương pháp PIF ghép ngẫu nhiên nội dung của các phương án sai với các ký hiệu để tạo ví dụ âm. Nhóm mình đổi ký hiệu trong câu mẫu hiệu chuẩn trước khi nén và không cần biết đáp án đúng.
- **[Cao và Xiao](https://arxiv.org/abs/2610.22771)** (2026) đo mô hình nén 3 bit và thấy một độ lệch cố định theo lựa chọn khi đọc câu trả lời trắc nghiệm. Họ trừ độ lệch đó ở đầu ra, còn ở đây câu mẫu được đổi từ trước khi nén.

## Câu mẫu ảnh hưởng tới bản nén

- **[Williams và Aletras](https://arxiv.org/abs/2311.09755)** (ACL 2024): khảo sát rộng về vai trò của câu mẫu khi nén và cắt tỉa mô hình ngôn ngữ, cho thấy chất lượng thay đổi đáng kể theo câu mẫu.
- **[Chimoto và cộng sự](https://arxiv.org/abs/2601.18306)** (EACL 2026): câu mẫu nhiều ngôn ngữ giúp bản nén đa ngữ tốt hơn câu mẫu chỉ có tiếng Anh, đo với GPTQ và AWQ.
- **[ZipCal](https://arxiv.org/abs/2603.16105)** (Monaco và cộng sự, EMNLP 2026): chọn câu mẫu sao cho vốn từ đa dạng nhất.
- **[DPQ](https://arxiv.org/abs/2608.21019)** (Yang và cộng sự, Findings of EMNLP 2026): chọn câu mẫu theo độ phân vân của bản gốc, để giữ độ tự tin của mô hình sau khi nén.
- **[FinMix](https://arxiv.org/abs/2609.26241)** (Ye và cộng sự, 2026): trộn câu mẫu của mười loại bài tài chính. Câu mẫu đúng bài chỉ giúp nhiều khi việc nén gây hại nặng.
- **[Xu và cộng sự](https://arxiv.org/abs/2606.03328)** (2026): trộn đều nhiều nguồn câu mẫu khi cắt tỉa mô hình.
- **[Marie và Fujita](https://arxiv.org/abs/2508.20893)** (2025): đo việc nén ở bài dịch máy trên 55 ngôn ngữ, có mức 2 bit và có AutoRound. Câu mẫu cùng ngôn ngữ giúp chủ yếu ở mức nén mạnh.
- **[Rahaman và cộng sự](https://arxiv.org/abs/2507.09687)** (2025): với mô hình LSTM phân loại văn bản kiểu sinh, câu mẫu mất cân bằng giữa các lớp làm bản nén ít bit kém đi.
- **[Yuan và cộng sự](https://arxiv.org/abs/2303.13003)** (2023): đo độ tin cậy của các cách nén khi phân bố của tập hiệu chuẩn thay đổi, và thấy nhiều cách chưa đủ tin cậy ở trường hợp xấu nhất.

Các bài ở mục này đổi nguồn, ngôn ngữ, loại bài hoặc cách chọn câu mẫu. Theo phần nhóm đã đọc, không bài nào đổi ký hiệu đáp án trong từng câu.

## Phần bài này thêm vào

1. Chỉ ra một lỗi cụ thể: câu mẫu trắc nghiệm có ký hiệu cố định làm bản nén 2 bit viết ký hiệu của câu mẫu thay vì ký hiệu của đề, và bỏ quên đáp án không có trong câu mẫu.
2. Chỉ ra cách chấm ép chọn không thấy lỗi này.
3. Đưa ra cách chữa không cần thêm dữ liệu, đáp án hay thời gian nén, và kiểm trên hai mô hình công khai bằng công cụ chính thức.
