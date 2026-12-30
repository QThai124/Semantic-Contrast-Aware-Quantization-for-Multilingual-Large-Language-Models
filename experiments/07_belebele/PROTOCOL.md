# Giao thức W2H: hiện tượng viết nhầm chữ trên Belebele

Chốt ngày 28/12/2026, khi W2G đang chạy. Lúc chốt, chưa ai xem số nào của các bản nén trong W2G. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Điều cần biết

W2F và W2G chỉ dùng câu hỏi dựng từ một nguồn: các cặp tiền đề và giả thuyết của dữ liệu NLI. Belebele là bộ đọc hiểu độc lập, người viết câu hỏi và người dịch, bốn đáp án, hay dùng để chấm mô hình ngôn ngữ.

1. **Có luật.** Mô hình 2 bit hiệu chuẩn bằng câu hỏi A/B/C/D có viết A–D khi câu hỏi chỉ cho W/X/Y/Z hoặc 1/2/3/4 không? Đa ký hiệu có chữa được không?
2. *Không có luật.* Lỗi có lan sang bộ dữ liệu khác không? Hiệu chuẩn bằng Belebele rồi hỏi NLI, và ngược lại.
3. *Không có luật.* Với đề A–D bình thường, mô hình hiệu chuẩn bằng câu hỏi chỉ có A/B/C có bỏ sót D không? Đây là trường hợp thực tế nhất, vì không ai phải đổi ký hiệu.

**Viết nhầm chữ:** token mà mô hình tự chọn trên toàn bộ từ vựng là một chữ A–V không có trong câu hỏi, có hoặc không có dấu cách phía trước. Mọi cách hiệu chuẩn dùng chung một định nghĩa. W2G dùng A–W, ở đây bớt W vì W là ký hiệu để kiểm.

## Dữ liệu

- Hai tệp gốc Anh và Việt, mỗi tệp 900 câu, 488 đoạn văn. Nguồn và giấy phép ở `data/SOURCE.md`.
- **Bỏ 12 câu**, còn 888: câu có hai lựa chọn trùng nhau, và câu có lựa chọn chỉ là một chữ số hay một chữ cái, vì dễ lẫn với ký hiệu.
- **Chia theo đoạn văn**, thứ tự do mã băm quyết định. Ba tập hiệu chuẩn, mỗi tập 96 đoạn (182, 176 và 173 câu). Còn lại 200 đoạn, 357 câu, để kiểm. Không đoạn nào nằm ở hai phần.
- **Hiệu chuẩn chỉ có câu hỏi, không có đáp án.** `CYC`: chữ A, B, C, D, vị trí của lựa chọn đúng xoay vòng. `MULTI`: đúng các câu đó, chỉ thay tám token ký hiệu bằng bốn chữ ngẫu nhiên trong A–V, mỗi câu một bộ. W, X, Y, Z và chữ số không bao giờ là ký hiệu trong tập hiệu chuẩn.
- **Kiểm:** mỗi câu hỏi hai lần cho mỗi bộ ký hiệu, lựa chọn đúng đứng ở hai vị trí cách nhau hai ô. Mỗi ký hiệu đúng số lần bằng nhau, nên luôn trả lời một ký hiệu thì được 25%.

## 16 lượt, tất cả LoaQ-R 2 bit, nhóm 128

| Phần | Mô hình | Tập hiệu chuẩn | Lượt |
|---|---|---|---|
| Belebele, có luật | Qwen3-4B-Instruct-2507 và Mistral-7B-Instruct-v0.3 gốc | 3 tập × (`CYC`, `MULTI`) | 12 |
| Chạy lại W2G | Hai mô hình trên | NLI seed 1009 × (`CYC`, `MULTI`) | 4 |

Bốn lượt chạy lại có hai việc. Chúng phải cho lại đúng kết quả của W2G: đáp án trùng dưới 99,5% thì dừng. Chúng cũng được hỏi thêm Belebele để trả lời câu 2 và 3.

Mọi lượt đều được hỏi Belebele với ba bộ ký hiệu, và các câu NLI của W2G với X/Y/Z và 1/2/3.

## Luật

Tỷ lệ tính trên W/X/Y/Z và 1/2/3/4 gộp lại, trung bình ba tập hiệu chuẩn. Các ngưỡng giữ nguyên như W2G.

**Cổng BF16**, chỉ nhìn bản chưa nén:
- Dùng được: viết nhầm ≤ 1% và trả lời ngoài ký hiệu cho sẵn ≤ 10%. Không đạt thì bỏ mô hình đó.
- Xét độ chính xác: JointAcc tự viết ≥ 45%.

**Bị lỗi (`AFFECTED`):** với `CYC`, viết nhầm trung bình ≥ 5% và cao hơn `MULTI` ở cả ba tập. Dưới 5% là `NOT_SEEN`. Đủ 5% nhưng có tập không cao hơn `MULTI` là `UNCLEAR`.

**Chữa được:** đủ mọi điều sau với `MULTI`:
- Viết nhầm trung bình ≤ 2%, và trả lời ngoài ký hiệu cho sẵn không quá BF16 cộng 2 điểm.
- Nếu mô hình được xét độ chính xác: JointAcc tự viết trên ký hiệu mới cao hơn `CYC` ở cả ba tập, và trên A–D không kém `CYC` quá 3 điểm.

| Kết quả | Được viết gì |
|---|---|
| `BOTH`: hai mô hình đều bị | Hiện tượng có cả ở một bộ dữ liệu độc lập, trắc nghiệm bốn đáp án |
| `ONE`: chỉ một mô hình bị | Chỉ phát biểu cho mô hình đó |
| `NONE`: không mô hình nào bị | Phải thu hẹp: mới thấy với câu hỏi dựng từ dữ liệu NLI |
| `OPEN`: còn lại | Không kết luận |

Kết quả ở đây **không đổi hướng đi đã khóa trong W2G**, chỉ quyết định được viết rộng đến đâu. Nếu W2G ra `STOP` thì không chạy gói này.

## Giới hạn đã biết

- Một phương pháp (LoaQ-R) và ba tập hiệu chuẩn. Các phương pháp khác đã nằm trong W2G.
- Phần 2 và 3 chỉ có một seed hiệu chuẩn NLI, nên chỉ để thăm dò.
- Belebele công bố năm 2023, hai mô hình có thể đã thấy nó khi huấn luyện. Điều này ảnh hưởng tới mức chính xác, không giải thích được việc bản nén viết chữ không có trong câu hỏi, vì bản chưa nén cũng được hỏi đúng như vậy.
- Đây không phải tập xác nhận còn đóng kín của nhóm. Tập đó vẫn để dành.
