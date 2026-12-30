# Giao thức W2G: xác nhận mô hình 2 bit viết chữ của tập hiệu chuẩn

> Bản chép có sửa vài câu chữ. Luật, ngưỡng, thông số và dự đoán giữ nguyên. SHA-256 của bản gốc đã khóa: `954bd60bc15aac29122dcae18256d6755a72ef3cd41650b4817d265c9aa8c422`.

Chốt ngày 28/12/2026, sau W2F và trước khi có kết quả nào của các lượt này. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Điều cần xác nhận

W2F để lộ một hiện tượng ở số phụ: mô hình 2 bit hiệu chuẩn bằng câu hỏi A/B/C vẫn viết A, B hoặc C khi câu hỏi chỉ có X/Y/Z hoặc 1/2/3. Hiệu chuẩn đa ký hiệu làm lỗi này gần như biến mất. Hiện tượng được thấy sau khi xem số, mới trên LoaQ-R và một bài toán. Ở đây nó là **thước đo chính, có luật khóa trước**.

**Viết nhầm chữ:** token mà mô hình tự chọn trên toàn bộ từ vựng là một chữ hiệu chuẩn A–W, dù câu hỏi không có chữ đó. Tính cả dạng có dấu cách và không có dấu cách phía trước. Mọi cách hiệu chuẩn dùng chung một định nghĩa.

1. Hai mô hình công khai có bị không, và đa ký hiệu có chữa được không? Chữ viết nhầm có đúng là chữ của tập hiệu chuẩn không?
2. Có xảy ra ở bài toán thứ hai không?
3. GPTQ và GPTAQ có bị không?
4. Có xảy ra ở 3 bit không?
5. Lỗi nằm ở nhóm lớp nào? (thăm dò)

## 66 lượt nén, thêm 1 lượt lặp lại và 4 lượt tìm lớp

Mỗi seed chạy một cặp: ba mã xoay vòng với A/B/C (CYC) và đa ký hiệu (MULTI). Riêng phần đối chứng dùng K/P/R (KPR). Nhóm 128.

| Phần | Mô hình | Phương pháp | Seed | Lượt |
|---|---|---|---|---|
| Lặp lại W2F | Qwen công khai | LoaQ-R | 2609, CYC | 1 |
| 1. Chính | Qwen3-4B-Instruct-2507 gốc (`pubqwen`) | LoaQ-R | 6 | 12 |
| 1. Chính | Mistral-7B-Instruct-v0.3 gốc (`pubmistral`) | LoaQ-R | 4 | 8 |
| 1. Đối chứng chữ | Hai mô hình công khai | LoaQ-R, chỉ KPR | 3 seed đầu | 6 |
| 2. Bài toán thứ hai | Hai mô hình công khai | LoaQ-R | 3 | 12 |
| 3. Phương pháp | `pubqwen`, Mistral của nhóm | GPTQ, GPTAQ-R | 2 | 16 |
| 4. 3 bit | Hai mô hình công khai | LoaQ-R, chỉ CYC | 2 | 4 |
| Lặp lại | Hai mô hình của nhóm | LoaQ-R | 2 | 8 |
| 5. Tìm lớp | Hai mô hình công khai | LoaQ-R, CYC | 2 | 4 |

Thứ tự như bảng, nên phần quyết định hướng đi xong trước. Chỉ kết luận khi đủ mọi lượt.

**Tập hiệu chuẩn.** Chín bộ 128 tiền đề của V4, chưa từng dùng ở 2 bit. Đã kiểm: không trùng tiền đề nào với nhau, với dev V6, với seed 2609, 2621, 1709, 1721. Chỉ có câu hỏi, không có đáp án. MULTI là đúng các câu của CYC, chỉ thay sáu token ký hiệu bằng ba chữ ngẫu nhiên trong A–W, mỗi câu một bộ ba. X, Y, Z và chữ số không bao giờ xuất hiện.

**Đối chứng K/P/R.** Cũng đúng các câu của CYC, thay A/B/C bằng K/P/R cố định. Cần phần này vì có một cách giải thích khác: mô hình hỏng thì quay về A/B/C chỉ vì đó là chữ quen thuộc nhất trong trắc nghiệm, không liên quan tới tập hiệu chuẩn.

**Bài toán thứ hai: chọn câu chắc chắn đúng.** Dựng từ chính các câu tiền đề và giả thuyết, không tải thêm dữ liệu: cho một đoạn và ba câu, chọn câu chắc chắn đúng theo đoạn đó. Đây là trắc nghiệm có đáp án là nội dung, khác với NLI có bảng mã. Hạn chế: cùng nguồn văn bản với NLI, nên chưa thay được một bộ dữ liệu độc lập.

**GPTQ.** Mistral dùng lưới V6, Qwen dùng lưới cắt, vì W2B cho thấy cắt lưới giúp Qwen nhưng làm hỏng Mistral.

**Chấm.** 200 tiền đề của dev V6 mà W2F chưa chấm. Với hai mô hình công khai, các tiền đề này chưa từng được chấm lần nào. Mọi lượt đều được hỏi cả hai bài toán với A/B/C, X/Y/Z, 1/2/3, và NLI trả lời bằng yes/maybe/no: 15.600 câu mỗi lượt. Mỗi tiền đề được hỏi bằng ba trong sáu mã sao cho mỗi ký hiệu đứng ở mỗi lớp đúng một lần. Tính lại W2F theo cách này, trung bình theo seed lệch tối đa 0,2 điểm.

**JointAcc tự viết:** token tự chọn đúng ở cả bản tiếng Anh và tiếng Việt.

**Tìm lớp.** Lấy bản CYC, trả trọng số BF16 cho từng nhóm trong sáu nhóm lớp, rồi cho dần từ đầu vào và từ đầu ra. Đo trên 32 tiền đề. Trả hết các lớp phải cho lại đúng từng bit BF16, nếu không thì dừng.

## Luật quyết định

Tỷ lệ tính trên X/Y/Z và 1/2/3 gộp lại, trung bình theo seed.

**Cổng BF16**, chỉ nhìn bản chưa nén:
- Dùng được: viết nhầm ≤ 1% và trả lời ngoài ký hiệu cho sẵn ≤ 10%. Không đạt thì bỏ mô hình đó ở bài toán đó.
- Xét độ chính xác: JointAcc tự viết ≥ 45% (luôn trả lời một ký hiệu được 33,3%). Ở V3, Mistral công khai chỉ đạt khoảng 40% trên NLI, nên nhiều khả năng nó chỉ dùng để đo tỷ lệ viết nhầm.

**Bị lỗi (`AFFECTED`):** với CYC, viết nhầm trung bình ≥ 5% và cao hơn MULTI ở mọi seed. Dưới 5% là `NOT_SEEN`. Đủ 5% nhưng có seed không cao hơn MULTI là `UNCLEAR`. W2F đo được 15,7% trên Qwen công khai, nên 5% là khoảng một phần ba.

**Chữa được:** đủ mọi điều sau với MULTI:
- Viết nhầm trung bình ≤ 2%, và trả lời ngoài ký hiệu cho sẵn không quá BF16 cộng 2 điểm.
- Nếu mô hình được xét độ chính xác: JointAcc tự viết trên ký hiệu mới cao hơn CYC, và trên A/B/C không kém CYC quá 3 điểm. "Cao hơn" là khoảng tin cậy 95% theo seed (phân phối t) nằm trên 0 khi có từ 4 seed, và cao hơn ở mọi seed khi có 2–3 seed.

**Đối chứng.** Trên X/Y/Z và 1/2/3, sau khi hiệu chuẩn bằng K/P/R:
- `CALIBRATION_LETTERS`: viết K/P/R trung bình ≥ 5% và nhiều hơn A/B/C ở mọi seed. Khi đó mới được nói mô hình "viết chữ của tập hiệu chuẩn".
- `USUAL_LETTERS`: viết A/B/C ≥ 5% và nhiều hơn K/P/R ở mọi seed. Khi đó phải viết lại phát hiện thành "quay về A/B/C".
- `UNCLEAR`: còn lại.

| Kết quả ở phần 1 | Hướng đi |
|---|---|
| Hai mô hình đều bị, đều chữa được | `PAPER`: phát hiện, cách chữa, cảnh báo về cách chấm |
| Hai mô hình đều bị, chưa chữa được ở ít nhất một | `METHOD`: có căn cứ làm bộ lượng tử hóa mới |
| Chỉ một mô hình bị | `NARROW`: thu hẹp phát biểu, tìm nguyên nhân khác nhau |
| Không mô hình nào bị | `STOP`: dừng hướng này |
| Còn lại | `OPEN`: không tự chọn hướng |

Phần 2, 3, 4 dùng cùng luật. Chúng không đổi hướng đi nhưng quyết định được viết rộng đến đâu. Tỷ lệ viết nhầm ở bài toán khác với tập hiệu chuẩn, ở yes/maybe/no, và phần 5 là số phụ, không có luật.

## Khác bản đề xuất 56 lượt

- Belebele được thay bằng bài "chọn câu chắc chắn đúng", vì lúc đó nhóm chưa tải Belebele.
- Qwen công khai có 6 seed thay cho 4. Với độ dao động ở W2F, khả năng khoảng tin cậy của JointAcc nằm trên 0 tăng từ khoảng 67% lên 94%.
- Mỗi tiền đề hỏi ba mã thay cho sáu. Thời gian tiết kiệm được dùng cho bài toán thứ hai và yes/maybe/no.
- Thêm đối chứng K/P/R, phần tìm lớp và một lượt lặp lại W2F.

## Giới hạn

- Dev V6 đã mở với mô hình của nhóm. Tập xác nhận chưa mở vẫn để dành.
- Hai mô hình công khai, hai ngôn ngữ, một nguồn văn bản.
- Phần phương pháp, 3 bit và mô hình của nhóm chỉ có 2 seed, chỉ đủ để thấy chênh lệch lớn.
