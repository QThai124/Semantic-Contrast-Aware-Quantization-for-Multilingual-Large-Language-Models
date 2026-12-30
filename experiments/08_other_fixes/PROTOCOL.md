# Giao thức W2I: xáo nhãn khi hiệu chuẩn có thật sự tốt không

Chốt ngày 28/12/2026, sau khi đọc xong W2G và trước khi có bất kỳ lượt nào của gói này. W2H đang chạy, chưa ai xem số của nó. `lock.json` ghi SHA-256 của mã nguồn, dữ liệu và ngưỡng ngay từ lượt đầu. Sửa bất kỳ thứ gì sau đó thì gói từ chối chạy tiếp.

## Ý tưởng cần chứng minh

**Xáo nhãn khi hiệu chuẩn:** giữ nguyên câu hỏi, số câu và số token, chỉ đổi bộ chữ và thứ tự nghĩa của chữ giữa các câu.

Lý do: tập hiệu chuẩn cho bộ lượng tử hóa biết phần nào của mô hình cần giữ. Thứ gì không đổi trong tập đó thì bị coi là hằng số. Dùng mãi A/B/C thì mô hình 2 bit thuộc luôn ba chữ này và viết ra chúng cả khi câu hỏi chỉ cho X/Y/Z.

## Đã biết khi chốt (W2G, luật khóa trước)

| LoaQ-R, 2 bit | Qwen3-4B công khai | Mistral-7B công khai |
|---|---|---|
| Viết nhầm chữ sau khi hiệu chuẩn A/B/C | 19,6% (6 tập) | 82,2% (4 tập) |
| Sau khi xáo nhãn | 0,0% | 0,4% |
| Hiệu chuẩn chữ cố định K/P/R: viết K/P/R, viết A/B/C | 1,4% và 0,0% | 37,2% và 0,0% |
| 3 bit, hiệu chuẩn A/B/C | 0,0% | 0,0% |

GPTAQ-R gần như không viết nhầm (0,6% trên Qwen công khai và Mistral của nhóm). GPTQ viết nhầm 15,4% trên Qwen công khai và 0,0% trên Mistral của nhóm. Kết quả của `CYC`, `KPR`, `MULTI` với seed 1009 và 1031 vì vậy **đã biết**, dùng làm mốc so sánh. Mọi lượt còn lại đều chưa biết.

## Các câu hỏi, dự đoán và luật

Viết nhầm: token mô hình tự chọn trên toàn bộ từ vựng là một chữ A–W không có trong câu hỏi. Mọi tỷ lệ viết nhầm tính trên X/Y/Z và 1/2/3 gộp lại, trung bình hai seed. JointAcc là mô hình tự viết đúng ở cả tiếng Anh và tiếng Việt.

**A. Các cách sửa thông thường có chữa được không?** So với cùng câu hỏi A/B/C:
- `X3`: gấp ba số câu hỏi, lấy từ hai tập không trùng tiền đề.
- `DAMP10`, `DAMP100`: tăng hệ số damping 10 và 100 lần. Việc này tương đương phạt trọng số đi xa bản gốc.
- `TEXT`: thay một nửa số tiền đề bằng văn bản C4 dài đúng bằng câu bị thay.
- `MIX4`, `MIX16`: chỉ xáo chữ ở 4 hoặc 16 trong 128 tiền đề. `TWO`: hai bộ chữ A/B/C và K/P/R thay phiên.

Một cách là `CURED` khi viết nhầm ≤ 2%, trả lời ngoài ký hiệu cho sẵn không quá BF16 cộng 2 điểm, và ở nơi BF16 đạt JointAcc ≥ 45: JointAcc ký hiệu mới không kém xáo nhãn quá 3 điểm, JointAcc A/B/C không kém `CYC` quá 3 điểm. `PARTLY` khi viết nhầm giảm ít nhất một nửa. Còn lại là `NO`.

Kết luận chung: `BEST` nếu xáo nhãn chữa được cả hai mô hình và không cách thông thường nào (`X3`, `DAMP10`, `DAMP100`, `TEXT`) chữa được mô hình nào. `EQUAL` nếu có một cách thông thường chữa được cả hai. `MOSTLY` nếu ở giữa. *Dự đoán: `BEST` hoặc `MOSTLY`; `MIX16` đủ chữa.*

**B. Chỉ một mã nhãn: hỏng vì cố định hay vì trùng thói quen?** Hiệu chuẩn `K012` (mã quen: A = suy ra được) và `K210` (mã lạ), đo JointAcc trung bình sáu mã với A/B/C. `HABIT` nếu `K210` hơn `K012` từ 3 điểm, hơn ở cả hai seed, và không kém ba mã quá 3 điểm. `CONSTANT` nếu hơn chưa tới 3 điểm và kém ba mã quá 3 điểm. Còn lại `UNCLEAR`. Mô hình có BF16 dưới 45 thì không phán. *Dự đoán: `HABIT`, vì W2C đã thấy vậy trên Mistral của nhóm.* `K021`, `K102`, `K120`, `K201` chỉ để thăm dò.

**C. Phương pháp khác.** ACBQ-R (bản nhóm viết lại theo bài của thầy, mã V6 giữ nguyên) và GPTQ, GPTAQ-R trên Mistral công khai. Luật như W2G: `AFFECTED` khi viết nhầm ≥ 5% và cao hơn xáo nhãn ở mọi seed. *Dự đoán: GPTAQ-R nhẹ nhất. Với ACBQ-R chưa có căn cứ để đoán.*

**D. Bản chưa nén khi bị che chữ** (thăm dò, không có luật). Thay sáu token chữ trong câu hỏi bằng trung bình của các chữ A–W.

**E. Vì sao, và có báo trước được không?** Lấy cặp câu hỏi chỉ khác nhau ở bộ chữ. Đo xem thay đổi bên trong mô hình gốc còn lại bao nhiêu phần sau khi nén, ở vị trí trả lời. Không cần nhãn. So với khi đổi mã nhãn và khi đổi nội dung. Thước đo là `GOOD` nếu tương quan hạng giữa phần còn lại (đổi sang X/Y/Z và 1/2/3) và tỷ lệ viết nhầm ≤ −0,6 ở cả hai mô hình công khai, tính trên mọi lượt. *Dự đoán: `GOOD`; sau khi hiệu chuẩn A/B/C, thay đổi về chữ mất nhiều hơn thay đổi về nội dung. Điều sau có thể sai: thử nhanh trên Qwen3-0.6B ở laptop thì ngược lại (chữ còn 44%, nội dung còn 21%).*

## 80 lượt nén, 2 bit (trừ `CYC3` là 3 bit), nhóm 128

| Phần, theo thứ tự chạy | Mô hình | Lượt |
|---|---|---|
| Vì sao, lặp lại W2G: `CYC`, `KPR`, `MULTI`, `CYC3`, seed 1009 | hai mô hình công khai | 8 |
| A. Bảy cách sửa × 2 seed | hai mô hình công khai | 28 |
| B. `K012`, `K210` × 2 seed | cả bốn mô hình | 16 |
| C. ACBQ-R × (`CYC`, `MULTI`) × 2 seed | hai Qwen | 8 |
| C. GPTQ, GPTAQ-R × (`CYC`, `MULTI`) × 2 seed | Mistral công khai | 8 |
| Bốn mã còn lại × 2 seed (thăm dò) | Mistral của nhóm | 8 |
| C. ACBQ-R × (`CYC`, `MULTI`) × 2 seed | Mistral của nhóm | 4 |

Sáu lượt `CYC`, `KPR`, `MULTI` đầu tiên phải cho lại đáp án của W2G. Trùng dưới 99,5% thì dừng.

## Dữ liệu

- Câu hỏi kiểm là câu NLI của W2G: 200 tiền đề dev V6 đã mở, mỗi tiền đề ba mã. Tập xác nhận V6 vẫn chưa động tới.
- Hiệu chuẩn chỉ có câu hỏi, không có đáp án. `CYC`, `KPR`, `MULTI` phải trùng từng byte với W2G.
- Văn bản C4 là hai tệp đã được duyệt cho W2E, lấy các tài liệu mà W2E chưa dùng.

## Giới hạn đã biết

- Phần A và B chỉ dùng LoaQ-R, phương pháp bị nặng nhất. Phần C cho biết các phương pháp khác.
- Hai seed mỗi ô nên không có khoảng tin cậy. Kết luận dựa vào ngưỡng đã chốt và việc cả hai seed cùng chiều.
- Nếu ứng dụng ép mô hình chọn trong các ký hiệu cho sẵn thì không thấy lỗi này. Vì vậy phải chấm bằng câu trả lời mô hình tự viết.
