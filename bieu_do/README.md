# Biểu đồ

Bốn biểu đồ do [ve_bieu_do.py](ve_bieu_do.py) vẽ thẳng từ các bảng trong [ket_qua/bang](../ket_qua/bang), không có số nào gõ tay. Vẽ lại bằng lệnh:

```bash
python bieu_do/ve_bieu_do.py
```

Chỉ cần Python 3.10 trở lên. Mở tệp SVG bằng trình duyệt rồi di chuột lên một cột để xem tên và con số.

Màu dùng chung: xám là bản gốc 16 bit, cam là câu mẫu có nhãn cố định, xanh là câu mẫu xáo nhãn. Mọi bản nén ở đây đều dùng AutoRound 0.17.0 với công thức khuyên dùng. Bốn hình ứng với trang 14, 15, 16 và D11 của slide. Ba hình đầu có thêm Llama-SEA-LION-8B, mô hình không có trên slide.

## 1. Đề dùng ký hiệu không có trong câu mẫu

![Cách thường làm viết nhầm chữ ở gần như mọi câu trên cả ba mô hình, xáo nhãn thì không còn câu nào](1-ky-hieu-moi.svg)

Trên slide: trang 14. Cả ba mô hình đều bị: nén với nhãn cố định thì 99,8–100% câu trả lời là một chữ không có trong đề. Xáo nhãn đưa con số đó về 0. Số câu đúng ở cả hai thứ tiếng trở lại ngang bản gốc trên Mistral-7B, còn Qwen3-4B kém bản gốc 6,1 điểm và Llama-SEA-LION-8B kém 1,7 điểm.

## 2. Câu bốn đáp án A/B/C/D bình thường

![Cách thường làm gần như không chọn D trên cả ba mô hình, xáo nhãn chọn D trở lại](2-dap-an-d.svg)

Trên slide: trang 15 và D12. Đề không đổi ký hiệu mà lỗi vẫn hiện ra: nén với nhãn cố định thì gần như không câu nào được trả lời là D. Xáo nhãn lấy lại được D, nhưng trên Qwen3-4B thì chọn D quá nhiều: 38,0% số câu, bản gốc 26,7%. Llama-SEA-LION-8B thì chọn D còn ít: 15,0%, bản gốc 24,6%.

## 3. Trộn thêm câu đọc hiểu vào câu mẫu

![Trộn thêm câu đọc hiểu giúp cả hai loại nhãn khi đề dùng A/B/C/D, nhưng chỉ bản xáo nhãn còn dùng được khi đề đổi ký hiệu](3-tron-cau-mau.svg)

Trên slide: trang 16 và D16.

- **Cột trái, đề dùng A/B/C/D:** phần tăng là nhờ trộn. Khi đã trộn thì xáo nhãn không hơn nhãn cố định.
- **Cột phải, đề đổi ký hiệu:** phải xáo nhãn thì bản nén mới dùng được.
- Llama-SEA-LION-8B không chạy bản trộn với nhãn cố định, nên ở mô hình này chưa tách được hai phần.

## 4. Nén 2, 3 và 4 bit

![Trên Qwen3-4B, tỷ lệ viết nhầm chữ giảm từ 100% ở 2 bit xuống 9,5% ở 3 bit và 0% ở 4 bit](4-so-bit.svg)

Trên slide: trang D11. Mới đo trên Qwen3-4B. Bản 4 bit chỉ có một bộ câu mẫu, nên chỉ nói được là chưa thấy lỗi.
