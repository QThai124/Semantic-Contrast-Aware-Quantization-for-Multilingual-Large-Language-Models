# Hỏi và đáp

Những câu hỏi dễ gặp nhất về bài này. Cuối mỗi câu trả lời là trang phụ lục của slide để mở khi được hỏi. Số liệu lấy từ [ket_qua/README.md](../ket_qua/README.md), nơi có đủ bảng và khoảng tin cậy.

## Về lỗi

**Có phải lỗi do mã của nhóm không?** Không. AutoRound là công cụ chính thức của Intel, nhóm dùng nguyên bản phát hành và đúng công thức nó khuyên dùng cho 2 bit, và nó cũng bị. (Trang D1)

**Có phải chỉ một mô hình bị không?** Không. Nén bằng AutoRound theo cách thường làm, cả ba mô hình công khai đã thử đều viết nhầm chữ khi đề dùng ký hiệu mới: Qwen3-4B và Llama-SEA-LION-8B ở 100% số câu, Mistral-7B ở 99,8%. (Trang 14; Llama không có trên slide, xem [W2R](../ket_qua/W2R.md))

**Llama ở đây có phải bản của Meta không?** Không. Đây là Llama-SEA-LION-v3-8B-IT của AI Singapore, dựng trên Llama 3.1 8B và học thêm các tiếng Đông Nam Á, trong đó có tiếng Việt. Xáo nhãn đưa tỷ lệ nhầm chữ từ 100% về 0%, nhưng bản xáo câu cặp còn chọn D ít: 15,0% số câu, bản gốc 24,6%. Trộn thêm câu đọc hiểu thì lên 22,3%. Xem [báo cáo W2R](../ket_qua/W2R.md).

**Vì sao nhóm dùng LoaQ-R để tìm nguyên nhân rồi mới thử AutoRound?** Nhóm phát hiện lỗi khi chạy LoaQ-R nên giữ nguyên cách nén để kiểm tra xem chữ viết nhầm có đổi theo chữ trong câu mẫu hay không. Với Mistral-7B, khi nhóm thay A/B/C bằng K/P/R, mô hình viết K, P hoặc R ở 37,2% số câu và không còn viết A, B hoặc C. Sau đó nhóm dùng AutoRound của Intel để kiểm tra xem lỗi và tác dụng của xáo nhãn có xuất hiện trên một công cụ độc lập hay không. Phép đối chứng K/P/R ở trang 6 dùng LoaQ-R, còn kết quả ở trang 14 dùng AutoRound. Xem [báo cáo W2G](../ket_qua/W2G.md) và [kết quả AutoRound](../ket_qua/README.md). (Trang 6, 14, D1)

**Thuật toán nén nào cũng bị sao?** Với GPTAQ-R, tỷ lệ nhầm chữ là 0,6% trên Qwen3-4B và 4,3% trên Mistral-7B. Với GPTQ, hai tỷ lệ tương ứng là 15,4% và 0%. Bảng ở trang D5 tổng hợp kết quả từ nhiều gói. [Báo cáo W2G](../ket_qua/W2G.md) giải thích nguồn số liệu ở mục 4. (Trang D5, D17)

**Bình thường ai đổi A/B/C thành X/Y/Z?** Ký hiệu lạ chỉ là cách đo. Lỗi gặp cả khi hỏi A/B/C/D bình thường: bản nén theo cách thường làm không chọn D lần nào trên Qwen3-4B, chỉ chọn 2 lần trên Mistral-7B và 4 lần trên Llama-SEA-LION-8B, trong 6.372 câu trả lời của mỗi mô hình, dù D đúng ở một phần tư số câu. Bảo Qwen3-4B trả lời yes, maybe hoặc no thì nó cũng trả lời lạc ở 100% số câu. (Trang D12)

**Câu mẫu không có chữ D thì bỏ D là đương nhiên chứ?** Đó chính là điều bài này muốn chỉ ra. Câu mẫu không dạy mô hình điều gì, chỉ giúp thuật toán chọn cách làm tròn. Bản gốc dùng tốt cả bốn chữ, và công cụ nén không hề báo là một chữ đã mất. Câu mẫu xáo nhãn cũng chỉ có ba đáp án mỗi câu, nhưng ký hiệu thay đổi nên bản nén chọn D trở lại. (Trang D2)

**Nén 3 hay 4 bit thì sao?** Càng nhiều bit càng nhẹ. Cùng cách nén trên Qwen3-4B, bản 2 bit viết nhầm chữ ở 100% số câu, bản 3 bit 9,5%, bản 4 bit 0%. Bản 4 bit mới thử một bộ câu mẫu, nên chỉ nói là chưa thấy. (Trang D11)

## Về cách chữa

**Ép mô hình chọn trong các đáp án đề cho là xong?** Cách đó chỉ che được phần viết nhầm chữ. Khi đề dùng ký hiệu mới và ép chọn, bản nén theo cách thường làm vẫn kém bản xáo nhãn 7,5 điểm trên Qwen3-4B và 4,7 điểm trên Mistral-7B. Ở câu bốn đáp án, ép chọn cũng không lấy lại được đáp án D. (Trang D6)

**Có phải chỉ vì câu mẫu đa dạng hơn?** Không. Gấp ba số câu mẫu mà không xáo chữ thì Mistral-7B vẫn viết nhầm 94,4%, Qwen3-4B vẫn 19,5%. Giữ nguyên số câu và chỉ xáo chữ thì cả hai về 0%. (Trang 17, D18)

**Trộn nhiều loại câu mẫu là hết lỗi chứ?** Khi trộn thêm câu đọc hiểu và giữ nhãn cố định, JointAcc của Qwen3-4B đạt 73,8% với đề A/B/C/D nhưng chỉ còn 0,7% khi đề đổi ký hiệu. Nếu vừa trộn vừa xáo nhãn, hai con số lần lượt là 73,4% và 70,6%. Thí nghiệm W2Q trên Mistral-7B cũng cho thấy JointAcc khi đổi ký hiệu tăng từ 21,7% lên 49,1%. Bảng W2P trên slide trình bày riêng kết quả Qwen3-4B. (Trang 16, D16)

**Xáo nhãn có mất gì không?** Có, một ít. Nếu đề đọc hiểu luôn là A/B/C/D thì bản xáo nhãn kém bản giữ chữ quen 0,4 điểm trên Qwen3-4B và 2,7 điểm trên Mistral-7B. Trên văn bản web thì không kém đi, đo trên Mistral-7B và Llama-SEA-LION-8B. (Trang D13, D16)

**Đề vẫn dùng A/B/C thì xáo nhãn có hại không?** Ở câu cặp thì không, còn đúng thêm một ít: 4,1 điểm [3,1; 5,1] trên Qwen3-4B và 4,3 điểm [1,8; 6,8] trên Mistral-7B. (Trang D15)

**Có cần xáo mọi câu không?** Nên xáo hết. Với LoaQ-R, xáo một phần tám số câu là đủ trên Qwen3-4B, nhưng Mistral-7B vẫn viết nhầm 28,3%. Xáo hết cũng không làm việc nén lâu hơn.

**Đề dùng ký hiệu không có trong kho xáo thì sao?** Ở câu cặp vẫn tốt: X, Y, Z và 1, 2, 3 không có trong câu mẫu nào mà chữ viết nhầm vẫn về 0%. Ở hai bài phụ với LoaQ-R, Mistral-7B không viết nhầm chữ nữa nhưng hay mở đầu bằng một từ như "The". Cho các chữ đó vào kho thì gần như hết. Khi dùng thật, hãy cho mọi ký hiệu sẽ gặp vào kho, và mọi loại câu hỏi sẽ gặp vào câu mẫu. (Trang D3)

**Sao không hiệu chuẩn bằng văn bản web như thường lệ?** Ở 2 bit, văn bản web cho kết quả gần mức đoán bừa trên bài này: 32,9% và 33,9%, trong khi luôn chọn một chữ cũng được 33%. Dùng câu trắc nghiệm thì tốt hơn nhiều, nhưng không xáo thì gặp lỗi viết nhầm chữ. (Trang D1, D19)

## Về kết quả

**Khác gì bài ACBQ?** ACBQ cải tiến thuật toán nén. Bài này cải tiến câu mẫu đưa vào thuật toán. Hai thứ ghép được với nhau, nhưng với bản ACBQ-R nhóm viết lại thì xáo nhãn chưa cứu được: bản nén gần như không còn đọc đề. Không nên suy ra ACBQ kém, vì đây không phải mã của tác giả. (Trang D4)

**Vì sao bản 2 bit vẫn kém bản gốc?** Xáo nhãn giúp mô hình dùng đúng ký hiệu, nhưng mô hình vẫn có thể chọn sai nội dung. Ở bài đọc hiểu bốn đáp án A/B/C/D, Qwen3-4B sau khi trộn câu mẫu và xáo nhãn đạt JointAcc 73,4%, thấp hơn bản gốc 9,2 điểm. Với Mistral-7B, mức chênh gần 20 điểm trên trang D20 ứng với bản chỉ dùng câu cặp. Khi trộn thêm câu đọc hiểu ở W2Q, mức chênh còn 8,8 điểm. (Trang D16, D20)

**Làm sao biết các số này đáng tin?** Luật chấm được khóa bằng mã băm trước khi chạy. Mọi bảng được tính lại từ câu trả lời gốc trên một máy khác. Kiểm thử [test_so_lieu.py](../tests/test_so_lieu.py) tính lại số trên 15 trang slide và các bảng chính trong tài liệu từ bảng gốc. Chỗ nào không đạt luật thì được ghi rõ là không đạt. (Trang D7)

**Dữ liệu lấy ở đâu, câu mẫu có trùng câu kiểm không?** Câu cặp lấy từ XNLI, câu đọc hiểu lấy từ Belebele. Câu mẫu và câu kiểm không chung tiền đề hay đoạn văn nào. (Trang D14)

**Đã ai làm chưa?** Nhóm chưa tìm thấy bài nào báo cáo lỗi này hay xáo nhãn trong câu mẫu khi nén. Tìm không thấy thì chưa chắc là chưa có. Các bài gần nhất nằm ở [bai-lien-quan.md](bai-lien-quan.md). (Trang D10)

**Kết quả này giúp được ai?** Người nén mô hình xuống 2 bit để làm trắc nghiệm hoặc phân loại. Họ chỉ cần sửa bước chuẩn bị câu mẫu, không phải đổi thuật toán.

**Đây có phải đề tài NLP không?** Có. Nén mô hình ngôn ngữ là một mảng quen thuộc của các hội nghị NLP. Lỗi ở đây là lỗi về ngôn ngữ: mô hình không còn đọc xem đề cho ký hiệu nào. Bài kiểm tra cũng là bài NLP, bằng cả tiếng Anh và tiếng Việt. (Trang D10)
