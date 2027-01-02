"""Hỏi mô hình rồi lấy token đầu tiên nó viết ra (greedy decoding), không ép chọn.

Cách chấm ép chọn (lấy ký hiệu có điểm cao nhất trong các ký hiệu đề cho) cũng được ghi lại để so, vì nó che mất lỗi nhầm chữ.

Câu cặp NLI dùng cùng tập kiểm tra với báo cáo: 200 tiền đề, mỗi tiền đề ba giả thuyết, hỏi ở ba thứ tự nghĩa.
Câu đọc hiểu là 531 câu Belebele, mỗi câu hỏi hai lần với phương án đúng ở hai vị trí khác nhau.
"""
from .prompts import question, reading_question, statement_question, turn
from .quantization import encode, pad_id

PAIR_FORMATS = {"A/B/C": ("ABC", "letter"), "X/Y/Z": ("XYZ", "letter"), "1/2/3": ("123", "digit")}
FOUR_FORMATS = {"A/B/C/D": ("ABCD", "letter"), "W/X/Y/Z": ("WXYZ", "letter"), "1/2/3/4": ("1234", "digit")}
ORDERS = (("012", "120", "201"), ("021", "102", "210"))  # tiền đề chẵn dùng ba thứ tự đầu, tiền đề lẻ dùng ba thứ tự sau


def pair_questions(premises, symbols, word):
    """Mỗi phần tử: (ký hiệu đề cho, ký hiệu đúng, [câu hỏi tiếng Anh, tiếng Việt])."""
    out = []
    for i, versions in enumerate(premises):
        for order in ORDERS[i % 2]:
            for n in range(3):
                out.append((symbols, symbols[order.index(str(n))], [question(symbols, word, order, p, h[n]) for p, h in versions]))
    return out


def statement_questions(premises, symbols, word):
    """Bài toán phụ: chọn câu chắc chắn đúng trong ba giả thuyết. Mỗi tiền đề được hỏi ở ba thứ tự."""
    return [(symbols, symbols[order.index("0")], [statement_question(symbols, word, order, p, h) for p, h in versions])
            for i, versions in enumerate(premises) for order in ORDERS[i % 2]]


def four_questions(questions, symbols, word):
    out = []
    for i, (right, versions) in enumerate(questions):
        for place in (i % 2, i % 2 + 2):
            out.append((symbols, symbols[place], [reading_question(symbols, word, turn(right, place), *v) for v in versions]))
    return out


def answer_tokens(tokenizer, symbols, word):
    """Token của từng ký hiệu khi đứng làm câu trả lời, và các token luôn đứng trước nó (Mistral viết riêng dấu cách trước chữ số)."""
    text = question(tuple(symbols[:3]), word, "012", "Apple", "the cat")
    base, said = encode(tokenizer, text), []
    for s in symbols:
        chat = [{"role": "user", "content": text}, {"role": "assistant", "content": s}]
        full = tokenizer.apply_chat_template(chat, tokenize=True, enable_thinking=False)
        if full[:len(base)] != base:
            raise ValueError("Mẫu hội thoại của mô hình đổi phần đầu khi có câu trả lời, chưa hỗ trợ")
        said.append(full[len(base):full.index(tokenizer.eos_token_id, len(base))])
    n = 0
    while n < min(map(len, said)) and len({x[n] for x in said}) == 1:
        n += 1
    if {len(x) for x in said} != {n + 1}:
        raise ValueError(f"Có ký hiệu dài hơn một token: {dict(zip(symbols, said))}")
    return said[0][:n], {x[-1]: s for x, s in zip(said, symbols)}


def first_tokens(model, rows, pad, batch, offered, lead=0):
    """Ngay sau mỗi prompt: token có điểm cao nhất, token có điểm cao nhất trong danh sách `offered`, và token mà mô hình
    muốn viết trước khi có `lead` token cuối cùng của prompt.

    Điểm được tính bằng số 32 bit như khi làm thí nghiệm. Với bfloat16, vài phần trăm số câu có hai token bằng điểm nhau, và khi đó
    argmax luôn lấy token đứng trước trong từ điển, tức là nghiêng về A hơn D.
    """
    import torch
    head = model.lm_head
    weight, bias = head.weight.float(), None if head.bias is None else head.bias.float()
    points = lambda states: torch.nn.functional.linear(states.float(), weight, bias)
    out, order = [None] * len(rows), sorted(range(len(rows)), key=lambda i: len(rows[i]))
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            sizes = torch.tensor([len(rows[i]) for i in part], device=device)
            ids = torch.tensor([rows[i] + [pad] * (int(sizes.max()) - len(rows[i])) for i in part], device=device)
            hidden, every = model.model(input_ids=ids, use_cache=False).last_hidden_state, torch.arange(len(part), device=device)
            scores = points(hidden[every, sizes - 1])
            if not torch.isfinite(scores).all():
                raise ValueError("Mô hình cho ra số không hợp lệ (nan hoặc vô cực), không chấm được")
            token, choice = scores.argmax(-1).tolist(), scores[:, offered].argmax(-1).tolist()
            before = points(hidden[every, sizes - 1 - lead]).argmax(-1).tolist() if lead else token
            for i, a, b, c in zip(part, token, choice, before, strict=True):
                out[i] = a, offered[b], c
    return out


def ask(model, tokenizer, questions, word, batch=16):
    """Hỏi mọi câu. Trả về câu trả lời mô hình tự viết, câu trả lời khi ép chọn trong các ký hiệu đề cho, và mô hình có tự
    viết phần đứng trước ký hiệu không (khoảng trắng của Mistral; các trường hợp khác luôn là có).

    Hai phần đầu ở dạng mà scoring.summary nhận: mỗi câu một bộ ba (đề cho, mô hình viết, đáp án) cho từng ngôn ngữ.
    """
    lead, known = answer_tokens(tokenizer, questions[0][0], word)
    rows = [encode(tokenizer, text) + lead for _, _, versions in questions for text in versions]
    said = first_tokens(model, rows, pad_id(tokenizer), batch, list(known), len(lead))
    read = lambda token: known.get(token) or (lambda s: s.strip() if s.strip() not in known.values() else s)(tokenizer.decode([token]))
    out = []
    for texts in ([read(token) for token, _, _ in said], [known[choice] for _, choice, _ in said]):
        texts = iter(texts)
        out.append([[(tuple(symbols), next(texts), right) for _ in versions] for symbols, right, versions in questions])
    begun = iter([not lead or start == lead[0] for _, _, start in said])
    return *out, [[next(begun) for _ in versions] for _, _, versions in questions]
