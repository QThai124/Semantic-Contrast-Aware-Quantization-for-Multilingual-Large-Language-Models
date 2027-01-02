"""Các tập câu mẫu đối chứng, dùng để tìm nguyên nhân lỗi và so xáo nhãn với những cách sửa khác.

Tập chính nằm ở prompts.py. Mọi hàm ở đây trả về cùng dạng: mỗi câu là [bản tiếng Anh, bản tiếng Việt]. Chuỗi sinh số ngẫu
nhiên giữ nguyên như lúc thí nghiệm, nên cho lại đúng từng câu đã dùng.
"""
from .prompts import ROTATION, UPPER, calibration, generator, question, reading_question, statement_question, turn


def spread(i, some, total):
    """Chọn `some` trong `total` tiền đề, rải đều."""
    return (i + 1) * some // total > i * some // total


def chosen_letters(premises, letters=("ABC",), orders=ROTATION):
    """Bộ chữ và thứ tự nghĩa chọn sẵn, thay phiên nhau theo tiền đề. Ví dụ letters=("KPR",) là luôn K/P/R, vẫn đổi thứ tự nghĩa."""
    return [[question(letters[i % len(letters)], "letter", orders[i % len(orders)], premise, h[n]) for premise, h in versions]
            for i, versions in enumerate(premises) for n in range(3)]


def partly_shuffled(premises, seed, some=16):
    """Chỉ xáo chữ ở `some` tiền đề, các câu còn lại giữ A/B/C. Mặc định 16 trên 128, tức 1/8 số câu."""
    usual, shuffled = calibration(premises, "meaning", seed), calibration(premises, "letters", seed)
    return [b if spread(i // 3, some, len(premises)) else a for i, (a, b) in enumerate(zip(usual, shuffled, strict=True))]


# ---------- hai bài toán phụ, mỗi bài một tập câu mẫu riêng

def statement_calibration(premises, seed, pool=None):
    """Chọn câu chắc chắn đúng trong ba câu. pool: kho chữ để xáo, None là giữ A/B/C. Mỗi tiền đề được hỏi ở ba thứ tự."""
    letters = lambda row, language: generator(f"w2g-mc-{seed}-{row}-{language}").sample(pool, 3) if pool else "ABC"
    return [[statement_question(letters(3 * i + k, j), "letter", order, *version) for j, version in enumerate(versions)]
            for i, versions in enumerate(premises) for k, order in enumerate(ROTATION)]


def reading_letters(questions, number, pool=None):
    """Câu đọc hiểu bốn đáp án, xáo trong một kho chữ in hoa. number: tập 1, 2 hoặc 3. pool=None là giữ A/B/C/D."""
    letters = lambda i, language: generator(f"w2h-{number}-{i}-{language}").sample(pool, 4) if pool else "ABCD"
    return [[reading_question(letters(i, j), "letter", turn(right, i % 4), *version) for j, version in enumerate(versions)]
            for i, (right, versions) in enumerate(questions)]


POOL_AW, POOL_AV, POOL_AZ = UPPER, UPPER[:-1], UPPER + "XYZ"


# ---------- văn bản web, tính bằng token nên cần tokenizer

def family(tokenizer, encoded):
    """Tên dùng trong chuỗi ngẫu nhiên: 'mistral' nếu câu bắt đầu bằng token mở đầu, còn lại là 'qwen'."""
    return "mistral" if tokenizer.bos_token_id is not None and encoded[0] == tokenizer.bos_token_id else "qwen"


def web_windows(tokenizer, documents, rows, seed, first, replaced):
    """Thay một số câu mẫu bằng đoạn văn bản web có đúng số token của câu đó.

    rows: câu mẫu đã tách token, dạng [[token tiếng Anh], [token tiếng Việt]]. Câu thứ i dùng văn bản thứ first + i của mỗi thứ
    tiếng. replaced(i): câu thứ i có bị thay không.
    """
    out = []
    for i, versions in enumerate(rows):
        if not replaced(i):
            out.append(versions)
            continue
        new = []
        for language, tokens in zip(documents, versions, strict=True):
            name = family(tokenizer, tokens)
            head = [tokenizer.bos_token_id] if name == "mistral" else []
            need = len(tokens) - len(head)
            text = tokenizer.encode(documents[language][first + i], add_special_tokens=False)
            if len(text) < need:
                raise ValueError(f"Văn bản {language} thứ {first + i} quá ngắn")
            start = generator(f"w2i-window-{name}-{seed}-{language}-{i}").randint(0, len(text) - need)
            new.append(head + text[start:start + need])
        out.append(new)
    return out


def web_passages(tokenizer, documents, number, count=64, size=2048, skip=1920):
    """Đoạn văn bản web 2.048 token, `count` đoạn mỗi thứ tiếng, không có câu hỏi. number: 0, 1, 2 ứng với ba tập câu mẫu."""
    sides = []
    for language in documents:
        found, passed = [], number * count
        for text in documents[language][skip:]:
            tokens = tokenizer.encode(text)[:size]
            if len(tokens) < size:
                continue
            if passed:
                passed -= 1
                continue
            found.append(tokens)
            if len(found) == count:
                break
        if len(found) < count:
            raise ValueError(f"Không đủ văn bản {language} dài")
        sides.append(found)
    return [list(pair) for pair in zip(*sides)]
