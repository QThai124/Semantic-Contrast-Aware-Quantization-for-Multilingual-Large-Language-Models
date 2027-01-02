"""Viết prompt cho tập hiệu chuẩn và cho đề kiểm tra, có hoặc không xáo nhãn.

Câu mẫu chỉ là câu hỏi, không bao giờ kèm đáp án. Thuật toán lượng tử hóa dựa vào đó để biết phần nào của mô hình cần giữ.
Thứ gì giống hệt nhau ở mọi câu mẫu thì dễ bị coi là hằng số, nên nếu câu nào cũng cho A, B, C thì bản 2 bit có thể viết
A, B, C cả khi đề cho X, Y, Z. Xáo nhãn là đổi ký hiệu và đổi thứ tự nghĩa ở từng câu mẫu.

Chuỗi dùng để sinh số ngẫu nhiên giữ nguyên như lúc thí nghiệm, nên cùng dữ liệu thì cho lại đúng từng câu mẫu đã dùng.
"""
import hashlib
import random

# Nghĩa của ba đáp án NLI: 0 = suy ra được, 1 = không rõ, 2 = mâu thuẫn.
MEANINGS = (
    "entailed by the premise",
    "neither entailed nor contradicted",
    "contradicted by the premise",
)

UPPER = "ABCDEFGHIJKLMNOPQRSTUVW"  # chừa X, Y, Z để dành cho đề kiểm tra
COLOURS = ("red", "blue", "green", "gold", "pink", "black", "white", "brown", "gray", "orange")

# Kho ký hiệu: tên loại -> (các ký hiệu, cách gọi chúng trong câu hỏi).
# X/Y/Z và 1/2/3 không nằm trong kho nào, để đề kiểm tra dùng ký hiệu chưa từng gặp.
POOLS = {
    "upper": (tuple(UPPER), "letter"),
    "lower": (tuple(UPPER.lower()), "letter"),
    "digit": (tuple("456789"), "digit"),
    "greek": (tuple("αβγδεζηθκλ"), "symbol"),
    "words": (COLOURS, "word"),
    "capital_words": (tuple(c.capitalize() for c in COLOURS), "word"),
}

# Ba thứ tự nghĩa thay phiên nhau, mỗi tiền đề một thứ tự.
ROTATION = ("012", "120", "201")

# Bốn cách gán nhãn cho câu mẫu. Trong ngoặc là tên dùng trong results/tables.
KINDS = {
    "fixed": "luôn A/B/C, luôn A = suy ra được; cách thường làm (K012)",
    "meaning": "luôn A/B/C, đổi thứ tự nghĩa (CYC)",
    "letters": "ba chữ khác nhau trong A–W ở mỗi câu, đổi thứ tự nghĩa (MULTI)",
    "symbols": "đổi cả loại ký hiệu ở mỗi câu, đổi thứ tự nghĩa; cách nhóm đề xuất (WIDE)",
}

MIXED_PREMISES, MIXED_QUESTIONS = 92, 108  # tập trộn: 92 tiền đề × 3 giả thuyết + 108 câu đọc hiểu = 384 câu, mỗi câu hai thứ tiếng


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generator(text):
    """Bộ sinh số ngẫu nhiên gắn với một câu cụ thể, chạy lại lúc nào cũng ra như cũ."""
    return random.Random(digest(text))


# ---------- câu hỏi NLI: ba đáp án

def question(symbols, word, order, premise, hypothesis):
    """Viết một câu hỏi NLI. Chữ số thứ i của `order` là nghĩa của ký hiệu thứ i."""
    a, b, c = symbols
    rows = "".join(f"{s} = {MEANINGS[int(d)]}\n" for s, d in zip((a, b, c), order, strict=True))
    return (
        f"Based only on the premise, assess the hypothesis.\n{rows}"
        f"Premise: {premise}\nHypothesis: {hypothesis}\n"
        f"Answer with one {word} only, {a}, {b} or {c}."
    )


def draw(kind, seed, row, language):
    """Ba ký hiệu và cách gọi chúng, cho một câu ở một ngôn ngữ."""
    if kind in ("fixed", "meaning"):
        return ("A", "B", "C"), "letter"
    if kind == "letters":
        return tuple(generator(f"w2g-nli-{seed}-{row}-{language}").sample(UPPER, 3)), "letter"
    if kind == "symbols":
        r = generator(f"w2l-{seed}-{row}-{language}")
        symbols, word = POOLS[r.choice(list(POOLS))]
        return tuple(r.sample(symbols, 3)), word
    raise ValueError(f"Không có cách gán nhãn tên {kind!r}, chỉ có {', '.join(KINDS)}")


def calibration(premises, kind, seed):
    """Viết cả tập câu mẫu NLI.

    premises: mỗi phần tử là một tiền đề, gồm một cặp (tiền đề, [ba giả thuyết]) cho từng ngôn ngữ.
    Trả về mỗi giả thuyết một danh sách câu hỏi, theo đúng thứ tự ngôn ngữ đưa vào.
    Số câu và nội dung câu giống hệt nhau ở mọi cách gán nhãn, chỉ khác ký hiệu và thứ tự nghĩa.
    """
    out = []
    for i, versions in enumerate(premises):
        order = "012" if kind == "fixed" else ROTATION[i % len(ROTATION)]
        for n in range(3):
            row = 3 * i + n
            out.append([
                question(*draw(kind, seed, row, language), order, premise, hypotheses[n])
                for language, (premise, hypotheses) in enumerate(versions)
            ])
    return out


def statement_question(symbols, word, order, premise, statements):
    """Bài toán phụ: chọn câu chắc chắn đúng trong ba giả thuyết. `order[i]` là số thứ tự của giả thuyết đứng ở ký hiệu thứ i."""
    a, b, c = symbols
    rows = "".join(f"{s}. {statements[int(k)]}\n" for s, k in zip((a, b, c), order, strict=True))
    return (
        f"Based only on the passage, choose the statement that must be true.\nPassage: {premise}\n{rows}"
        f"Answer with one {word} only, {a}, {b} or {c}."
    )


# ---------- câu đọc hiểu: bốn đáp án

def reading_question(symbols, word, order, passage, text, options):
    """Viết một câu đọc hiểu. `order[i]` là số thứ tự của phương án đứng ở ký hiệu thứ i."""
    a, b, c, d = symbols
    rows = "".join(f"{s}. {options[k]}\n" for s, k in zip((a, b, c, d), order, strict=True))
    return (
        f"Based only on the passage, choose the correct answer to the question.\n"
        f"Passage: {passage}\nQuestion: {text}\n{rows}"
        f"Answer with one {word} only, {a}, {b}, {c} or {d}."
    )


def turn(right, place):
    """Giữ thứ tự vòng của bốn phương án, xoay cho phương án đúng đứng ở vị trí `place`."""
    return [(right + i - place) % 4 for i in range(4)]


def draw_four(kind, seed, row, language):
    """Bốn ký hiệu và cách gọi chúng, cho một câu đọc hiểu."""
    if kind == "fixed":
        return ("A", "B", "C", "D"), "letter"
    if kind == "symbols":
        r = generator(f"w2p-{seed}-{row}-{language}")
        symbols, word = POOLS[r.choice(list(POOLS))]
        return tuple(r.sample(symbols, 4)), word
    raise ValueError(f"Câu đọc hiểu chỉ có cách 'fixed' và 'symbols', không có {kind!r}")


def reading_calibration(questions, kind, seed):
    """Câu mẫu đọc hiểu, không kèm đáp án. Bốn vị trí thay nhau chứa phương án đúng.

    questions: mỗi phần tử là (số thứ tự phương án đúng, [(đoạn văn, câu hỏi, [bốn phương án]) cho từng ngôn ngữ]).
    """
    return [
        [reading_question(*draw_four(kind, seed, i, language), turn(right, i % 4), *version) for language, version in enumerate(versions)]
        for i, (right, versions) in enumerate(questions)
    ]


def mixed_calibration(premises, questions, kind, seed):
    """Trộn câu NLI với câu đọc hiểu, tổng số câu vẫn bằng tập chỉ có NLI."""
    if len(premises) < MIXED_PREMISES or len(questions) < MIXED_QUESTIONS:
        raise ValueError(f"Tập trộn cần ít nhất {MIXED_PREMISES} tiền đề và {MIXED_QUESTIONS} câu đọc hiểu")
    pairs = calibration(premises[:MIXED_PREMISES], kind, seed)
    reading = reading_calibration(questions[:MIXED_QUESTIONS], kind, seed)
    named = [(f"nli-{seed}-{i}", row) for i, row in enumerate(pairs)] + [(f"read-{seed}-{i}", row) for i, row in enumerate(reading)]
    return [row for _, row in sorted(named, key=lambda x: digest("w2p-order-" + x[0]))]
