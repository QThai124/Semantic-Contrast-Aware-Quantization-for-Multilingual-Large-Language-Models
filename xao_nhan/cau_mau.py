"""Viết câu mẫu (tập hiệu chuẩn) cho bài suy luận câu cặp, có hoặc không xáo nhãn.

Câu mẫu chỉ là câu hỏi, không bao giờ kèm đáp án. Thuật toán nén dựa vào đó để biết phần nào
của mô hình cần giữ. Thứ gì giống hệt nhau ở mọi câu mẫu thì dễ bị coi là hằng số, nên nếu câu
nào cũng cho A, B, C thì bản nén 2 bit có thể viết A, B, C cả khi đề cho X, Y, Z.
"""
import hashlib
import random

# Nghĩa của ba đáp án: 0 = suy ra được, 1 = không rõ, 2 = mâu thuẫn.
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

# Bốn cách viết câu mẫu. Trong ngoặc là tên dùng ở thư mục thi_nghiem.
KINDS = {
    "co_dinh": "luôn A/B/C, luôn A = suy ra được; cách thường làm (K012)",
    "xao_nghia": "luôn A/B/C, đổi thứ tự nghĩa (CYC)",
    "xao_chu": "ba chữ khác nhau trong A–W ở mỗi câu, đổi thứ tự nghĩa (MULTI)",
    "xao_loai": "đổi cả loại ký hiệu ở mỗi câu, đổi thứ tự nghĩa (WIDE)",
}


def question(symbols, word, order, premise, hypothesis):
    """Viết một câu hỏi. Chữ số thứ i của `order` là nghĩa của ký hiệu thứ i."""
    a, b, c = symbols
    rows = "".join(f"{s} = {MEANINGS[int(d)]}\n" for s, d in zip((a, b, c), order, strict=True))
    return (
        f"Based only on the premise, assess the hypothesis.\n{rows}"
        f"Premise: {premise}\nHypothesis: {hypothesis}\n"
        f"Answer with one {word} only, {a}, {b} or {c}."
    )


def generator(text):
    """Bộ sinh số ngẫu nhiên gắn với một câu cụ thể, chạy lại lúc nào cũng ra như cũ."""
    return random.Random(hashlib.sha256(text.encode("utf-8")).hexdigest())


def draw(kind, seed, row, language, pools=POOLS):
    """Ba ký hiệu và cách gọi chúng, cho một câu ở một ngôn ngữ."""
    if kind in ("co_dinh", "xao_nghia"):
        return ("A", "B", "C"), "letter"
    if kind == "xao_chu":
        return tuple(generator(f"w2g-nli-{seed}-{row}-{language}").sample(UPPER, 3)), "letter"
    if kind == "xao_loai":
        r = generator(f"w2l-{seed}-{row}-{language}")
        symbols, word = pools[r.choice(list(pools))]
        return tuple(r.sample(symbols, 3)), word
    raise ValueError(f"Không có cách viết câu mẫu tên {kind!r}, chỉ có {', '.join(KINDS)}")


def calibration(premises, kind, seed, pools=POOLS):
    """Viết cả tập câu mẫu.

    premises: mỗi phần tử là một tiền đề, gồm một cặp (tiền đề, [ba giả thuyết]) cho từng ngôn ngữ.
    pools: kho ký hiệu cho cách "xao_loai". Khi dùng thật, kho nên có đủ mọi ký hiệu sẽ gặp.
    Trả về mỗi giả thuyết một danh sách câu hỏi, theo đúng thứ tự ngôn ngữ đưa vào.
    Số câu và nội dung câu giống hệt nhau ở mọi cách viết, chỉ khác ký hiệu và thứ tự nghĩa.
    """
    out = []
    for i, versions in enumerate(premises):
        order = "012" if kind == "co_dinh" else ROTATION[i % len(ROTATION)]
        for n in range(3):
            row = 3 * i + n
            out.append([
                question(*draw(kind, seed, row, language, pools), order, premise, hypotheses[n])
                for language, (premise, hypotheses) in enumerate(versions)
            ])
    return out
