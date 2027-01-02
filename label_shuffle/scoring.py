"""Chấm câu trả lời mà mô hình tự viết ra.

Không ép mô hình chọn trong các đáp án: cách ép chọn che mất lỗi nhầm chữ, vì lúc đó mô hình không còn cơ hội viết ra một
chữ mà đề không cho.

Mỗi câu trả lời là một bộ ba (ký hiệu đề cho, token đầu tiên mô hình viết, ký hiệu đúng).
Mỗi câu hỏi có một bộ ba cho từng ngôn ngữ.
"""
LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVW")


def wrong_letter(offered, said):
    """Nhầm chữ: viết ra một chữ cái A–W mà đề không cho."""
    return said in LETTERS and said not in offered


def stray(offered, said):
    """Trả lời lạc: chữ viết ra không phải ký hiệu nào đề cho, gồm cả những từ như "The"."""
    return said not in offered


def joint(versions):
    """Đúng ở mọi ngôn ngữ của cùng một câu hỏi."""
    return all(said == right for _, said, right in versions)


def share(values):
    """Tỷ lệ phần trăm. Không có câu nào thì là nan, chỉ gặp khi chạy thử với vài tiền đề."""
    values = list(values)
    return 100 * sum(values) / len(values) if values else float("nan")


def summary(answers):
    """Ba con số (%) của một lượt chấm: nhầm chữ, trả lời lạc, JointAcc."""
    flat = [x for versions in answers for x in versions]
    return {
        "wrong_letter": share(wrong_letter(offered, said) for offered, said, _ in flat),
        "stray": share(stray(offered, said) for offered, said, _ in flat),
        "joint_acc": share(joint(versions) for versions in answers),
    }


def positions(answers):
    """Theo vị trí của ký hiệu trong đề: tỷ lệ được chọn, và tỷ lệ trả lời đúng khi đáp án nằm ở vị trí đó."""
    flat = [x for versions in answers for x in versions]
    places = range(len(flat[0][0]))
    return {
        "chosen": [share(said == offered[i] for offered, said, _ in flat) for i in places],
        "right_at": [share(said == right for offered, said, right in flat if right == offered[i]) for i in places],
    }


def by_language(answers):
    """Accuracy riêng từng ngôn ngữ, theo thứ tự các bản trong câu hỏi."""
    return [share(x[1] == x[2] for x in side) for side in zip(*answers, strict=True)]


def capitalized(answers):
    """Tỷ lệ câu trả lời là ký hiệu đề cho nhưng viết khác kiểu chữ hoa, chữ thường, ví dụ "Yes" khi đề cho "yes"."""
    return share(said not in offered and said.lower() in offered for versions in answers for offered, said, _ in versions)


def wrote(answers, letters):
    """Tỷ lệ câu trả lời là một trong các chữ `letters` mà đề không cho."""
    return share(said in set(letters) - set(offered) for versions in answers for offered, said, _ in versions)
