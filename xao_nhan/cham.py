"""Chấm câu trả lời mà mô hình tự viết ra.

Không ép mô hình chọn trong ba đáp án: cách ép chọn che mất lỗi viết nhầm chữ, vì lúc đó mô hình
không còn cơ hội viết ra một chữ mà đề không cho.

Mỗi câu trả lời là một bộ ba (ký hiệu đề cho, token đầu tiên mô hình viết, ký hiệu đúng).
Mỗi câu hỏi có một bộ ba cho từng ngôn ngữ.
"""
import random

LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVW")


def wrong_letter(offered, said):
    """Viết nhầm chữ: viết ra một chữ cái A–W mà đề không cho."""
    return said in LETTERS and said not in offered


def stray(offered, said):
    """Trả lời lạc: chữ viết ra không phải ký hiệu nào đề cho, gồm cả những từ như "The"."""
    return said not in offered


def joint(versions):
    """Đúng ở mọi ngôn ngữ của cùng một câu hỏi."""
    return all(said == right for _, said, right in versions)


def share(values):
    values = list(values)
    return 100 * sum(values) / len(values)


def summary(answers):
    """Ba con số (%) của một lượt chấm: viết nhầm chữ, trả lời lạc, JointAcc."""
    flat = [x for versions in answers for x in versions]
    return {
        "viet_nham_chu": share(wrong_letter(offered, said) for offered, said, _ in flat),
        "tra_loi_lac": share(stray(offered, said) for offered, said, _ in flat),
        "joint_acc": share(joint(versions) for versions in answers),
    }


def compare(old, new, groups, draws=2000, seed=0):
    """JointAcc của `new` hơn `old` bao nhiêu điểm, kèm khoảng tin cậy 95%.

    groups cho biết mỗi câu thuộc tiền đề nào. Rút lại cả tiền đề chứ không rút từng câu, vì các
    câu chung một tiền đề không độc lập với nhau.
    """
    gain = {}
    for a, b, g in zip(old, new, groups, strict=True):
        gain.setdefault(g, []).append(joint(b) - joint(a))
    totals = [(sum(v), len(v)) for v in gain.values()]

    def mean(rows):
        return 100 * sum(s for s, _ in rows) / sum(n for _, n in rows)

    r = random.Random(seed)
    spread = sorted(mean(r.choices(totals, k=len(totals))) for _ in range(draws))
    return mean(totals), spread[int(0.025 * draws)], spread[int(0.975 * draws) - 1]
