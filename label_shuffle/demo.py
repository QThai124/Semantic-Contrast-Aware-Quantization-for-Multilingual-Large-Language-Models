"""In vài câu mẫu trước và sau khi xáo nhãn, rồi chấm thử hai bản trả lời. Chạy: python -m label_shuffle demo"""
from . import KINDS, calibration, summary

# Câu tự viết để minh họa. Ba giả thuyết theo thứ tự: suy ra được, không rõ, mâu thuẫn.
PREMISES = [
    [
        ("Lan is reading a book in the library.",
         ["Lan is indoors.", "Lan is reading a novel.", "Lan is swimming in the sea."]),
        ("Lan đang đọc sách trong thư viện.",
         ["Lan đang ở trong nhà.", "Lan đang đọc tiểu thuyết.", "Lan đang bơi ngoài biển."]),
    ],
    [
        ("The shop closes at six every day.",
         ["The shop is closed at midnight.", "The shop sells bread.", "The shop is open all night."]),
        ("Cửa hàng đóng cửa lúc sáu giờ mỗi ngày.",
         ["Nửa đêm cửa hàng không mở.", "Cửa hàng bán bánh mì.", "Cửa hàng mở suốt đêm."]),
    ],
]


def show(kind, count=2):
    print(f"\n===== {kind}: {KINDS[kind]} =====")
    rows = calibration(PREMISES, kind, seed=1009)
    for row in rows[::3][:count]:
        print("\n" + row[1])


def demo_scores():
    """Đề cho X/Y/Z. Bản thứ nhất chọn đúng vị trí nhưng viết chữ của câu mẫu, bản thứ hai viết đúng."""
    offered, position = ("X", "Y", "Z"), {"X": "A", "Y": "B", "Z": "C"}
    right = ["X", "Y", "Z", "Z"]
    wrong = [[(offered, position[x], x)] * 2 for x in right]
    good = [[(offered, x, x)] * 2 for x in right]
    print("\n===== Chấm thử (%): nhầm chữ, trả lời lạc, JointAcc =====")
    print("Viết chữ của câu mẫu:", summary(wrong))
    print("Viết chữ của đề:     ", summary(good))


def main():
    show("fixed")
    show("symbols")
    demo_scores()
