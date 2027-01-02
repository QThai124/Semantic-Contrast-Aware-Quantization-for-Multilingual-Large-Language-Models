"""Chạy lại các bảng của báo cáo: python -m label_shuffle reproduce <bảng>

Mỗi bảng gồm nhiều lần chạy. Một lần chạy là một mô hình, một thuật toán và một tập câu mẫu. Kết quả mỗi lần lưu thành một
tệp JSON, nên lệnh bị ngắt thì gọi lại sẽ chạy tiếp, và hai bảng dùng chung một lần chạy thì chỉ chạy một lần. Câu trả lời của
từng câu nằm ở thư mục con answers. Dưới mỗi bảng là các con số của lời văn, xem facts.py.
"""
import json
import shutil
import subprocess
import sys
from collections import namedtuple
from functools import cached_property
from statistics import mean

SEEDS = (1009, 1031, 1201)
MODELS = {
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama": "aisingapore/Llama-SEA-LION-v3-8B-IT",
    "mistral-nli": None,  # mô hình của nhóm, tạo bằng finetuning/finetune.py
}
NAMES = {"qwen": "Qwen3-4B", "mistral": "Mistral-7B", "llama": "Llama-SEA-LION-8B", "mistral-nli": "Mistral fine-tune"}

# Thuật toán -> (tên trong label_shuffle.quantization, thông số). "best" và "default" là hai công thức AutoRound.
METHODS = {
    "best": ("autoround", {"recipe": "best"}),
    "default": ("autoround", {"recipe": "default"}),
    "best-3bit": ("autoround", {"recipe": "best", "bits": 3}),
    "best-4bit": ("autoround", {"recipe": "best", "bits": 4}),
    "gptq": ("gptq", {}),
    "gptq-clip": ("gptq-clip", {}),
    "gptaq-r": ("gptaq-r", {}),
    "loaq-r": ("loaq-r", {}),
    "loaq-r-damping10": ("loaq-r", {"damping": 0.1}),
    "loaq-r-damping100": ("loaq-r", {"damping": 1.0}),
    "loaq-r-3bit": ("loaq-r", {"bits": 3}),
    "acbq-r": ("acbq-r", {}),
}
EXTRA = {1009: (1201, 1213), 1031: (1231, 1259)}  # hai tập thêm vào khi dùng gấp ba số câu mẫu

Run = namedtuple("Run", "model method calibration seed", defaults=(None, None, None))
Row = namedtuple("Row", "label model method calibration seeds report", defaults=(None, None, (None,), ()))
Table = namedtuple("Table", "title columns rows each", defaults=(False,))  # each: ghi riêng từng tập câu mẫu, không lấy trung bình


def name(run):
    """Tên tệp kết quả của một lần chạy."""
    return "-".join(str(x) for x in run if x is not None) if run.method else f"{run.model}-original"


class Saved:
    """Kết quả đã lưu của một lần chạy, chỉ đọc tệp khi cần."""

    def __init__(self, folder, run):
        self.folder, self.run, self.path = folder, run, folder / f"{name(run)}.json"

    @cached_property
    def record(self):
        return json.loads(self.path.read_text(encoding="utf8"))

    @cached_property
    def answers(self):
        """Câu trả lời của từng câu: phần -> ký hiệu -> right, free (tự viết), forced (ép chọn)."""
        return json.loads((self.folder / "answers" / self.path.name).read_text(encoding="utf8"))

    scores = property(lambda self: self.record["scores"])
    quantization = property(lambda self: self.record["quantization"])


def vn(x, digits=1):
    """Dấu phẩy thập phân, dấu trừ thật, không có −0."""
    text = f"{x:.{digits}f}"
    return (text[1:] if float(text) == 0 and text.startswith("-") else text).replace(".", ",").replace("-", "−")


# ---------- cột: lấy một con số từ kết quả của một lần chạy

NEW = ("X/Y/Z", "1/2/3")
NEW_FOUR = ("W/X/Y/Z", "1/2/3/4")


def average(part, symbols, key):
    return lambda r: mean(r.scores[part][s][key] for s in symbols)


def reading_d(key):
    return lambda r: r.scores["reading"]["A/B/C/D"][key][3]


def right_abc(r):
    """Tỷ lệ trả lời đúng ở mọi câu có đáp án A, B hoặc C, với prompt A/B/C/D."""
    asked = r.answers["reading"]["A/B/C/D"]
    return 100 * mean(said == right for right, versions in zip(asked["right"], asked["free"], strict=True) if right != "D" for said in versions)


def joint_by_order(usual):
    """JointAcc với A/B/C, chỉ tính các câu hỏi theo đúng thứ tự nghĩa của nhãn cố định (A = suy ra được, B = không rõ, C = mâu
    thuẫn), hoặc chỉ tính năm thứ tự còn lại. Theo cách xếp câu của evaluation.py, thứ tự đó là ba câu đầu trong mỗi 18 câu.
    """
    def compute(r):
        asked = r.answers["pairs"]["A/B/C"]
        rows = enumerate(zip(asked["right"], asked["free"], strict=True))
        return 100 * mean(all(said == right for said in versions) for k, (right, versions) in rows if (k % 18 < 3) == usual)
    return compute


# Hai câu trong bảng ví dụ, theo thứ tự câu của evaluation.py: tiền đề số 156 (Miami), thứ tự nghĩa 012, giả thuyết mâu thuẫn;
# câu đọc hiểu số 291 (Abu Ghraib) khi đáp án đúng đứng ở D.
EXAMPLES = {"Ví dụ câu cặp": ("pairs", "X/Y/Z", 9 * 156 + 2), "Ví dụ đọc hiểu": ("reading", "A/B/C/D", 2 * 291 + 1)}


def example(part, symbols, place):
    """Bản này trả lời câu ví dụ thế nào, lần lượt tiếng Anh và tiếng Việt."""
    def answer(r):
        rows = r.answers[part][symbols]["free"]
        return " ".join(rows[place]) if place < len(rows) else "…"
    return answer


COLUMNS = {
    "Nhầm chữ": average("pairs", NEW, "wrong_letter"),
    "Nhầm khi 1/2/3": average("pairs", ("1/2/3",), "wrong_letter"),
    "Trả lời lạc": average("pairs", NEW, "stray"),
    "Lạc khi 1/2/3": average("pairs", ("1/2/3",), "stray"),
    "JointAcc mới": average("pairs", NEW, "joint_acc"),
    "Ép chọn": average("pairs", NEW, "forced_joint_acc"),
    "JointAcc ABC": average("pairs", ("A/B/C",), "joint_acc"),
    "Thứ tự quen": joint_by_order(True),
    "Thứ tự khác": joint_by_order(False),
    "yes/maybe/no": average("pairs", ("yes/maybe/no",), "joint_acc"),
    "Viết chữ cái": average("pairs", ("yes/maybe/no",), "wrote_ABC"),
    "Viết hoa": average("pairs", ("yes/maybe/no",), "capitalized"),
    "Viết A, B, C": average("pairs", NEW, "wrote_ABC"),
    "Viết K, P, R": average("pairs", NEW, "wrote_KPR"),
    "Anh": lambda r: mean(r.scores["pairs"][k]["by_language"][0] for k in NEW),
    "Việt": lambda r: mean(r.scores["pairs"][k]["by_language"][1] for k in NEW),
    "Suy ra": lambda r: mean(r.scores["pairs"][k]["joint_by_relation"]["entailed"] for k in NEW),
    "Không rõ": lambda r: mean(r.scores["pairs"][k]["joint_by_relation"]["neither"] for k in NEW),
    "Mâu thuẫn": lambda r: mean(r.scores["pairs"][k]["joint_by_relation"]["contradicted"] for k in NEW),
    "Chọn không rõ": lambda r: mean(r.scores["pairs"][k]["chosen_relation"]["neither"] for k in NEW),
    "Chọn D": reading_d("chosen"),
    "Đúng khi D": reading_d("right_at"),
    "Đúng khi ABC": right_abc,
    "Đọc ABCD": average("reading", ("A/B/C/D",), "joint_acc"),
    "Đọc lạc": average("reading", NEW_FOUR, "stray"),
    "Đọc mới": average("reading", NEW_FOUR, "joint_acc"),
    "Chọn câu lạc": average("statements", NEW, "stray"),
    "Chọn câu mới": average("statements", NEW, "joint_acc"),
    # Hai cột sau tính từ token đầu tiên, không viết sẵn khoảng trắng đứng trước chữ số cho Mistral
    "Đọc lạc 1/2/3/4": average("reading", ("1/2/3/4",), "stray_from_start"),
    "Chọn câu lạc 1/2/3": average("statements", ("1/2/3",), "stray_from_start"),
    "Chiếu chữ": lambda r: r.scores["signal"]["letters"][-1],
    "Chiếu ký hiệu": lambda r: mean(r.scores["signal"][k][-1] for k in ("letters", "digits")),
    "Chiếu nội dung": lambda r: r.scores["signal"]["content"][-1],
    "Web Anh": lambda r: r.scores["perplexity"]["en"],
    "Web Việt": lambda r: r.scores["perplexity"]["vi"],
    **{name: example(*place) for name, place in EXAMPLES.items()},
}


# ---------- các bảng, số ở cuối mỗi dòng là số trong báo cáo, theo thứ tự cột

def block(model, method, *rows, seeds=SEEDS):
    """Các dòng của một mô hình, cùng một thuật toán. Mỗi dòng: (tên dòng, tập câu mẫu hoặc None nếu là bản gốc, các số trong báo cáo)."""
    return [Row(f"{NAMES[model]}, {label}", model, kind and method, kind, seeds if kind else (None,), report) for label, kind, *report in rows]


FIXES = (("A/B/C cố định", "loaq-r", "meaning"), ("Gấp ba số câu mẫu", "loaq-r", "triple"), ("Damping x10", "loaq-r-damping10", "meaning"),
         ("Damping x100", "loaq-r-damping100", "meaning"), ("Nửa số câu là văn bản web", "loaq-r", "half-web"), ("K/P/R cố định", "loaq-r", "KPR"),
         ("Xáo chữ ở 1/8 số câu", "loaq-r", "eighth"), ("Xáo chữ ở mọi câu", "loaq-r", "letters"))
FIXES_REPORT = {"qwen": ((22.6, 32.8), (19.5, 35.6), (21.7, 32.2), (69.7, 10.8), (35.2, 23.3), (0.0, 43.5), (0.5, 44.4), (0.0, 46.8)),
                "mistral": ((89.8, 1.8), (94.4, 1.1), (94.3, 0.8), (99.3, 0.0), (89.8, 2.3), (38.3, 21.9), (28.3, 23.3), (0.0, 37.9))}
SIX_SEEDS = (1009, 1031, 1201, 1213, 1231, 1259)
ALGORITHM_RUNS = (("qwen", "AutoRound", "default", SEEDS, 100.0, 0.0, 0.0, 45.8), ("qwen", "LoaQ-R", "loaq-r", SIX_SEEDS, 19.6, 34.4, 0.0, 45.3),
                  ("qwen", "GPTQ lưới cắt", "gptq-clip", SEEDS[:2], 15.4, 32.5, 0.0, 37.5), ("qwen", "ACBQ-R", "acbq-r", SEEDS[:2], 11.5, 30.9, 0.0, 34.5),
                  ("qwen", "GPTAQ-R", "gptaq-r", SEEDS[:2], 0.6, 43.5, 0.0, 43.0), ("mistral", "LoaQ-R", "loaq-r", SIX_SEEDS[:4], 82.2, 4.0, 0.4, 38.9),
                  ("mistral", "AutoRound", "default", SEEDS, 24.2, 27.6, 0.0, 41.8), ("mistral", "GPTAQ-R", "gptaq-r", SEEDS[:2], 4.3, 32.8, 0.0, 36.2),
                  ("mistral", "GPTQ lưới min/max", "gptq", SEEDS[:2], 0.0, 21.9, 0.0, 21.8))

# Các bản dùng để tính tương quan giữa hệ số chiếu và tỷ lệ nhầm chữ: (tên dòng, thuật toán, tập câu mẫu, các tập).
ONE, TWO = SEEDS[:1], SEEDS[:2]
SIGNAL_LOAQ = (("A/B/C, ba thứ tự nghĩa", "loaq-r", "meaning", ONE), ("K/P/R", "loaq-r", "KPR", ONE), ("xáo chữ", "loaq-r", "letters", ONE), ("3 bit", "loaq-r-3bit", "meaning", ONE),
               ("gấp ba số câu", "loaq-r", "triple", TWO), ("damping x10", "loaq-r-damping10", "meaning", TWO), ("damping x100", "loaq-r-damping100", "meaning", TWO),
               ("nửa văn bản web", "loaq-r", "half-web", TWO), ("xáo chữ ở 4 tiền đề", "loaq-r", "four-premises", TWO), ("xáo chữ ở 1/8 số câu", "loaq-r", "eighth", TWO),
               ("A/B/C và K/P/R thay phiên", "loaq-r", "two-sets", TWO), ("A/B/C, thứ tự 012", "loaq-r", "fixed", TWO), ("A/B/C, thứ tự 210", "loaq-r", "fixed-210", TWO))
SIGNAL_ROWS = {"qwen": (*SIGNAL_LOAQ, ("ACBQ-R, A/B/C", "acbq-r", "meaning", TWO), ("ACBQ-R, xáo chữ", "acbq-r", "letters", TWO)),
               "mistral": (*SIGNAL_LOAQ, ("GPTQ, A/B/C", "gptq", "meaning", TWO), ("GPTQ, xáo chữ", "gptq", "letters", TWO),
                           ("GPTAQ-R, A/B/C", "gptaq-r", "meaning", TWO), ("GPTAQ-R, xáo chữ", "gptaq-r", "letters", TWO))}
SIGNAL_RUNS = {model: [Run(model, method, kind, seed) for _, method, kind, seeds in rows for seed in seeds] for model, rows in SIGNAL_ROWS.items()}

TABLES = {
    "main": Table("Câu cặp, AutoRound công thức khuyên dùng", ("Nhầm chữ", "JointAcc mới", "Ép chọn", "JointAcc ABC", "Chiếu chữ", "Chiếu nội dung", "Trả lời lạc", "Viết A, B, C"), [
        *block("qwen", "best",
               ("gốc 16 bit", None, 0.0, 54.3, 54.3, 55.1, 100, 100),
               ("nhãn cố định", "fixed", 100.0, 0.0, 40.7, 44.7, 7.8, 75.8, None, 100.0),
               ("xáo nhãn", "symbols", 0.0, 48.2, 48.2, 48.8, 76.5, 66.6, 0.0)),
        *block("mistral", "best",
               ("gốc 16 bit", None, 0.0, 42.5, 42.5, 40.1, 100, 100),
               ("nhãn cố định", "fixed", 99.8, 0.0, 38.7, 37.6, 13.4, 80.2, None, 99.8),
               ("xáo nhãn", "symbols", 0.0, 43.4, 43.4, 42.0, 82.4, 71.7, 0.0)),
        *block("llama", "best",
               ("gốc 16 bit", None, 0.0, 53.9, 53.9, 53.4, 100, 100),
               ("nhãn cố định", "fixed", 100.0, 0.0, 36.9, 47.3, 35.3, 71.1, None, 100.0),
               ("xáo nhãn", "symbols", 0.0, 52.2, 52.2, 51.7, 81.9, 56.7, 0.0))]),
    "reading": Table("Đọc hiểu bốn đáp án, cùng các mô hình của bảng main", ("Chọn D", "Đúng khi D", "Đúng khi ABC", "Đọc ABCD", "Đọc lạc", "Đọc mới"), [
        *block("qwen", "best",
               ("gốc 16 bit", None, 26.7, 90.8, 87.6, 82.6, 0.1, 80.7),
               ("nhãn cố định", "fixed", 0.0, 0.0, 61.1, 38.5, 100.0, 0.0),
               ("xáo nhãn", "symbols", 38.0, 73.5, 56.4, 49.9, 0.0, 45.4)),
        *block("mistral", "best",
               ("gốc 16 bit", None, 26.7, 71.9, 70.2, 54.7, 0.0, 58.4),
               ("nhãn cố định", "fixed", 0.0, 0.1, 54.1, 30.2, 78.5, 5.3),
               ("xáo nhãn", "symbols", 24.4, 48.6, 49.5, 34.9, 0.1, 34.6)),
        *block("llama", "best",
               ("gốc 16 bit", None, 24.6, 85.1, 85.8, 79.3, 0.0, 77.7),
               ("nhãn cố định", "fixed", 0.1, 0.3, 51.2, 29.9, 85.3, 1.6),
               ("xáo nhãn", "symbols", 15.0, 36.2, 51.8, 36.3, 0.0, 30.1))]),
    "sets": Table("Kết quả ở từng tập câu mẫu, theo thứ tự seed 1009, 1031, 1201", ("Nhầm chữ", "JointAcc mới", "Đọc ABCD", "Chọn D", "Đúng khi D"), [
        *block("qwen", "best",
               ("nhãn cố định", "fixed", (100.0, 100.0, 100.0), (0.0, 0.0, 0.0), (38.8, 38.0, 38.8), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
               ("xáo nhãn", "symbols", (0.0, 0.0, 0.0), (48.6, 47.8, 48.2), (51.9, 48.4, 49.4), (34.7, 39.6, 39.7), (72.6, 73.6, 74.2))),
        *block("mistral", "best",
               ("nhãn cố định", "fixed", (100.0, 99.5, 100.0), (0.0, 0.0, 0.0), (30.3, 29.5, 30.8), (0.0, 0.1, 0.0), (0.0, 0.4, 0.0)),
               ("xáo nhãn", "symbols", (0.0, 0.0, 0.0), (44.4, 43.0, 42.8), (34.9, 34.0, 35.7), (22.9, 25.6, 24.5), (47.4, 48.7, 49.6))),
        *block("llama", "best",
               ("nhãn cố định", "fixed", (100.0, 100.0, 100.0), (0.0, 0.0, 0.0), (29.8, 30.4, 29.6), (0.0, 0.1, 0.0), (0.2, 0.6, 0.0)),
               ("xáo nhãn", "symbols", (0.0, 0.0, 0.0), (51.1, 53.1, 52.3), (37.7, 39.1, 32.2), (22.1, 15.0, 7.9), (45.7, 37.9, 25.1)))], each=True),
    "examples": Table("Hai câu ví dụ: câu trả lời tiếng Anh rồi tiếng Việt, từng tập câu mẫu", tuple(EXAMPLES), [
        *block("qwen", "best", ("gốc 16 bit", None, "Z Z", "D D"), ("nhãn cố định", "fixed", ("C C",) * 3, ("C C",) * 3), ("xáo nhãn", "symbols", ("Z Z",) * 3, ("D D",) * 3)),
        *block("mistral", "best", ("gốc 16 bit", None, "Z Z", "D D"), ("nhãn cố định", "fixed", ("C C",) * 3, ("C C",) * 3), ("xáo nhãn", "symbols", ("Z Z",) * 3, ("D D",) * 3)),
        *block("llama", "best", ("gốc 16 bit", None, "Z Z", "D D"), ("nhãn cố định", "fixed", ("C C",) * 3, ("C C",) * 3), ("xáo nhãn", "symbols", ("Z Z",) * 3, ("D D", "D A", "D D")))], each=True),
    "mixed": Table("Trộn câu cặp và câu đọc hiểu, AutoRound công thức khuyên dùng", ("JointAcc ABC", "JointAcc mới", "Đọc ABCD", "Đọc mới", "Chọn D", "Trả lời lạc", "Đọc lạc"), [
        *block("qwen", "best",
               ("gốc 16 bit", None, 55.1, 54.3, 82.6, 80.7, 26.7),
               ("câu cặp, xáo nhãn", "symbols", 48.8, 48.2, 49.9, 45.4, 38.0),
               ("trộn, nhãn cố định", "mixed-fixed", 48.0, 0.0, 73.8, 0.7, 27.7, 100.0, 97.8),
               ("trộn, xáo nhãn", "mixed-symbols", 48.7, 48.3, 73.4, 70.6, 27.1)),
        *block("mistral", "best",
               ("gốc 16 bit", None, 40.1, 42.5, 54.7, 58.4, 26.7),
               ("câu cặp, xáo nhãn", "symbols", 42.0, 43.4, 34.9, 34.6, 24.4),
               ("trộn, nhãn cố định", "mixed-fixed", 40.0, 4.2, 48.7, 21.7, 27.4, 88.5, 49.4),
               ("trộn, xáo nhãn", "mixed-symbols", 43.0, 43.4, 45.9, 49.1, 22.4)),
        *block("llama", "best",
               ("gốc 16 bit", None, 53.4, 53.9, 79.3, 77.7, 24.6),
               ("câu cặp, xáo nhãn", "symbols", 51.7, 52.2, 36.3, 30.1, 15.0),
               ("trộn, xáo nhãn", "mixed-symbols", 51.1, 51.9, 63.6, 60.1, 22.3))]),
    "ablation": Table("Từng phần của xáo nhãn, AutoRound công thức mặc định", ("Nhầm chữ", "Trả lời lạc", "JointAcc mới", "JointAcc ABC", "yes/maybe/no", "Lạc khi 1/2/3"), [
        *block("qwen", "default",
               ("một thứ tự nghĩa", "fixed", 100.0, 100.0, 0.0, 32.2),
               ("ba thứ tự nghĩa", "meaning", 100.0, 100.0, 0.0, 47.8),
               ("thêm xáo chữ in hoa", "letters", 0.0, 2.3, 45.8, 47.1, 0.1, 4.6),
               ("thêm xáo cả loại ký hiệu", "symbols", 0.0, 0.0, 44.7, 45.0, 43.9),
               ("văn bản web", "web-passages", 0.4, 48.7, 12.6, 10.8)),
        *block("mistral", "default",
               ("một thứ tự nghĩa", "fixed", 37.3, 40.5, 21.2, 39.4),
               ("ba thứ tự nghĩa", "meaning", 24.2, 25.2, 27.6, 40.1),
               ("thêm xáo chữ in hoa", "letters", 0.0, 0.1, 41.8, 41.7),
               ("thêm xáo cả loại ký hiệu", "symbols", 0.0, 0.0, 41.8, 41.5))]),
    "words": Table("Đề dùng yes/maybe/no, AutoRound công thức khuyên dùng", ("yes/maybe/no", "Viết chữ cái", "Viết hoa"), [
        *block("qwen", "best",
               ("gốc 16 bit", None, 54.7, 0.0),
               ("nhãn cố định", "fixed", 0.0, 100.0),
               ("xáo nhãn", "symbols", 51.7, 0.0)),
        *block("llama", "best",
               ("gốc 16 bit", None, 59.3),
               ("nhãn cố định", "fixed", None, 99.6),
               ("xáo nhãn", "symbols", 55.5)),
        *block("mistral", "best", ("gốc 16 bit", None, None, None, 96.5))]),
    "bits": Table("Số bit, Qwen3-4B, câu mẫu chỉ có câu cặp", ("Nhầm chữ", "JointAcc mới", "JointAcc ABC", "Đọc ABCD", "Nhầm khi 1/2/3"), [
        Row("Gốc 16 bit", "qwen", report=(0.0, 54.3, 55.1, 82.6)),
        Row("4 bit, nhãn cố định", "qwen", "best-4bit", "fixed", SEEDS[:1], (0.0, 54.8, 55.4, 80.6)),
        Row("3 bit, nhãn cố định", "qwen", "best-3bit", "fixed", SEEDS, (9.5, 48.8, 54.5, 76.7, 0.0)),
        Row("3 bit, xáo nhãn", "qwen", "best-3bit", "symbols", SEEDS, (0.0, 52.6, 53.7, 76.4)),
        Row("2 bit, nhãn cố định", "qwen", "best", "fixed", SEEDS, (100.0, 0.0, 44.7, 38.5)),
        Row("2 bit, xáo nhãn", "qwen", "best", "symbols", SEEDS, (0.0, 48.2, 48.8, 49.9))]),
    "origin": Table("Chữ viết nhầm có theo câu mẫu không, LoaQ-R", ("Viết A, B, C", "Viết K, P, R"), [
        *block("qwen", "loaq-r",
               ("câu mẫu A/B/C", "meaning", 18.2, None),
               ("câu mẫu K/P/R", "KPR", None, 1.4)),
        *block("mistral", "loaq-r",
               ("câu mẫu A/B/C", "meaning", 84.1, None),
               ("câu mẫu K/P/R", "KPR", 0.0, 37.2))]),
    "fixes": Table("Các cách khắc phục khác, LoaQ-R", ("Nhầm chữ", "JointAcc mới"), [
        Row(f"{NAMES[model]}, {label}", model, method, kind, SEEDS[:2], report) for model, reports in FIXES_REPORT.items()
        for (label, method, kind), report in zip(FIXES, reports, strict=True)]),
    "algorithms": Table("Mức độ lỗi theo thuật toán", ("Nhầm chữ", "JointAcc mới"), [
        Row(f"{NAMES[m]}, {label}, {text}", m, method, kind, seeds, report) for m, label, method, seeds, a, b, c, d in ALGORITHM_RUNS
        for text, kind, report in (("A/B/C", "meaning", (a, b)), ("xáo chữ", "letters", (c, d)))]),
    "signal": Table("Hệ số chiếu ×100 ở lớp cuối khi đổi ký hiệu, và tỷ lệ nhầm chữ", ("Chiếu ký hiệu", "Nhầm chữ"), [
        Row(f"{NAMES[model]}, {label}", model, method, kind, seeds) for model, rows in SIGNAL_ROWS.items() for label, method, kind, seeds in rows]),
    "statements": Table("Bài toán phụ: chọn câu chắc chắn đúng, LoaQ-R", ("Chọn câu lạc", "Chọn câu mới", "Chọn câu lạc 1/2/3"), [
        *block("mistral", "loaq-r",
               ("gốc 16 bit", None, 0.8, 66.3),
               ("A/B/C", "statements", 67.7, 13.1),
               ("kho A-W", "statements-AW", 14.8, 52.9),
               ("kho A-Z", "statements-AZ", 1.1, 65.8, 16.2), seeds=(1277, 1291, 1301)),
        *block("qwen", "loaq-r",
               ("gốc 16 bit", None, 1.5, 71.3),
               ("A/B/C", "statements", 9.1, 55.4),
               ("kho A-W", "statements-AW", 4.3, 65.8),
               ("kho A-Z", "statements-AZ", 4.3, 66.3), seeds=(1277, 1291, 1301))]),
    "reading-loaq": Table("Bài toán phụ: đọc hiểu, LoaQ-R, 357 câu kiểm tra", ("Đọc lạc", "Đọc mới", "Đọc lạc 1/2/3/4"), [
        *block("mistral", "loaq-r",
               ("gốc 16 bit", None, 0.0, 56.8),
               ("A/B/C/D", "reading", 37.7, 24.3),
               ("kho A-V", "reading-AV", 10.1, 38.6),
               ("kho A-Z", "reading-AZ", 0.1, 44.4, 7.8), seeds=(1, 2, 3)),
        *block("qwen", "loaq-r",
               ("gốc 16 bit", None, 0.1, 82.8),
               ("A/B/C/D", "reading", 5.3, 60.4),
               ("kho A-V", "reading-AV", 0.3, 66.8),
               ("kho A-Z", "reading-AZ", 0.1, 68.3), seeds=(1, 2, 3))]),
    "finetuned": Table("ACBQ-R trên Mistral-7B đã fine-tune cho NLI", ("Nhầm chữ",), [
        *block("mistral-nli", "acbq-r",
               ("A/B/C", "meaning", 99.7),
               ("xáo chữ", "letters", 62.0), seeds=SEEDS[:2])]),
    "perplexity": Table("Perplexity trên văn bản web, AutoRound công thức khuyên dùng", ("Web Anh", "Web Việt"), [
        *block("mistral", "best",
               ("gốc 16 bit", None, 9.28, 4.08),
               ("trộn, nhãn cố định", "mixed-fixed", 15.39, 5.77),
               ("trộn, xáo nhãn", "mixed-symbols", 15.35, 5.73)),
        *block("llama", "best",
               ("gốc 16 bit", None, 12.05, 8.89),
               ("câu cặp, nhãn cố định", "fixed", 42.98, 34.18),
               ("câu cặp, xáo nhãn", "symbols", 42.78, 33.41),
               ("trộn, xáo nhãn", "mixed-symbols", 33.98, 25.07))]),
    "languages": Table("Theo ngôn ngữ và quan hệ, câu cặp với ký hiệu mới", ("Anh", "Việt", "Suy ra", "Không rõ", "Mâu thuẫn", "Chọn không rõ"), [
        *block("qwen", "best",
               ("gốc 16 bit", None, 75.5, 58.3, 50.9, 82.2, 29.7, 56.7),
               ("xáo nhãn", "symbols", 69.0, 51.9, 40.7, 86.1, 17.9, 64.6)),
        *block("mistral", "best",
               ("gốc 16 bit", None, 68.9, 54.1, 37.5, 50.2, 39.8),
               ("xáo nhãn", "symbols", 66.0, 53.9, 38.2, 48.8, 43.2)),
        *block("llama", "best",
               ("gốc 16 bit", None, 71.5, 61.9, 67.8, 59.9, 33.9, 45.2),
               ("xáo nhãn", "symbols", 68.4, 58.3, 63.4, 66.8, 26.3, 50.3))]),
}


# ---------- chạy

def calibration_rows(run, tokenizer, folder):
    """Câu mẫu của một lần chạy, đã tách token, lần lượt tiếng Anh rồi tiếng Việt."""
    from . import controls, data
    from .prompts import KINDS, calibration, mixed_calibration
    from .quantization import encode
    kind, seed = run.calibration, run.seed
    tokens = lambda rows: [[encode(tokenizer, text) for text in versions] for versions in rows]
    if kind.startswith("reading"):
        pool = {"reading": None, "reading-AV": controls.POOL_AV, "reading-AZ": controls.POOL_AZ}[kind]
        rows = tokens(controls.reading_letters(data.reading_part(seed, folder), seed, pool))
    elif kind == "web-passages":
        rows = controls.web_passages(tokenizer, data.web_documents(folder), SEEDS.index(seed))
    else:
        premises = data.load_premises(f"cal-{seed}", folder)
        if kind in KINDS:
            rows = tokens(calibration(premises, kind, seed))
        elif kind.startswith("mixed-"):
            rows = tokens(mixed_calibration(premises, data.reading_set(seed, folder), kind.removeprefix("mixed-"), seed))
        elif kind.startswith("statements"):
            pool = {"statements": None, "statements-AW": controls.POOL_AW, "statements-AZ": controls.POOL_AZ}[kind]
            rows = tokens(controls.statement_calibration(premises, seed, pool))
        elif kind == "KPR":
            rows = tokens(controls.chosen_letters(premises, ("KPR",)))
        elif kind == "two-sets":
            rows = tokens(controls.chosen_letters(premises, ("ABC", "KPR")))
        elif kind == "fixed-210":
            rows = tokens(controls.chosen_letters(premises, orders=("210",)))
        elif kind == "eighth":
            rows = tokens(controls.partly_shuffled(premises, seed))
        elif kind == "four-premises":
            rows = tokens(controls.partly_shuffled(premises, seed, 4))
        elif kind == "triple":
            rows = tokens([row for s in (seed, *EXTRA[seed]) for row in calibration(data.load_premises(f"cal-{s}", folder), "meaning", s)])
        elif kind == "half-web":
            half = lambda i: controls.spread(i // 3, len(premises) // 2, len(premises))
            rows = tokens(calibration(premises, "meaning", seed))
            rows = controls.web_windows(tokenizer, data.web_documents(folder), rows, seed, (2 + SEEDS.index(seed)) * len(rows), half)
        else:
            raise ValueError(f"Không có tập câu mẫu {kind!r}")
    return [x for versions in rows for x in versions]


def has_signal(run):
    """Tín hiệu được đo ở bản gốc và mọi bản trả lời câu cặp, trừ các bản AutoRound công thức mặc định."""
    return run.method is None or not (run.method.startswith("default") or run.calibration.startswith(("statements", "reading")))


def measure(model, tokenizer, run, folder, batch, limit, before):
    """Mọi phép đo mà các bảng cần ở lần chạy này, và câu trả lời của từng câu."""
    from . import data, measures
    premises, scores, answers = data.load_premises("test", folder)[:limit], {}, {}
    kind, original, autoround = run.calibration or "", run.method is None, (run.method or "").startswith(("best", "default"))
    if original or kind.startswith("statements"):
        scores["statements"] = measures.statements(model, tokenizer, premises, batch, answers.setdefault("statements", {}))
    if original or kind.startswith("reading"):
        part = "reading_secondary" if original else "reading"
        scores[part] = measures.reading(model, tokenizer, data.reading_part(4, folder)[:limit], batch, answers.setdefault(part, {}))
    if kind.startswith(("statements", "reading")):
        return scores, answers
    scores["pairs"] = measures.pairs(model, tokenizer, premises, batch, original or autoround, answers.setdefault("pairs", {}))
    if original or run.method.startswith("best"):
        scores["reading"] = measures.reading(model, tokenizer, data.reading_test(folder)[:limit], batch, answers.setdefault("reading", {}))
    if has_signal(run):
        scores["signal"] = measures.signal(before, measures.changes(model, tokenizer, premises))
    if original or run.method.startswith("best"):
        if run.model != "qwen" and not (run.method or "best").endswith("bit"):
            scores["perplexity"] = measures.perplexity(model, tokenizer, data.web_documents(folder))
    return scores, answers


def execute(run, path, args):
    """Một lần chạy, trong tiến trình riêng."""
    from . import data, measures
    from .algorithms import quantize_in_place
    from .quantization import load_model, locate, open_tokenizer, pad_id, quantize
    source = args.models[run.model]
    if not source:
        sys.exit(f"Bảng này cần mô hình fine-tune. Tạo bằng finetuning/finetune.py rồi thêm --model {run.model}=<thư mục mô hình>.")
    folder, info = locate(source), {}
    tokenizer, limit, place = open_tokenizer(folder), args.premises, path.with_suffix(".model")
    method, options = METHODS[run.method] if run.method else (None, {})
    if method:
        rows = calibration_rows(run, tokenizer, args.data)[:args.prompts]
        print(f"{len(rows)} câu mẫu, {sum(map(len, rows))} token", flush=True)
    if method == "autoround":  # làm trước khi mở mô hình gốc để GPU còn trống
        shutil.rmtree(place, ignore_errors=True)  # phần dở của một lần chạy bị ngắt
        info = quantize(folder, rows, place, iters=args.iters, **options)
    model = load_model(folder, "cuda")
    before = measures.changes(model, tokenizer, data.load_premises("test", args.data)[:limit]) if has_signal(run) else None
    if method == "autoround":
        del model
        model = load_model(place, "cuda")
    elif method:
        info = quantize_in_place(model, rows, pad_id(tokenizer), method, **options)
    if method:
        info["tokens"] = sum(map(len, rows))
    scores, answers = measure(model, tokenizer, run, args.data, args.batch, limit, before)
    if method == "autoround":
        del model
        shutil.rmtree(place)
    trial = {k: v for k, v in (("premises", limit), ("prompts", args.prompts), ("iters", args.iters)) if v is not None}
    record = {"run": run._asdict(), "model": str(source), "trial": trial, "quantization": info, "scores": scores}
    (path.parent / "answers").mkdir(parents=True, exist_ok=True)
    (path.parent / "answers" / path.name).write_text(json.dumps(answers, ensure_ascii=False) + "\n", encoding="utf8")
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf8")  # ghi sau cùng: có tệp này là đã xong


def runs(table):
    """Mọi lần chạy mà bảng và các con số bên dưới bảng cần."""
    from .facts import FACTS
    in_rows = [Run(r.model, r.method, r.calibration, s) for r in TABLES[table].rows for s in r.seeds]
    return list(dict.fromkeys([*in_rows, *(run for fact in FACTS.get(table, ()) for run in fact.runs)]))


def table_text(table, folder, only=None):
    """Bảng số đo, trong ngoặc là số trong báo cáo. Dòng còn thiếu lần chạy thì ghi rõ thiếu bao nhiêu."""
    from .facts import FACTS
    title, columns, rows, each = TABLES[table]
    rows = [r for r in rows if not only or r.model in only]
    digits = 2 if table == "perplexity" else 1

    def text(x):
        return x if isinstance(x, str) else "; ".join(map(text, x)) if isinstance(x, (tuple, list)) else vn(x, digits)
    lines = []
    for row in rows:
        found = [Saved(folder, Run(row.model, row.method, row.calibration, s)) for s in row.seeds]
        done, cells = [r for r in found if r.path.is_file()], []
        for i, column in enumerate(columns):
            part = COLUMNS[column]
            if table == "reading-loaq" and row.method is None:  # bản gốc trả lời cả hai bộ câu đọc hiểu, bảng này dùng bộ thứ hai
                part = lambda r, part=part: part(SecondReading(r))
            values = [part(r) for r in done]
            got = (values if each and row.method else values[0] if isinstance(values[0], str) else mean(values)) if done else "…"
            report = row.report[i] if i < len(row.report) else None
            cells.append(text(got) + (f" ({text(report)})" if report is not None else ""))
        lines.append((row.label, cells, f"   mới có {len(done)}/{len(found)} tập" if len(done) < len(found) else ""))
    wide = max(len(label) for label, _, _ in lines) + 2
    widths = [max(len(x) for x in (column, *(cells[i] for _, cells, _ in lines))) + 2 for i, column in enumerate(columns)]
    out = [f"\n{title}. Trong ngoặc là số trong báo cáo.", " " * wide + "".join(f"{c:>{w}}" for c, w in zip(columns, widths))]
    out += [f"{label:<{wide}}" + "".join(f"{c:>{w}}" for c, w in zip(cells, widths)) + note for label, cells, note in lines]
    out.append("")
    for fact in FACTS.get(table, ()):
        if only and not {r.model for r in fact.runs} <= set(only):
            continue
        found = [Saved(folder, r) for r in fact.runs]
        done = sum(r.path.is_file() for r in found)
        got = fact.compute(found) if done == len(found) else "…"
        out.append(f"{fact.text}: {got} ({fact.report})" + (f"   mới có {done}/{len(found)} lần chạy" if done < len(found) else ""))
    return "\n".join(out).rstrip()


class SecondReading:
    """Kết quả của bản gốc, lấy bộ 357 câu đọc hiểu của bài toán phụ thay cho bộ 531 câu."""

    def __init__(self, saved):
        self.scores = {"reading": saved.scores["reading_secondary"]}


def show_examples(folder):
    """In hai câu của bảng ví dụ, bản tiếng Việt."""
    from . import data
    from .evaluation import FOUR_FORMATS, PAIR_FORMATS, four_questions, pair_questions
    asked = {"pairs": lambda s: pair_questions(data.load_premises("test", folder), *PAIR_FORMATS[s]), "reading": lambda s: four_questions(data.reading_test(folder), *FOUR_FORMATS[s])}
    for title, (part, symbols, place) in EXAMPLES.items():
        _, right, versions = asked[part](symbols)[place]
        print(f"\n{title}, đáp án {right}:\n{versions[1]}")


def main(args):
    args.models = {**MODELS, **dict(x.split("=", 1) for x in args.model)}
    if unknown := set(args.models) - set(MODELS):
        sys.exit(f"Không có mô hình tên {', '.join(unknown)}. Chỉ có: {', '.join(MODELS)}.")
    if args.premises or args.prompts or args.iters:
        args.output /= "trial"  # kết quả chạy thử để riêng, không lẫn với kết quả thật
    plan = [r for r in runs(args.table) if (not args.only or r.model in args.only) and (not args.seeds or r.seed is None or r.seed in args.seeds)]
    if not plan:
        sys.exit(f"Bảng {args.table} không có lần chạy nào như vậy. Có: {', '.join(dict.fromkeys(r.model for r in runs(args.table)))}.")
    if args.run_one:
        run = next(r for r in runs(args.table) if name(r) == args.run_one)
        return execute(run, args.output / f"{args.run_one}.json", args)
    left = [r for r in plan if not (args.output / f"{name(r)}.json").is_file()]
    print(f"Bảng {args.table}: {len(plan)} lần chạy, đã xong {len(plan) - len(left)}.")
    if args.list:
        print(*(f"  {'còn ' if r in left else 'xong'}  {name(r)}" for r in plan), sep="\n")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for i, run in enumerate(left, 1):
            print(f"\n[{i}/{len(left)}] {name(run)}", flush=True)
            subprocess.run([sys.executable, "-m", "label_shuffle", *sys.argv[1:], "--run-one", name(run)], check=True)
        if args.table == "examples":
            show_examples(args.data)
    print(table_text(args.table, args.output, args.only))
    if args.output.name == "trial":
        print("\nĐây là kết quả chạy thử, chỉ để kiểm tra lệnh, không so được với báo cáo.")
