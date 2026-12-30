"""Vẽ biểu đồ kết quả từ các bảng trong results/tables.

    python figures/plot_results.py

Chỉ cần Python 3.10 trở lên, không cần cài thêm thư viện. Mỗi biểu đồ là một tệp SVG nằm cạnh tệp này.
Mọi con số đều đọc từ bảng gốc, không gõ tay. Thiếu bảng của thí nghiệm nào thì chương trình báo và bỏ mô hình đó.
"""
import csv
import sys
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "results" / "tables"

# Xám là bản gốc, cam là nhãn cố định, xanh là xáo nhãn.
ORIGINAL, FIXED, SHUFFLED = "#5B6573", "#D9580F", "#1F6FD0"
INK, MUTED, GRID, AXIS = "#16232A", "#5B6573", "#E3E8EA", "#9AA5AB"
FONT = "Segoe UI, Roboto, Helvetica, Arial, sans-serif"

# Tên mô hình, thí nghiệm có đủ bảng của mô hình đó, điều kiện lọc hàng 2 bit
MODELS = [
    ("Qwen3-4B", "14_mixed_calibration", {"bits": ("2", "16")}),
    ("Mistral-7B", "15_mixed_mistral", {}),
    ("Llama-SEA-LION-8B", "16_llama", {}),
]
NEW_PAIR, NEW_FOUR = ("XYZ", "123"), ("WXYZ", "1234")


# ---------- đọc bảng

def average(package, table, column, calibration, symbols, where=None):
    """Trung bình trên mọi bộ câu mẫu và mọi bộ ký hiệu đã chọn. Không có lượt nào thì trả về None."""
    with open(TABLES / package / f"{table}.csv", encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["calibration"] == calibration and r["symbols"] in symbols
                and all(r[k] in v for k, v in (where or {}).items())]
    return mean(float(r[column]) for r in rows) if rows else None


def available():
    found = [m for m in MODELS if (TABLES / m[1]).is_dir()]
    for name, package, _ in MODELS:
        if not (TABLES / package).is_dir():
            print(f"Chưa có bảng {package} nên bỏ {name}")
    return found


# ---------- vẽ

def number(x):
    return f"{x:.1f}".replace(".", ",")


class Picture:
    def __init__(self, width, height, title, note):
        self.width, self.height, self.title, self.note = width, height, title, note
        self.parts = []
        self.text(28, 38, title, 20, INK, bold=True)
        self.text(28, 62, note, 14, MUTED)

    def text(self, x, y, s, size=13, color=INK, anchor="start", bold=False, halo=False):
        """halo: viền trắng quanh chữ, để đường kẻ phía sau không cắt ngang con số."""
        weight = ' font-weight="600"' if bold else ""
        weight += ' stroke="#FFFFFF" stroke-width="4" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{weight}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>')

    def bar(self, x, y, width, height, color, tip):
        """Cột đứng trên trục, bo tròn hai góc trên."""
        r = min(4.0, height, width / 2)
        path = (f"M{x:.1f},{y + height:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                f"H{x + width - r:.1f} Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f} V{y + height:.1f} Z")
        self.parts.append(f'<path d="{path}" fill="{color}"><title>{escape(tip)}</title></path>')

    def legend(self, y, items):
        x = 28.0
        for name, color, dashed in items:
            if dashed:
                self.line(x, y - 5, x + 22, y - 5, color, 2, "5 4")
                x += 29
            else:
                self.parts.append(f'<rect x="{x:.1f}" y="{y - 11}" width="13" height="13" rx="3" fill="{color}"/>')
                x += 20
            self.text(x, y, name, 14)
            x += 7.6 * len(name) + 26

    def panel(self, x, y, width, height, title, groups, series, line=None):
        """groups: tên các nhóm cột. series: [(tên, màu, [giá trị từng nhóm])]. line: mức của bản gốc."""
        self.text(x, y - 32, title, 15, INK, bold=True)
        left, right, bottom = x + 34, x + width, y + height
        level = lambda v: bottom - v / 100 * height
        for v in (0, 25, 50, 75, 100):
            self.line(left, level(v), right, level(v), AXIS if v == 0 else GRID)
            self.text(left - 7, level(v) + 4, str(v), 12, MUTED, "end")
        if line is not None:
            self.line(left, level(line), right, level(line), ORIGINAL, 2, "5 4")
            self.text(right, level(line) - 7, number(line), 12.5, INK, "end", bold=True, halo=True)
        step = (right - left) / len(groups)
        wide = min(38.0, (step - 26) / len(series) - 2)
        for i, group in enumerate(groups):
            middle = left + step * (i + 0.5)
            start = middle - (len(series) * (wide + 2) - 2) / 2
            for j, (name, color, values) in enumerate(series):
                v, bx = values[i], start + j * (wide + 2)
                if v is None:
                    self.text(bx + wide / 2, bottom - 6, "–", 13, MUTED, "middle")
                    continue
                self.bar(bx, level(v), wide, bottom - level(v), color, f"{group}, {name}: {number(v)}%")
                self.text(bx + wide / 2, level(v) - 6, number(v), 12.5, INK, "middle", halo=True)
            self.text(middle, bottom + 19, group, 13, INK, "middle")

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" '
                f'font-family="{FONT}" role="img" aria-label="{escape(self.title, {chr(34): "&quot;"})}">')
        body = [head, f"<desc>{escape(self.note)}</desc>", f'<rect width="{self.width}" height="{self.height}" rx="10" fill="#FFFFFF"/>', *self.parts, "</svg>"]
        (HERE / name).write_text("\n".join(body) + "\n", encoding="utf8", newline="\n")
        print("Đã vẽ", name)


BARS = [("Bản gốc 16 bit", ORIGINAL, False), ("2 bit, nhãn cố định", FIXED, False), ("2 bit, xáo nhãn", SHUFFLED, False)]
THREE = [("Bản gốc 16 bit", ORIGINAL, "BF16"), ("2 bit, nhãn cố định", FIXED, "K012"), ("2 bit, xáo nhãn", SHUFFLED, "WIDE")]


def three_bars(models, table, column, symbols):
    return [(name, color, [average(p, table, column, arm, symbols, w) for _, p, w in models]) for name, color, arm in THREE]


def draw_new_symbols(models):
    names = [m[0] for m in models]
    p = Picture(1000, 450, "Đề dùng ký hiệu không có trong câu mẫu nào", "Câu cặp Anh–Việt, đề dùng X/Y/Z và 1/2/3. AutoRound, công thức khuyên dùng. Trung bình ba bộ câu mẫu, đơn vị %.")
    p.legend(94, BARS)
    p.panel(28, 164, 450, 240, "Trả lời bằng chữ không có trong đề", names, three_bars(models, "nli", "wrong", NEW_PAIR))
    p.panel(522, 164, 450, 240, "JointAcc: đúng ở cả hai thứ tiếng", names, three_bars(models, "nli", "free", NEW_PAIR))
    p.save("01_new_symbols.svg")


def draw_answer_d(models):
    names = [m[0] for m in models]
    p = Picture(1000, 450, "Câu bốn đáp án A/B/C/D bình thường: bản nén có chọn D không?", "Đọc hiểu Belebele, D là đáp án đúng ở 25% số câu. Câu mẫu chỉ có câu cặp ba đáp án. Trung bình ba bộ câu mẫu, đơn vị %.")
    p.legend(94, BARS)
    p.panel(28, 164, 450, 240, "Số câu chọn D", names, three_bars(models, "four", "chosen4", ("ABCD",)))
    p.panel(522, 164, 450, 240, "Trả lời đúng khi D là đáp án", names, three_bars(models, "four", "right4", ("ABCD",)))
    p.save("02_answer_d.svg")


def draw_mixed(models):
    p = Picture(1000, 130 + 284 * len(models), "Trộn thêm câu đọc hiểu vào câu mẫu", "JointAcc ở câu đọc hiểu, bản 2 bit, trung bình ba bộ câu mẫu, đơn vị %. Dấu – là không chạy.")
    p.legend(94, [("Bản gốc 16 bit", ORIGINAL, True), ("Nhãn cố định", FIXED, False), ("Xáo nhãn", SHUFFLED, False)])
    for i, (name, package, where) in enumerate(models):
        for j, (title, symbols) in enumerate((("đề dùng A/B/C/D", ("ABCD",)), ("đề dùng W/X/Y/Z và 1/2/3/4", NEW_FOUR))):
            get = lambda arm: average(package, "four", "free", arm, symbols, where)
            series = [("nhãn cố định", FIXED, [get("K012"), get("MIXFIX")]), ("xáo nhãn", SHUFFLED, [get("WIDE"), get("MIX")])]
            p.panel(28 + 494 * j, 164 + 284 * i, 450, 180, f"{name}, {title}", ["768 câu cặp", "552 câu cặp + 216 câu đọc hiểu"], series, line=get("BF16"))
    p.save("03_mixed_calibration.svg")


def draw_bits():
    get = lambda column, arm, bits: average("14_mixed_calibration", "nli", column, arm, NEW_PAIR, {"bits": (bits,)})
    p = Picture(1000, 450, "Nén càng ít thì lỗi càng nhẹ", "Qwen3-4B, câu cặp, đề dùng X/Y/Z và 1/2/3. Bản 4 bit mới có một bộ câu mẫu, các bản khác ba bộ. Đơn vị %. Dấu – là không chạy.")
    p.legend(94, [("Bản gốc 16 bit", ORIGINAL, True), ("Nhãn cố định", FIXED, False), ("Xáo nhãn", SHUFFLED, False)])
    bits = ("2", "3", "4")
    for j, (title, column) in enumerate((("Trả lời bằng chữ không có trong đề", "wrong"), ("JointAcc: đúng ở cả hai thứ tiếng", "free"))):
        series = [("nhãn cố định", FIXED, [get(column, "K012", b) for b in bits]), ("xáo nhãn", SHUFFLED, [get(column, "WIDE", b) for b in bits])]
        p.panel(28 + 494 * j, 164, 450, 240, title, [f"{b} bit" for b in bits], series, line=get(column, "BF16", "16") if column == "free" else None)
    p.save("04_bits.svg")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    models = available()
    draw_new_symbols(models)
    draw_answer_d(models)
    draw_mixed(models)
    draw_bits()
