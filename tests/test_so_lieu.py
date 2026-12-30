"""Đối chiếu số trên slide và trong tài liệu với bảng gốc.

    python -m unittest discover tests

Lớp Slide đọc tệp slide/Slide-xao-nhan.tex, tính lại từng con số từ ket_qua/bang rồi so theo đúng thứ tự trên trang.
Lớp Numbers làm như vậy với các bảng trong ket_qua/README.md, ket_qua/W2G.md, ket_qua/W2Q.md, ket_qua/W2R.md và các mức
tăng, giảm viết trong câu, kèm khoảng tin cậy 95%. Gõ nhầm một chữ số là kiểm thử báo lỗi. Lớp Links kiểm mọi liên kết giữa các tệp.
Ngưỡng và dự đoán ghi trước thì không tính lại được từ bảng, xem PROTOCOL.md của từng gói.
Tệp hoặc bảng nào chưa có trong kho thì phần đó được bỏ qua và ghi rõ lý do.
"""
import csv
import re
import unittest
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "ket_qua" / "bang"
T_95 = {3: 4.302653, 4: 3.182446, 6: 2.570582}  # phân phối t, hai phía 95%, theo số bộ câu mẫu

PAIR, FOUR = ("ABC",), ("ABCD",)                       # ký hiệu quen
NEW_PAIR, NEW_FOUR = ("XYZ", "123"), ("WXYZ", "1234")  # ký hiệu không có trong câu mẫu

# Gói có đủ bảng 2 bit của từng mô hình, và điều kiện để lấy đúng các hàng 2 bit
QWEN = ("W2P", {"bits": ("2", "16")})
MISTRAL = ("W2Q", {})
LLAMA = ("W2R", {})  # không có trên slide
MODELS = (("Qwen3-4B", QWEN), ("Mistral-7B", MISTRAL), ("Llama-SEA-LION-8B", LLAMA))
PUBLIC = ("pubqwen", "pubmistral")  # tên hai mô hình công khai trong bảng của các gói cũ


# ---------- đọc bảng và tính lại

def table(package, name):
    path = TABLES / package / f"{name}.csv"
    if not path.exists():
        raise unittest.SkipTest(f"chưa có {path.relative_to(ROOT).as_posix()}")
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, **where):
    """Các hàng có mọi cột đúng như đã nêu."""
    found = [r for r in rows if all(r[k] in v if isinstance(v, tuple) else r[k] == v for k, v in where.items())]
    if not found:
        raise AssertionError(f"bảng gốc không có hàng {where}")
    return found


def average(source, name, column, calibration, symbols, **where):
    """Trung bình trên các bộ câu mẫu và các bộ ký hiệu đã chọn."""
    package, base = source
    return mean(float(r[column]) for r in pick(table(package, name), calibration=calibration, symbols=symbols, **{**base, **where}))


def each_set(source, name, column, calibration, symbols, **where):
    """Như trên nhưng để riêng từng bộ câu mẫu, theo thứ tự số hiệu bộ."""
    package, base = source
    rows = pick(table(package, name), calibration=calibration, symbols=symbols, **{**base, **where})
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows})]


def four_measures(source, arm):
    """JointAcc của bốn loại đề: câu cặp A/B/C, câu cặp ký hiệu mới, đọc hiểu A/B/C/D, đọc hiểu ký hiệu mới."""
    return [average(source, name, "free", arm, symbols) for name, symbols in (("nli", PAIR), ("nli", NEW_PAIR), ("four", FOUR), ("four", NEW_FOUR))]


def text_loss(source, language, calibration):
    """Độ rối trên văn bản web, trung bình ba bộ câu mẫu."""
    return mean(float(r["perplexity"]) for r in pick(table(source[0], "text"), calibration=calibration, language=language))


def original(column, model, task="nli", symbols=NEW_PAIR):
    """Gói W2G, bản gốc 16 bit."""
    return mean(float(r[column]) for r in pick(table("W2G", "runs"), family=model, bits="16", task=task, symbols=symbols))


def cause(column, model, calibration, task="nli", method="LoaQ-R", symbols=NEW_PAIR, seeds=None):
    """Gói W2G, bản 2 bit, để riêng từng bộ câu mẫu."""
    rows = pick(table("W2G", "runs"), family=model, bits="2", method=method, calibration=f"{task}-{calibration}", task=task, symbols=symbols)
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows}) if seeds is None or s in seeds]


def remedy(model, calibration, method="LoaQ-R", column="wrong"):
    """Gói W2I: so xáo nhãn với các cách sửa khác."""
    return mean(float(r[column]) for r in pick(table("W2I", "runs"), model=model, method=method, calibration=calibration, symbols=NEW_PAIR))


KPR_SETS = ("1009", "1031", "1201")  # ba bộ câu mẫu của phép thử K/P/R
REMEDIES = (("A/B/C cố định", "CYC"), ("Gấp ba số câu mẫu", "X3"), ("Tăng damping 10 lần", "DAMP10"), ("Tăng damping 100 lần", "DAMP100"),
            ("Thay nửa số câu bằng văn bản web", "TEXT"), ("Chữ lạ nhưng cố định, K/P/R", "KPR"), ("Xáo chữ ở 1/8 số câu", "MIX16"), ("Xáo chữ ở mọi câu", "MULTI"))


def existing_methods():
    """So với các cách nén hiện có, hai mô hình của nhóm: [Qwen, Mistral] cho từng cách."""
    first, meaning, web, both = table("W2B", "recovery"), table("W2D", "cells"), table("W2E", "cells"), ("qwen", "mistral")
    six = lambda arm, column: [float(pick(meaning, family=m, arm=arm)[0][column]) for m in both]
    return {
        "Gốc 16 bit": six("LoaQ-R", "six_BF16"),
        "Văn bản web C4, thuật toán tốt nhất": [max(float(r["joint6"]) for r in pick(web, family=m, calibration="TEXT")) for m in both],
        "ACBQ-R": [float(pick(first, family=m, arm="ACBQ-R")[0]["joint6"]) for m in both],
        "GPTQ, lưới tốt nhất": [max(float(pick(first, family=m, arm="GPTQ-clip")[0]["joint6"]), float(pick(meaning, family=m, arm="GPTQ")[0]["six_K012"])) for m in both],
        "LoaQ-R": six("LoaQ-R", "six_K012"), "GPTAQ-R": six("GPTAQ-R", "six_K012"),
        "GPTAQ-R, xáo thứ tự nghĩa": six("GPTAQ-R", "six_CYC"), "LoaQ-R, xáo thứ tự nghĩa": six("LoaQ-R", "six_CYC")}


# ---------- cách viết số trong tài liệu

def vn(x, digits=1, sign=False):
    """Dấu phẩy thập phân, dấu trừ thật."""
    s = f"{x:.{digits}f}"
    s = s[1:] if float(s) == 0 and s.startswith("-") else s
    return ("+" if sign and not s.startswith("-") else "") + s.replace(".", ",").replace("-", "−")


def interval(new, old):
    """Mức đổi trên cùng các bộ câu mẫu, kèm khoảng tin cậy 95%: +27,3 [+19,9; +34,7]."""
    d = [a - b for a, b in zip(new, old, strict=True)]
    m, h = mean(d), T_95[len(d)] * stdev(d) / len(d) ** 0.5
    return f"{vn(m, sign=True)} [{vn(m - h, sign=True)}; {vn(m + h, sign=True)}]"


def change(source, name, column, new, old, symbols):
    return interval(each_set(source, name, column, new, symbols), each_set(source, name, column, old, symbols))


def cells(line):
    """Các ô của một hàng bảng Markdown, bỏ chữ đậm và dấu %."""
    return [c.strip().replace("*", "").rstrip("%").strip() for c in line.strip().strip("|").split("|")]


# ---------- slide

class Slide(unittest.TestCase):
    """Con số trên các trang kết quả của slide phải đúng bảng gốc, đúng thứ tự trên trang."""

    @classmethod
    def setUpClass(cls):
        source = (ROOT / "slide" / "Slide-xao-nhan.tex").read_text(encoding="utf8")
        cls.frames = re.findall(r"\\begin\{frame\}(.*?)\\end\{frame\}", source, re.S)

    def page(self, key):
        """Phần thân của trang có tiêu đề hoặc nhãn chứa key."""
        found = [f.split("\n", 1) for f in self.frames if key in f.split("\n", 1)[0]]
        self.assertEqual(len(found), 1, f"slide phải có đúng một trang “{key}”")
        return found[0][1]

    def same(self, page, shown, values):
        shown, values = [float(x.replace(",", ".")) for x in shown], [float(f"{v:.1f}") for v in values]
        self.assertEqual(shown, values, f"{page}: slide ghi {shown}, bảng gốc cho {values}")

    def percents(self, page):
        return re.findall(r"(\d+(?:,\d+)?)\\%", page)

    def decimals(self, page):
        """Các số đứng một mình trong ngoặc nhọn, như {84,1}, ở phần hình của trang."""
        return re.findall(r"\{(\d+,\d)\}", page.split("\\end{tikzpicture}")[0])

    def rows(self, page):
        """Các hàng của bảng LaTeX, bỏ mọi lệnh định dạng."""
        plain = re.sub(r"\\(?:textcolor|cellcolor|rowcolor)\{[^{}]*\}|\\[a-z]+|[{}]", "", page)
        return [[c.strip() for c in row.split("&")] for row in plain.split("\\\\")]

    def says(self, page, *parts):
        """Các đoạn này phải có trong lời trên trang, sau khi bỏ lệnh định dạng."""
        plain = re.sub(r"\s+", " ", re.sub(r"\\[a-z]+|[{}]", "", page))
        for part in parts:
            self.assertIn(part, plain, f"slide không có “{part}”")

    def table_numbers(self, page):
        """Mọi ô là số trong bảng LaTeX, theo thứ tự đọc."""
        return [c for row in self.rows(page) for c in row if re.fullmatch(r"\d+,\d", c)]

    def test_page_6(self):
        """Vì sao phải xáo: đổi chữ trong câu mẫu thì chữ viết nhầm đổi theo."""
        self.same("Trang 6", self.percents(self.page("vì sao phải xáo")),
                  [mean(cause("wrong", "pubmistral", "CYC", seeds=KPR_SETS)), mean(cause("own", "pubmistral", "KPR"))])

    def recommended(self, model, column, symbols=NEW_PAIR):
        """AutoRound với công thức khuyên dùng, đủ ba bộ câu mẫu (bảng của gói W2N). Bản gốc, nhãn cố định, xáo nhãn."""
        return [average(("W2N", {}), "nli", column, arm, symbols, model=model) for arm in ("BF16", "K012@best", "WIDE@best")]

    def test_page_14(self):
        """Kết quả 1: tỷ lệ nhầm chữ về 0."""
        self.same("Trang 14", self.percents(self.page("Kết quả 1.")),
                  [x for m in PUBLIC for x in self.recommended(m, "wrong")[1:] + self.recommended(m, "free")])

    def test_page_15(self):
        """Kết quả 2: chọn đúng khi D là đáp án."""
        self.same("Trang 15", self.percents(self.page("Kết quả 2.")),
                  [average(("W2N", {}), "four", "right4", arm, FOUR, model=m) for m in PUBLIC for arm in ("BF16", "K012@best", "WIDE@best")])

    def test_page_16(self):
        """Kết quả 3: trộn thêm câu đọc hiểu. Bản slide sau có thêm một dòng về Mistral-7B."""
        page = self.page("Kết quả 3.")
        values = [average(QWEN, "four", "free", arm, s) for arm in ("BF16", "WIDE", "MIXFIX", "MIX") for s in (FOUR, NEW_FOUR)]
        if "Mistral-7B" in page:
            values += [average(MISTRAL, "four", "free", arm, NEW_FOUR) for arm in ("MIXFIX", "MIX")]
        self.same("Trang 16", self.percents(page), values)

    def test_page_17(self):
        """Kết quả 4: thêm câu mẫu không hết lỗi."""
        self.same("Trang 17", self.percents(self.page("Kết quả 4.")), [remedy("pubmistral", arm) for arm in ("CYC", "X3", "MULTI")])

    def test_page_d2(self):
        """Câu bốn đáp án: bản nén bỏ quên D, xáo nhãn lấy lại."""
        self.same("D2", self.table_numbers(self.page("label=d2]")),
                  [average(("W2N", {}), "four", column, arm, symbols, model=m) for m in PUBLIC for arm in ("BF16", "K012@best", "WIDE@best")
                   for column, symbols in (("chosen4", FOUR), ("right4", FOUR), ("right_abc", FOUR), ("free", FOUR), ("free", NEW_FOUR))])

    def test_page_d3(self):
        """Hai bài phụ: chữ cố định, kho cũ, kho A–Z, bản gốc."""
        values = []
        for task, m, symbols in (("mc", "pubmistral", NEW_PAIR), ("bele", "pubmistral", NEW_FOUR), ("bele", "pubqwen", NEW_FOUR), ("mc", "pubqwen", NEW_PAIR)):
            for column, arms in (("stray", ("CYC", "MULTI", "MULTI26")), ("free", ("CYC", "MULTI", "MULTI26", "BF16"))):
                values += [average(("W2O", {}), "runs", column, arm, symbols, model=m, task=task) for arm in arms]
        page = self.page("label=d3]")
        self.same("D3", self.table_numbers(page), values)
        stray = [average(("W2O", {}), "runs", "stray", arm, (letters,), model="pubmistral", task=task) for arm in ("MULTI", "MULTI26") for task, letters in (("mc", "XYZ"), ("bele", "WXYZ"))]
        self.same("D3, lời", self.percents(page), stray)  # riêng các chữ không có trong kho cũ

    def test_page_d5(self):
        """Mức độ lỗi theo thuật toán nén."""
        official = [mean(float(r["wrong"]) for r in pick(table("W2J", "runs"), model=m, calibration="CYC", symbols=NEW_PAIR)) for m in PUBLIC]
        page, method = self.page("label=d5]"), existing_methods()
        self.says(page, ", ".join(f"{vn(old)} {vn(new)} trên {name} của nhóm" for name, old, new in zip(("Qwen", "Mistral"), method["GPTAQ-R"], method["GPTAQ-R, xáo thứ tự nghĩa"])))
        self.same("D5, lời", self.percents(page), [self.recommended(m, "wrong")[1] for m in PUBLIC])
        self.same("D5", self.decimals(page), [
            *official, *(mean(cause("wrong", m, "CYC")) for m in PUBLIC),
            mean(cause("wrong", "pubqwen", "CYC", method="GPTQ")), remedy("pubmistral", "CYC", "GPTQ"), remedy("pubqwen", "CYC", "ACBQ-R"),
            mean(cause("wrong", "pubqwen", "CYC", method="GPTAQ-R")), remedy("pubmistral", "CYC", "GPTAQ-R")])

    def test_page_d11(self):
        """Nén 3 và 4 bit."""
        rows = self.rows(self.page("label=d11]"))
        for label, arm, bits in (("Bản gốc 16 bit", "BF16", "16"), ("4 bit, chữ cố định", "K012", "4"), ("3 bit, chữ cố định", "K012", "3"), ("3 bit, xáo nhãn", "WIDE", "3"),
                                 ("2 bit, chữ cố định", "K012", "2"), ("2 bit, xáo nhãn", "WIDE", "2")):
            source = ("W2P", {"bits": bits})
            self.same(f"D11, {label}", next(r for r in rows if r[0] == label)[2:],
                      [average(source, "nli", "wrong", arm, NEW_PAIR), average(source, "nli", "free", arm, NEW_PAIR), average(source, "nli", "free", arm, PAIR),
                       average(source, "four", "free", arm, NEW_FOUR), average(source, "four", "free", arm, FOUR)])

    def test_page_d12(self):
        """Hỏi A, B, C, D bình thường: mỗi chữ được chọn bao nhiêu lần, bản gốc và bản 2 bit."""
        page = self.page("label=d12]")
        self.same("D12", [x for bars in re.findall(r"\d/[ABCD]/([\d.]+)/([\d.]+)", page) for x in bars],
                  [average(("W2N", {}), "four", f"chosen{i}", arm, FOUR, model=m) for m in PUBLIC for i in (1, 2, 3, 4) for arm in ("BF16", "K012@best")])
        self.says(page, vn(average(("W2N", {}), "four", "chosen4", "K012@best", FOUR, model="pubmistral"), 2))

    def test_page_d15(self):
        """Kết quả chính, gồm cả lúc đề vẫn dùng A/B/C."""
        page = self.page("label=d15]")
        self.same("D15", self.decimals(page), [x for m in PUBLIC for s in (NEW_PAIR, PAIR) for x in self.recommended(m, "free", s)])
        for m in PUBLIC:
            gain = change(("W2N", {"model": m}), "nli", "free", "WIDE@best", "K012@best", PAIR)
            self.says(page, gain.replace("+", "").replace(" [", " điểm ["))

    def test_page_d16(self):
        """Bảng đầy đủ của trang 16. Bản slide sau có thêm bốn cột của Mistral-7B."""
        page = self.page("label=d16]")
        models = (QWEN, MISTRAL) if "Mistral-7B" in page.split("\\midrule")[0] else (QWEN,)
        self.same("D16", self.table_numbers(page), [x for arm in ("BF16", "K012", "WIDE", "MIXFIX", "MIX") for source in models for x in four_measures(source, arm)])
        if len(models) == 2:
            lost = [average(source, "four", "free", "MIXFIX", FOUR) - average(source, "four", "free", "MIX", FOUR) for source in models]
            self.says(page, f"kém {vn(lost[0])} điểm (Qwen3-4B) và {vn(lost[1])} điểm (Mistral-7B)")

    def test_page_d17(self):
        """Hai thuật toán, ba bài: vị trí từng chấm trên hình. Bản gốc ở bài chính lấy số đo lại ở gói W2J."""
        shown = [x for row in re.findall(r"/\{(?:Qwen3-4B|Mistral-7B)\}" + r"/([\d.]+)" * 5 + "/", self.page("label=d17]")) for x in row]
        values = []
        for name, where in (("W2J", {"symbols": NEW_PAIR}), ("nli", {}), ("mc", {}), ("W2H", {"task": "bele", "symbols": NEW_FOUR})):
            for m in PUBLIC:
                if name.startswith("W2"):
                    fixed, mixed = ("CYC", "MULTI") if name == "W2J" else ("bele-CYC", "bele-MULTI")
                    get = lambda arm, c: mean(float(r[c]) for r in pick(table(name, "runs"), model=m, calibration=arm, **where))
                    values += [get(fixed, "wrong"), get(mixed, "wrong"), get(fixed, "free"), get(mixed, "free"), get("BF16", "free")]
                else:
                    again = mean(float(r["free"]) for r in pick(table("W2J", "runs"), model=m, calibration="BF16", symbols=NEW_PAIR))
                    values += [mean(cause(c, m, arm, task=name)) for c in ("wrong", "free") for arm in ("CYC", "MULTI")] + [again if name == "nli" else original("free", m, name)]
        self.same("D17", shown, values)

    def test_page_d18(self):
        """Các cách sửa khác."""
        self.same("D18", self.decimals(self.page("label=d18]")), [remedy(m, arm) for _, arm in REMEDIES for m in PUBLIC])

    def test_page_d19(self):
        """So với cách nén mạnh nhất hiện có."""
        page, method = self.page("label=d19]"), existing_methods()
        self.same("D19", self.decimals(page), [x for pair in method.values() for x in pair])
        both = list(zip(("Qwen", "Mistral"), method["Gốc 16 bit"], method["GPTAQ-R"], method["LoaQ-R, xáo thứ tự nghĩa"]))
        self.says(page, "Khoảng cách tới bản gốc: " + ", ".join(f"{vn(full - old)} còn {vn(full - new)} điểm ({name})" for name, full, old, new in both))
        title = next(f for f in self.frames if "label=d19]" in f.split("\n", 1)[0]).split("\n", 1)[0]
        # Tiêu đề lấy hiệu của hai số đã làm tròn trên trang: 70,9 − 67,0 = 3,9. Tính từ số chưa làm tròn thì được 3,8.
        self.says(title, "đúng thêm " + " và ".join(vn(round(new, 1) - round(old, 1)) for _, _, old, new in both) + " điểm")


# ---------- tài liệu

class Numbers(unittest.TestCase):
    def text(self, name):
        if not (ROOT / name).exists():
            self.skipTest(f"chưa có {name}")
        return (ROOT / name).read_text(encoding="utf8")

    def page(self, name):
        """Các hàng bảng của một tệp Markdown."""
        return [cells(x) for x in self.text(name).splitlines() if x.startswith("|")]

    def check(self, rows, label, values, digits=1):
        """Phải có đúng một hàng mở đầu bằng label, và các số sau nhãn đúng như values."""
        want = [v if isinstance(v, str) else vn(v, digits) for v in values]
        found = [r[len(label):] for r in rows if r[:len(label)] == list(label) and len(r) == len(label) + len(want)]
        with self.subTest(label=label):
            self.assertIn(want, found, f"{label}: tài liệu ghi {found}, bảng gốc cho {want}")

    def says(self, text, *parts):
        """Các đoạn này phải có nguyên văn trong tài liệu."""
        for part in parts:
            with self.subTest(part=part):
                self.assertIn(part, text.replace("*", ""), f"tài liệu không có “{part}”")

    ARMS = (("Gốc 16 bit", "BF16"), ("2 bit, câu mẫu A/B/C", "K012"), ("2 bit, xáo nhãn", "WIDE"))
    MIXED = (("Bản gốc 16 bit, chưa nén", "BF16"), ("Câu cặp, chữ cố định", "K012"), ("Câu cặp, xáo nhãn", "WIDE"),
             ("Trộn hai loại, chữ cố định", "MIXFIX"), ("Trộn hai loại, xáo nhãn", "MIX"))

    def test_recommended_recipe(self):
        """ket_qua/README.md, mục 1: viết nhầm chữ và JointAcc với ký hiệu mới, JointAcc với A/B/C."""
        rows = self.page("ket_qua/README.md")
        for name, source in MODELS:
            for label, arm in self.ARMS:
                self.check(rows, (name, label), [average(source, "nli", "wrong", arm, NEW_PAIR), average(source, "nli", "free", arm, NEW_PAIR), average(source, "nli", "free", arm, PAIR)])

    def test_answer_d(self):
        """Mục 2: câu bốn đáp án A/B/C/D bình thường."""
        rows = self.page("ket_qua/README.md")
        for name, source in MODELS:
            for label, arm in self.ARMS:
                self.check(rows, (name, label), [average(source, "four", c, arm, FOUR) for c in ("chosen4", "right4", "free")])

    def test_mistral_chose_d_twice(self):
        """Kiểm số lần chọn D trước khi làm tròn tỷ lệ hiển thị trong bảng."""
        rows = pick(table("W2N", "four"), model="pubmistral", calibration="K012@best", symbols="ABCD")
        self.assertCountEqual([r["seed"] for r in rows], ["1009", "1031", "1201"])
        # Mỗi câu Belebele có hai vị trí đáp án đúng và hai bản Anh, Việt.
        answers_per_set = 531 * 2 * 2
        count = sum(round(float(r["chosen4"]) * answers_per_set / 100) for r in rows)
        self.assertEqual(count, 2)
        self.says(self.text("ket_qua/README.md"), f"chọn {count} lần (Mistral-7B)")

    def test_llama_chose_d_four_times(self):
        """Như trên, cho mô hình thứ ba."""
        rows = pick(table("W2R", "four"), calibration="K012", symbols="ABCD")
        self.assertCountEqual([r["seed"] for r in rows], ["1009", "1031", "1201"])
        self.assertEqual(sum(round(float(r["chosen4"]) * 531 * 2 * 2 / 100) for r in rows), 4)
        self.says(self.text("ket_qua/README.md"), "chọn 4 lần (Llama-SEA-LION-8B)")

    def test_mixed(self):
        """Mục 3: trộn hai loại câu mẫu."""
        rows = self.page("ket_qua/README.md")
        for label, arm in self.MIXED:
            self.check(rows, (label,), four_measures(QWEN, arm))
            for name, source in MODELS[1:]:
                if (source, arm) != (LLAMA, "MIXFIX"):  # lượt này không chạy trên Llama
                    self.check(rows, (name, label), four_measures(source, arm))

    def test_bits(self):
        """Mục 3: nén 2, 3 và 4 bit."""
        rows = self.page("ket_qua/README.md")
        for label, sets, arm, bits in (("Bản gốc 16 bit", "", "BF16", "16"), ("4 bit, chữ cố định", "1", "K012", "4"), ("3 bit, chữ cố định", "3", "K012", "3"),
                                       ("3 bit, xáo nhãn", "3", "WIDE", "3"), ("2 bit, chữ cố định", "3", "K012", "2"), ("2 bit, xáo nhãn", "3", "WIDE", "2")):
            source = ("W2P", {"bits": bits})
            self.check(rows, (label, sets), [average(source, "nli", "wrong", arm, NEW_PAIR), average(source, "nli", "free", arm, NEW_PAIR),
                                             average(source, "nli", "free", arm, PAIR), average(source, "four", "free", arm, FOUR)])

    def test_other_remedies(self):
        """Mục 4: các cách sửa khác, LoaQ-R trên hai mô hình công khai."""
        rows = self.page("ket_qua/README.md")
        for label, arm in REMEDIES:
            verdict = [r[3] for r in rows if r[:1] == [label] and len(r) == 4]
            self.check(rows, (label,), [remedy(m, arm) for m in PUBLIC] + verdict)

    def test_existing_methods(self):
        """Mục 5: so với các cách nén hiện có, hai mô hình của nhóm."""
        rows = self.page("ket_qua/README.md")
        for label, values in existing_methods().items():
            self.check(rows, (label,), values)

    def test_side_tasks(self):
        """Mục 6: hai bài phụ, chữ cố định → kho cũ → kho A–Z."""
        rows, runs = self.page("ket_qua/README.md"), table("W2O", "runs")
        for title, task, symbols in (("Chọn câu chắc chắn đúng", "mc", NEW_PAIR), ("Đọc hiểu Belebele", "bele", NEW_FOUR)):
            for name, model in (("Mistral-7B", "pubmistral"), ("Qwen3-4B", "pubqwen")):
                get = lambda arm, column: mean(float(r[column]) for r in pick(runs, model=model, task=task, calibration=arm, symbols=symbols))
                path = lambda column: " → ".join(vn(get(arm, column)) for arm in ("CYC", "MULTI", "MULTI26"))
                verdict = [r[5] for r in rows if r[:2] == [title, name] and len(r) == 6]
                self.check(rows, (title, name), [path("stray"), path("free"), get("BF16", "free")] + verdict)

    def test_cause_report(self):
        """ket_qua/W2G.md: vì sao phải xáo nhãn, và thuật toán nào bị."""
        text, rows = self.text("ket_qua/W2G.md"), self.page("ket_qua/W2G.md")
        both = lambda f: [f(m) for m in PUBLIC]
        for label, arm in (("chữ cố định", "CYC"), ("xáo chữ", "MULTI")):
            self.check(rows, (f"Viết nhầm chữ, {label}",), both(lambda m: mean(cause("wrong", m, arm))))
            self.check(rows, (f"JointAcc, {label}",), both(lambda m: mean(cause("free", m, arm))))
        self.check(rows, ("JointAcc, bản gốc",), both(lambda m: original("free", m)))
        self.check(rows, ("JointAcc tăng nhờ xáo chữ",), both(lambda m: interval(cause("free", m, "MULTI"), cause("free", m, "CYC"))))
        self.check(rows, ("JointAcc khi hỏi bằng A/B/C, thay đổi",), both(lambda m: interval(cause("free", m, "MULTI", symbols=PAIR), cause("free", m, "CYC", symbols=PAIR))))
        forced = {m: " và ".join(vn(mean(cause("forced", m, arm))) for arm in ("CYC", "MULTI")) for m in PUBLIC}
        self.says(text, f"{forced['pubqwen']} trên Qwen3-4B, {forced['pubmistral']} trên Mistral-7B")
        for name, m in (("Mistral-7B", "pubmistral"), ("Qwen3-4B", "pubqwen")):
            own = cause("own", m, "KPR")
            self.check(rows, (name,), [f"{vn(mean(own))} ({'; '.join(map(vn, own))})", mean(cause("abc", m, "KPR")), mean(cause("wrong", m, "CYC", seeds=KPR_SETS))])
            arrow = lambda column: " → ".join(vn(mean(cause(column, m, arm, task="mc"))) for arm in ("CYC", "MULTI"))
            self.check(rows, (name,), [arrow("wrong"), arrow("invalid"), arrow("free"), original("free", m, "mc")])
        for method in ("GPTQ", "GPTAQ-R", "LoaQ-R"):
            arrow = lambda column: " → ".join(vn(mean(cause(column, "pubqwen", arm, method=method, seeds=KPR_SETS[:2]))) for arm in ("CYC", "MULTI"))
            self.check(rows, (method,), [arrow("wrong"), arrow("free")])

    def test_mistral_report(self):
        """ket_qua/W2Q.md: trộn hai loại câu mẫu trên Mistral-7B."""
        text, rows = self.text("ket_qua/W2Q.md"), self.page("ket_qua/W2Q.md")
        for label, arm in self.MIXED:
            self.check(rows, (label,), four_measures(MISTRAL, arm))
        for label, arm in (("Bản gốc 16 bit", "BF16"), ("Trộn, chữ cố định", "MIXFIX"), ("Trộn, xáo nhãn", "MIX")):
            stray = []
            for name, symbols in (("nli", NEW_PAIR), ("four", NEW_FOUR)):
                sets = each_set(MISTRAL, name, "invalid", arm, symbols)
                stray.append(vn(mean(sets)) + (f" ({'; '.join(map(vn, sets))})" if len(sets) == 3 else ""))
            self.check(rows, (label,), stray + [average(MISTRAL, "four", c, arm, FOUR) for c in ("chosen4", "right4")])
            self.check(rows, (label,), [text_loss(MISTRAL, x, arm) for x in ("en", "vi")], digits=2)
        for label, name, column, symbols in (("JointAcc đọc hiểu A/B/C/D", "four", "free", FOUR), ("Trúng khi D đúng", "four", "right4", FOUR), ("JointAcc câu cặp A/B/C", "nli", "free", PAIR)):
            self.check(rows, (label,), [change(source, name, column, "MIX", "MIXFIX", symbols) for source in (MISTRAL, QWEN)])
        self.says(text, "đọc hiểu A/B/C/D " + change(MISTRAL, "four", "free", "MIX", "WIDE", FOUR),
                  "đọc hiểu " + change(MISTRAL, "four", "free", "MIX", "MIXFIX", NEW_FOUR), "câu cặp " + change(MISTRAL, "nli", "free", "MIX", "MIXFIX", NEW_PAIR))

    def test_llama_report(self):
        """ket_qua/W2R.md: mô hình thứ ba, thuộc họ Llama."""
        text, rows = self.text("ket_qua/W2R.md"), self.page("ket_qua/W2R.md")
        for label, arm in (("Bản gốc 16 bit", "BF16"), ("2 bit, câu cặp, chữ cố định", "K012"), ("2 bit, câu cặp, xáo nhãn", "WIDE"), ("2 bit, trộn hai loại, xáo nhãn", "MIX")):
            self.check(rows, (label,), four_measures(LLAMA, arm))
            self.check(rows, (label,), [average(LLAMA, "nli", "wrong", arm, NEW_PAIR), average(LLAMA, "nli", "invalid", arm, NEW_PAIR), average(LLAMA, "four", "invalid", arm, NEW_FOUR),
                                        average(LLAMA, "four", "chosen4", arm, FOUR), average(LLAMA, "four", "right4", arm, FOUR)])
            self.check(rows, (label,), [text_loss(LLAMA, x, arm) for x in ("en", "vi")], digits=2)
        gain = change(LLAMA, "nli", "free", "WIDE", "K012", PAIR)
        self.says(text, "ký hiệu mới " + change(LLAMA, "nli", "free", "WIDE", "K012", NEW_PAIR), "hỏi bằng chính A/B/C vẫn " + gain,
                  "đọc hiểu A/B/C/D " + change(LLAMA, "four", "free", "MIX", "WIDE", FOUR))
        self.says(self.text("ket_qua/README.md"), gain.replace("+", "").replace(" [", " điểm [") + " trên Llama-SEA-LION-8B")


class Links(unittest.TestCase):
    def test_links(self):
        """Mọi liên kết tương đối trong tài liệu đều trỏ tới tệp hoặc thư mục có thật."""
        pages = [ROOT / "README.md", ROOT / "thi_nghiem" / "README.md", *(p for d in ("ket_qua", "bieu_do", "tai_lieu") for p in sorted((ROOT / d).glob("*.md")))]
        for page in pages:
            for target in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf8")):
                if "://" not in target:
                    with self.subTest(page=page.relative_to(ROOT).as_posix(), target=target):
                        self.assertTrue((page.parent / target).exists(), f"liên kết hỏng: {target}")


if __name__ == "__main__":
    unittest.main()
