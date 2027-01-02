"""Đối chiếu số trong báo cáo (report/report.tex, report/appendix.tex) và README.md với bảng gốc trong results/tables.

    python -m unittest discover tests

Mỗi hàng số trong báo cáo được tính lại rồi so từng ô, theo đúng thứ tự trong bảng.
"""
import re
import sys
import unittest
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tables import (
    ALL, FOUR, LLAMA, MISTRAL, MODELS, NEW_FOUR, NEW_PAIR, PAIR, PUBLIC, QWEN, REMEDIES, ROOT, average, cause, cells, change,
    detail, each_set, interval, pick, remedy, table, text_loss, vn,
)

SOURCES = (QWEN, MISTRAL, LLAMA)
QUESTIONS = (("mc", "pubmistral", NEW_PAIR), ("mc", "pubqwen", NEW_PAIR), ("bele", "pubmistral", NEW_FOUR), ("bele", "pubqwen", NEW_FOUR))


def tex():
    return "\n".join((ROOT / "report" / f).read_text(encoding="utf8") for f in ("report.tex", "appendix.tex"))


def prose():
    """Lời văn của báo cáo, khoảng tin cậy và dấu trừ viết như hàm interval."""
    plain = re.sub(r"\\khoang\{([^{}]*)\}\{([^{}]*)\}", r"[\1; \2]", tex()).replace("$-$", "−")
    return plain.replace(" điểm phần trăm [", " [")


def number_rows(label, columns):
    """Các hàng của bảng có nhãn `label`, chỉ lấy `columns` ô cuối và chỉ giữ hàng có số ở ô cuối cùng hoặc ô ngay trước."""
    source = tex()
    end = source.index(f"\\label{{{label}}}")
    body = source[source.rindex("\\begin{tabular", 0, end):end]
    rows = []
    for line in body.split("\\\\"):
        line = re.sub(r"\\(?:textbf|mbox)\{([^{}]*)\}", r"\1", line).replace("$\\rightarrow$", "→")
        row = [c.strip() for c in line.split("&")]
        if len(row) > columns and re.match(r"\d", row[-columns]):
            rows.append(row[-columns:])
    return rows


def runs(name, column, symbols=NEW_PAIR, **where):
    return mean(float(r[column]) for r in pick(table(name), symbols=symbols, **where))


def span(values, digits):
    values = list(values)
    low, high = vn(min(values), digits), vn(max(values), digits)
    return low if low == high else f"{low}–{high}"


class Report(unittest.TestCase):
    def same(self, label, want):
        """Mọi ô số trong bảng phải đúng như tính lại."""
        want = [[c if isinstance(c, str) else vn(c) for c in row] for row in want]
        self.assertEqual(number_rows(label, len(want[0])), want, f"{label}: báo cáo (trên) khác bảng gốc (dưới)")

    def test_main(self):
        """Kết quả chính: ký hiệu mới, ép chọn, A/B/C."""
        self.same("tab:main", [
            [average(s, "nli", "wrong", arm, NEW_PAIR), average(s, "nli", "free", arm, NEW_PAIR), average(s, "nli", "forced", arm, NEW_PAIR),
             average(s, "nli", "free", arm, PAIR)]
            for s in SOURCES for arm in ("BF16", "K012", "WIDE")])

    def test_four_options(self):
        """Câu bốn đáp án và đáp án D."""
        self.same("tab:four", [
            [average(s, "four", c, arm, FOUR) for c in ("chosen4", "right4", "right_abc", "free")] + [average(s, "four", c, arm, NEW_FOUR) for c in ("invalid", "free")]
            for s in SOURCES for arm in ("BF16", "K012", "WIDE")])

    def test_each_set(self):
        """Kết quả của từng tập câu mẫu."""
        columns = (("nli", "wrong", NEW_PAIR), ("nli", "free", NEW_PAIR), ("four", "free", FOUR), ("four", "chosen4", FOUR), ("four", "right4", FOUR))
        self.same("tab:sets", [["; ".join(map(vn, each_set(s, name, c, arm, symbols))) for name, c, symbols in columns] for s in SOURCES for arm in ("K012", "WIDE")])

    def test_mixed(self):
        """Trộn hai loại câu mẫu."""
        columns = (("nli", "free", PAIR), ("nli", "free", NEW_PAIR), ("four", "free", FOUR), ("four", "free", NEW_FOUR), ("four", "chosen4", FOUR))
        self.same("tab:mix", [[average(s, name, c, arm, symbols) for name, c, symbols in columns]
                              for s in SOURCES for arm in ("BF16", "WIDE", "MIXFIX", "MIX") if (s, arm) != (LLAMA, "MIXFIX")])

    def test_ablation(self):
        """Phần nào của việc xáo nhãn chữa được lỗi, AutoRound với cấu hình mặc định."""
        arms = {"pubqwen": ("K012", "CYC", "MULTI", "WIDE", "TEXT"), "pubmistral": ("K012", "CYC", "MULTI", "WIDE")}
        self.same("tab:ablation", [
            [runs("ablation", c, model=m, calibration=arm) for c in ("wrong", "invalid", "free")] + [runs("ablation", "free", PAIR, model=m, calibration=arm)]
            for m in PUBLIC for arm in arms[m]])

    def test_other_fixes(self):
        self.same("tab:fixes", [[remedy(m, arm, column=c) for m in PUBLIC for c in ("wrong", "free")] for arm in REMEDIES])

    def test_algorithms(self):
        """Mức độ lỗi theo thuật toán."""
        arrow = lambda get: [" → ".join(vn(get(c, arm)) for arm in ("CYC", "MULTI")) for c in ("wrong", "free")]
        official = lambda m: arrow(lambda c, arm: runs("autoround_default", c, model=m, calibration=arm))
        first = lambda m, method, seeds=None: arrow(lambda c, arm: mean(cause(c, m, arm, method=method, seeds=seeds)))
        later = lambda m, method: arrow(lambda c, arm: remedy(m, arm, method, c))
        two = ("1009", "1031")
        self.same("tab:algo", [
            official("pubqwen"), first("pubqwen", "LoaQ-R"), first("pubqwen", "GPTQ", two), later("pubqwen", "ACBQ-R"), first("pubqwen", "GPTAQ-R", two),
            first("pubmistral", "LoaQ-R"), official("pubmistral"), later("pubmistral", "GPTAQ-R"), later("pubmistral", "GPTQ")])

    def test_side_tasks(self):
        """Hai bài toán phụ: nhãn cố định, kho A–W, kho A–Z, bản gốc."""
        self.same("tab:side", [[runs("symbol_pool", c, symbols, model=m, task=task, calibration=arm) for arm in ("CYC", "MULTI", "MULTI26", "BF16")]
                               for c in ("stray", "free") for task, m, symbols in QUESTIONS])

    def test_perplexity(self):
        """Văn bản web, trên Mistral-7B và Llama-SEA-LION-8B."""
        runs_of = ((MISTRAL, ("BF16", "MIXFIX", "MIX")), (LLAMA, ("BF16", "K012", "WIDE", "MIX")))
        self.same("tab:ppl", [[vn(text_loss(source, x, arm), 2) for x in ("en", "vi")] for source, arms in runs_of for arm in arms])

    def test_time_in_text(self):
        """Thời gian lượng tử hóa với công thức khuyên dùng, câu mẫu chỉ có câu cặp, ít nhất và nhiều nhất trong các lần chạy."""
        for file, model, name in (("qwen_mistral", "pubqwen", "\\Qwen{}"), ("qwen_mistral", "pubmistral", "\\Mis{}"), ("llama", "pubsealion", "\\Lla{}")):
            minutes = [float(r["quant_s"]) / 60 for r in table("time", file) if r["job"].startswith(model) and r["job"].endswith(("K012@best", "WIDE@best"))]
            self.assertIn(f"{span(minutes, 0)} phút trên {name}", tex())

    def test_intervals_in_text(self):
        """Các mức tăng viết trong lời văn, kèm khoảng tin cậy 95% trên ba tập câu mẫu."""
        plain = prose()
        for source, name, column, new, old, symbols in (
                *((s, "nli", "free", "WIDE", "K012", PAIR) for s in SOURCES), *((s, "four", "right4", "WIDE", "K012", FOUR) for s in SOURCES),
                *((s, "four", "free", "MIX", "WIDE", FOUR) for s in SOURCES), *((s, "nli", "forced", "WIDE", "K012", NEW_PAIR) for s in SOURCES),
                *((s, "four", "free", "MIX", "MIXFIX", NEW_FOUR) for s in (QWEN, MISTRAL))):
            with self.subTest(source=source[0], column=column, new=new):
                self.assertIn(change(source, name, column, new, old, symbols).replace("+", ""), plain)

    def test_languages(self):
        """Theo ngôn ngữ và quan hệ, và tỷ lệ chọn "không rõ" trong lời văn."""
        columns = ("en", "vi", "entailed", "neither", "contradicted")
        self.same("tab:lang", [[mean(detail(c, m, arm, NEW_PAIR)) for c in columns] for m in ALL for arm in ("BF16", "WIDE")])
        chosen = [vn(mean(detail("chose_neither", m, arm, NEW_PAIR))) for arm in ("WIDE", "BF16") for m in ("pubqwen", "pubsealion")]
        self.assertIn("ở {}\\% và {}\\% số câu, so với {}\\% và {}\\% của bản gốc".format(*chosen), tex())

    def test_wrong_letters_are_abc(self):
        """Với nhãn cố định, mọi chữ viết nhầm đều là A, B hoặc C."""
        for m in ALL:
            self.assertEqual(detail("wrong", m, "K012", NEW_PAIR), detail("wrote_ABC", m, "K012", NEW_PAIR))
        self.assertIn(f"viết A, B hoặc C ở {span([mean(detail('wrote_ABC', m, 'K012', NEW_PAIR)) for m in ALL], 1)}\\% số câu", tex())

    def test_order_of_fixed_labels(self):
        """Xáo nhãn so với nhãn cố định khi prompt giữ đúng A/B/C và thứ tự nghĩa của nhãn cố định, và ở năm thứ tự còn lại."""
        gains = {c: [[a - b for a, b in zip(detail(c, m, "WIDE", "ABC"), detail(c, m, "K012", "ABC"), strict=True)] for m in ALL] for c in ("usual", "others")}
        for d in gains["usual"]:
            self.assertIn(interval(d, [0] * len(d)).replace("+", ""), prose().replace("+", ""))
        self.assertIn(f"mức tăng là {span(map(mean, gains['others']), 1)} điểm phần trăm", tex())

    def test_rerun(self):
        """Số câu so được và số câu khác khi chạy lại."""
        rows = table("rerun")
        total, different = (sum(int(r[c]) for r in rows) for c in ("answers", "different"))
        self.assertIn(f"{different} trong {total:,} câu trả lời khác nhau".replace(",", "."), tex())
        names = {r["run"] for r in rows}
        self.assertEqual((sum("original" in n for n in names), sum("original" not in n for n in names)), (3, 71))

    def test_instead_of_d(self):
        """Bản Qwen3-4B nhãn cố định viết gì ở các câu có đáp án D."""
        rows = pick(table("answer_d"), model="pubqwen")
        said = {x: sum(int(r[f"said_{x}"]) for r in rows) for x in ("A", "B", "C", "D", "other")}
        self.assertEqual((said["D"], said["other"], sum(said.values())), (0, 0, 1590))
        self.assertIn(f"viết C ở {said['C']} lượt, B ở {said['B']} lượt và A ở {said['A']} lượt", tex())

    def test_answer_d_counts(self):
        """Số lần chọn D trong 6.372 câu trả lời của mỗi mô hình, trước khi làm tròn tỷ lệ."""
        counts = []
        for source in SOURCES:
            rows = pick(table(source[0], "four"), calibration="K012", symbols=FOUR, **source[1])
            counts.append(sum(round(float(r["chosen4"]) * 531 * 2 * 2 / 100) for r in rows))  # hai vị trí đáp án, hai ngôn ngữ
        self.assertEqual(counts, [0, 2, 4])


class Readme(unittest.TestCase):
    def test_numbers(self):
        """Các bảng và các số trong lời văn của README.md."""
        text = (ROOT / "README.md").read_text(encoding="utf8").replace("*", "")
        rows = [cells(x) for x in text.splitlines() if x.startswith("|")]
        for name, source in MODELS:
            values = [average(source, "nli", c, arm, NEW_PAIR) for c in ("wrong", "free") for arm in ("K012", "WIDE")] + [average(source, "nli", "free", "BF16", NEW_PAIR)]
            self.assertIn([name, *map(vn, values)], rows)
            for prompt, symbols in (("A/B/C/D", FOUR), ("Ký hiệu mới", NEW_FOUR)):
                values = ["–" if (source, arm) == (LLAMA, "MIXFIX") else vn(average(source, "four", "free", arm, symbols)) for arm in ("WIDE", "MIXFIX", "MIX", "BF16")]
                self.assertIn([name, prompt, *values], rows)
        gap = lambda source, a, b: vn(average(source, "four", "free", a, FOUR) - average(source, "four", "free", b, FOUR))
        right = [vn(average(source, "four", "right4", "WIDE", FOUR)) for source in SOURCES]
        for part in ("còn kém {} điểm phần trăm trên Qwen3-4B, {} trên Mistral-7B và {} trên Llama-SEA-LION-8B".format(*(gap(s, "BF16", "MIX") for s in SOURCES)),
                     "thấp hơn nhãn cố định {} điểm phần trăm trên Qwen3-4B và {} trên Mistral-7B".format(*(gap(s, "MIXFIX", "MIX") for s in (QWEN, MISTRAL))),
                     "đạt {}% trên Qwen3-4B, {}% trên Mistral-7B và {}% trên Llama-SEA-LION-8B".format(*right),
                     f"viết K, P hoặc R ở {vn(mean(cause('own', 'pubmistral', 'KPR')))}% số câu"):
            with self.subTest(part=part):
                self.assertIn(part, text)

    def test_links(self):
        """Mọi liên kết tương đối đều trỏ tới tệp có thật."""
        for page in (ROOT / "README.md", ROOT / "results" / "README.md"):
            for target in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf8")):
                if "://" not in target:
                    with self.subTest(page=page.relative_to(ROOT).as_posix(), target=target):
                        self.assertTrue((page.parent / target).exists())


if __name__ == "__main__":
    unittest.main()
