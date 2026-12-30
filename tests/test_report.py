"""Đối chiếu số trong các bảng của báo cáo (report/report.tex, report/appendix.tex) với bảng gốc trong results/tables.

    python -m unittest discover tests

Mỗi hàng số trong báo cáo được tính lại rồi so từng ô, theo đúng thứ tự trong bảng. Bảng theo ngôn ngữ và quan hệ
(tab:lang) cần câu trả lời của từng câu, không có trong kho, nên không kiểm được ở đây.
"""
import re
import sys
import unittest
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tables import (
    FOUR, LLAMA, MISTRAL, NEW_FOUR, NEW_PAIR, PAIR, PUBLIC, QWEN, REMEDIES, ROOT, average, cause, change, each_set, existing_methods,
    pick, remedy, table, text_loss, vn,
)

SOURCES = (QWEN, MISTRAL, LLAMA)
QUESTIONS = (("mc", "pubmistral", NEW_PAIR), ("mc", "pubqwen", NEW_PAIR), ("bele", "pubmistral", NEW_FOUR), ("bele", "pubqwen", NEW_FOUR))


def tex():
    return "\n".join((ROOT / "report" / f).read_text(encoding="utf8") for f in ("report.tex", "appendix.tex"))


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


def runs(package, column, symbols=NEW_PAIR, **where):
    return mean(float(r[column]) for r in pick(table(package, "runs"), symbols=symbols, **where))


def span(values, digits):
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
             average(s, "nli", "free", arm, PAIR), "--" if arm == "BF16" else "; ".join(map(vn, each_set(s, "nli", "free", arm, PAIR)))]
            for s in SOURCES for arm in ("BF16", "K012", "WIDE")])

    def test_four_options(self):
        """Câu bốn đáp án và đáp án D."""
        self.same("tab:four", [
            [average(s, "four", c, arm, FOUR) for c in ("chosen4", "right4", "right_abc", "free")] + [average(s, "four", c, arm, NEW_FOUR) for c in ("invalid", "free")]
            for s in SOURCES for arm in ("BF16", "K012", "WIDE")])

    def test_each_set(self):
        """Kết quả của từng tập câu mẫu."""
        columns = (("nli", "free", NEW_PAIR), ("four", "free", FOUR), ("four", "chosen4", FOUR), ("four", "right4", FOUR))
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
            [runs("10_autoround_best", c, model=m, calibration=arm) for c in ("wrong", "invalid", "free")] + [runs("10_autoround_best", "free", PAIR, model=m, calibration=arm)]
            for m in PUBLIC for arm in arms[m]])

    def test_other_fixes(self):
        self.same("tab:fixes", [[remedy(m, arm, column=c) for m in PUBLIC for c in ("wrong", "free")] for _, arm in REMEDIES])

    def test_algorithms(self):
        """Mức độ lỗi theo thuật toán."""
        arrow = lambda get: [" → ".join(vn(get(c, arm)) for arm in ("CYC", "MULTI")) for c in ("wrong", "free")]
        official = lambda m: arrow(lambda c, arm: runs("09_autoround_default", c, model=m, calibration=arm))
        first = lambda m, method, seeds=None: arrow(lambda c, arm: mean(cause(c, m, arm, method=method, seeds=seeds)))
        later = lambda m, method: arrow(lambda c, arm: remedy(m, arm, method, c))
        two = ("1009", "1031")
        self.same("tab:algo", [
            official("pubqwen"), first("pubqwen", "LoaQ-R"), first("pubqwen", "GPTQ", two), later("pubqwen", "ACBQ-R"), first("pubqwen", "GPTAQ-R", two),
            first("pubmistral", "LoaQ-R"), official("pubmistral"), later("pubmistral", "GPTAQ-R"), later("pubmistral", "GPTQ")])

    def test_existing_methods(self):
        """So với các thuật toán hiện có, trên hai mô hình đã fine-tune."""
        values = existing_methods()
        order = ("Gốc 16 bit", "Văn bản web C4, thuật toán tốt nhất", "ACBQ-R", "GPTQ, lưới tốt nhất", "LoaQ-R", "GPTAQ-R", "GPTAQ-R, xáo thứ tự nghĩa", "LoaQ-R, xáo thứ tự nghĩa")
        self.same("tab:existing", [values[k] for k in order])

    def test_side_tasks(self):
        """Hai bài toán phụ: nhãn cố định, kho A–W, kho A–Z, bản gốc."""
        self.same("tab:side", [[runs("13_symbol_pool", c, symbols, model=m, task=task, calibration=arm) for arm in ("CYC", "MULTI", "MULTI26", "BF16")]
                               for c in ("stray", "free") for task, m, symbols in QUESTIONS])

    def test_perplexity(self):
        """Văn bản web, trên Mistral-7B và Llama-SEA-LION-8B."""
        empty = ["--", "--"]
        get = lambda source, arm: [vn(text_loss(source, x, arm), 2) for x in ("en", "vi")]
        want = [get(MISTRAL, "BF16") + get(LLAMA, "BF16"), empty + get(LLAMA, "K012"), empty + get(LLAMA, "WIDE"), get(MISTRAL, "MIXFIX") + empty, get(MISTRAL, "MIX") + get(LLAMA, "MIX")]
        body = tex().split("\\label{tab:ppl}")[0].rsplit("\\begin{tabular", 1)[1]
        rows = [[c.strip() for c in line.split("&")][1:] for line in body.split("\\\\")]
        self.assertEqual([r for r in rows if len(r) == 4 and re.match(r"\d|--", r[0]) and re.match(r"\d|--", r[2])], want)

    def test_cost(self):
        """Bộ nhớ và thời gian lượng tử hóa với công thức khuyên dùng, ít nhất và nhiều nhất trong các lần chạy."""
        def cost(packages, model, arms):
            rows = [r for package in packages for r in table(package, "cost") if r["job"].startswith(model) and re.sub(r".*AutoRound-(W2-)?", "", r["job"]) in arms]
            self.assertTrue(rows, (packages, model, arms))
            return [span([float(r["tool_peak_mib"]) / 1024 for r in rows], 1), span([float(r["quant_s"]) / 60 for r in rows], 0)]
        pair, mixed = ("K012@best", "WIDE@best"), ("MIXFIX@best", "MIX@best")
        both, llama = ("10_autoround_best", "12_four_options"), ("16_llama",)
        self.same("tab:cost", [
            cost(both, "pubqwen", pair) + cost(("14_mixed_calibration",), "pubqwen", mixed),
            cost(both, "pubmistral", pair) + cost(("15_mixed_mistral",), "pubmistral", mixed),
            cost(llama, "pubsealion", pair) + cost(llama, "pubsealion", mixed)])

    def test_intervals_in_text(self):
        """Các mức tăng viết trong lời văn, kèm khoảng tin cậy 95% trên ba tập câu mẫu."""
        plain = re.sub(r"\\khoang\{([^{}]*)\}\{([^{}]*)\}", r"[\1; \2]", tex()).replace("$-$", "−")
        for source, name, column, new, old, symbols in (
                *((s, "nli", "free", "WIDE", "K012", PAIR) for s in SOURCES), *((s, "four", "right4", "WIDE", "K012", FOUR) for s in SOURCES),
                *((s, "four", "free", "MIX", "WIDE", FOUR) for s in SOURCES)):
            with self.subTest(source=source[0], column=column, new=new):
                self.assertIn(change(source, name, column, new, old, symbols).replace("+", "").replace(" [", " điểm phần trăm ["), plain)


if __name__ == "__main__":
    unittest.main()
