"""Lệnh reproduce: số "trong báo cáo" mà lệnh in ra phải đúng với báo cáo, và mọi lần chạy phải có đủ mô hình, thuật toán, câu mẫu.

Chạy: python -m unittest discover tests
"""
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import correlation

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from label_shuffle import controls, facts, measures, reproduce, scoring
from label_shuffle.algorithms import ALGORITHMS
from label_shuffle.data import IDS
from label_shuffle.evaluation import ORDERS, pair_questions, statement_questions
from label_shuffle.prompts import calibration
from tables import FOUR, KPR_SETS, NEW_PAIR, PAIR, PUBLIC, QWEN, ROOT, average, cause, mean, remedy, table, vn
from test_label_shuffle import PREMISES, labels
from test_report import number_rows, prose, tex


def written(table, columns=None):
    """Các số ghi trong lệnh, viết như trong báo cáo."""
    digits = 2 if table == "perplexity" else 1
    return [["--" if x is None else vn(x, digits) for x in row.report[:columns]] for row in reproduce.TABLES[table].rows]


class ReportNumbers(unittest.TestCase):
    def test_same_layout(self):
        """Các bảng có cùng bố cục với báo cáo."""
        for name, label, columns in (("main", "tab:main", 4), ("reading", "tab:four", 6), ("mixed", "tab:mix", 5), ("ablation", "tab:ablation", 4), ("languages", "tab:lang", 5)):
            with self.subTest(name):
                self.assertEqual(written(name, columns), number_rows(label, columns))

    def test_fixes(self):
        mine, half = written("fixes"), len(reproduce.FIXES)
        self.assertEqual([a + b for a, b in zip(mine[:half], mine[half:], strict=True)], number_rows("tab:fixes", 4))

    def test_algorithms(self):
        mine = written("algorithms")
        joined = [[f"{a} → {b}" for a, b in zip(*pair, strict=True)] for pair in zip(mine[::2], mine[1::2], strict=True)]
        self.assertEqual(joined, number_rows("tab:algo", 2))

    def test_secondary_tasks(self):
        rows = number_rows("tab:side", 4)
        mine = [reproduce.TABLES[t].rows[k:k + 4] for t in ("statements", "reading-loaq") for k in (0, 4)]
        self.assertEqual([[vn(r.report[i]) for r in part[1:] + part[:1]] for i in (0, 1) for part in mine], rows)

    def test_perplexity(self):
        self.assertEqual(written("perplexity"), number_rows("tab:ppl", 2))

    def test_origin(self):
        """Phép thử K/P/R tính lại từ bảng gốc."""
        rows = reproduce.TABLES["origin"].rows
        for k, model in enumerate(PUBLIC):
            for row, name, column in ((rows[2 * k], "CYC", 0), (rows[2 * k + 1], "KPR", 1)):
                self.assertEqual(vn(row.report[column]), vn(mean(cause("wrong", model, name, seeds=KPR_SETS))))

    def test_finetuned(self):
        """ACBQ-R trên bản Mistral fine-tune: so với bảng gốc và câu nhắc tới nó trong phụ lục."""
        found = [vn(remedy("mistral", arm, "ACBQ-R")) for arm in ("CYC", "MULTI")]
        self.assertEqual(written("finetuned"), [[x] for x in found])
        self.assertIn("{}\\% xuống {}\\%".format(*found), tex())

    def test_bits(self):
        """So với bảng gốc, vì báo cáo vẽ các số này thành hình."""
        arms = {None: "BF16", "fixed": "K012", "symbols": "WIDE"}
        want = []
        for row in reproduce.TABLES["bits"].rows:
            bits = {None: "16", "best": "2", "best-3bit": "3", "best-4bit": "4"}[row.method]
            source, arm = (QWEN[0], {"bits": bits}), arms[row.calibration]
            want.append([vn(average(source, "nli", "wrong", arm, NEW_PAIR)), vn(average(source, "nli", "free", arm, NEW_PAIR)),
                         vn(average(source, "nli", "free", arm, PAIR)), vn(average(source, "four", "free", arm, FOUR))])
        self.assertEqual(written("bits", 4), want)

    def test_signal(self):
        """Tín hiệu ở lớp cuối, từ hai bảng mà hình của báo cáo dùng."""
        found = {}
        for file, name in (("qwen_mistral", None), ("llama", "pubsealion")):
            rows = [r for r in table("signal", file) if r["left"]]
            last = {}
            for r in rows:
                model = name or r["model"]
                last[model] = max(last.get(model, 0), int(r["layer"]))
            for r in rows:
                model = name or r["model"]
                if int(r["layer"]) == last[model]:
                    found.setdefault((model, r["calibration"].split("@")[0], r["factor"]), []).append(100 * float(r["left"]))
        for row in reproduce.TABLES["main"].rows:
            if row.method:
                model, arm = {"qwen": "pubqwen", "mistral": "pubmistral", "llama": "pubsealion"}[row.model], {"fixed": "K012", "symbols": "WIDE"}[row.calibration]
                self.assertEqual([vn(x) for x in row.report[4:6]], [vn(mean(found[model, arm, k])) for k in ("letters", "content")])

    def test_correlation(self):
        """Tương quan hạng giữa hệ số chiếu và tỷ lệ nhầm chữ, đúng số bản nêu trong báo cáo."""
        for short, model in zip(("qwen", "mistral"), PUBLIC, strict=True):
            rows = [r for r in table("signal", "correlation") if r["model"] == model]
            self.assertEqual(len(rows), len(reproduce.SIGNAL_RUNS[short]))
            kept, wrong = facts.ranks([float(r["letters"]) + float(r["digits"]) for r in rows]), facts.ranks([float(r["wrong"]) for r in rows])
            command = {"qwen": "\\Qwen", "mistral": "\\Mis"}[short]
            self.assertIn(f"{vn(correlation(kept, wrong), 2)} trên {len(rows)} bản của {command}{{}}", prose())

    def test_each_set(self):
        self.assertEqual([["; ".join(map(vn, sets)) for sets in row.report] for row in reproduce.TABLES["sets"].rows], number_rows("tab:sets", 5))

    def test_facts(self):
        """Số trong lời văn mà lệnh in kèm phải có trong báo cáo."""
        plain = re.sub(r"\\khoang\{([^{}]*)\}\{([^{}]*)\}", r"[\1; \2]", tex()).replace("$-$", "−").replace("--", "–")
        for name, found in facts.FACTS.items():
            self.assertIn(name, reproduce.TABLES)
            for fact in found:
                for part in re.findall(r"\[.*?\]|−?\d+(?:[.,]\d+)*", fact.report):
                    if not fact.text.endswith("trong 6.372 lượt"):
                        self.assertTrue(part in plain, (fact.text, part))

    def test_words(self):
        text = tex()
        for row in reproduce.TABLES["words"].rows:
            for x in row.report:
                self.assertTrue(not x or f"{vn(x)}\\%" in text, (row.label, x))


class Runs(unittest.TestCase):
    def test_every_run_can_be_prepared(self):
        premises = {n for n in IDS}
        for table in reproduce.TABLES:
            for run in reproduce.runs(table):
                self.assertIn(run.model, reproduce.MODELS)
                if run.method:
                    method, _ = reproduce.METHODS[run.method]
                    self.assertTrue(method == "autoround" or method in ALGORITHMS)
                    self.assertTrue(f"cal-{run.seed}" in premises or run.calibration.startswith("reading") and run.seed in (1, 2, 3), run)

    def test_readme(self):
        """README.md kể đủ các bảng, kèm đúng số lần chạy."""
        count, main = {t: len(reproduce.runs(t)) for t in reproduce.TABLES}, set(reproduce.runs("main"))
        found = {}
        for line in (ROOT / "README.md").read_text(encoding="utf8").splitlines():
            if m := re.fullmatch(r"\| ((?:`[\w-]+`(?:, )?)+) \| .* \| (.*) \|", line):
                names = re.findall(r"`([\w-]+)`", m[1])
                if m[2] == "như `main`":
                    self.assertTrue(all(set(reproduce.runs(t)) <= main for t in names), names)
                    found |= {t: count[t] for t in names}
                else:
                    found |= dict(zip(names, map(int, m[2].split(" và ")), strict=True))
        self.assertEqual(found, count)

    def test_names_are_unique(self):
        found = {run for table in reproduce.TABLES for run in reproduce.runs(table)}
        self.assertEqual(len({reproduce.name(r) for r in found}), len(found))

    def test_table_from_saved_runs(self):
        """Bảng lấy trung bình trên các tập câu mẫu đã có, và nói rõ còn thiếu bao nhiêu."""
        with tempfile.TemporaryDirectory() as place:
            for seed, wrong in ((1009, 10.0), (1031, 30.0)):
                part = {s: {"wrong_letter": wrong, "joint_acc": 50.0} for s in reproduce.NEW}
                (Path(place) / f"qwen-loaq-r-meaning-{seed}.json").write_text(json.dumps({"scores": {"pairs": part}}), encoding="utf8")
            lines = reproduce.table_text("fixes", Path(place)).splitlines()
            self.assertRegex(lines[3], r"20,0 \(22,6\) +50,0 \(32,8\)$")
            self.assertTrue(lines[4].endswith("mới có 0/2 tập"))


class Facts(unittest.TestCase):
    """Các phép tính cho số trong lời văn, trên vài câu trả lời tự đặt."""

    def saved(self, part, symbols, right, free, forced=None):
        got = reproduce.Saved(Path(), reproduce.Run("qwen"))
        got.answers = {part: {symbols: {"right": right, "free": free, "forced": forced or free}}}
        return got

    def test_interval(self):
        self.assertEqual(facts.interval([1.0, 2.0, 3.0]), "2,0 [−0,5; 4,5]")
        self.assertEqual({n: vn(x) for n, x in facts.T_95.items()}, {2: "12,7", 3: "4,3", 4: "3,2", 6: "2,6"})

    def test_answer_d(self):
        got = [self.saved("reading", "A/B/C/D", ["D", "A"], [["C", "B"], ["A", "D"]], [["C", "D"], ["A", "D"]])]
        self.assertEqual(facts.times_d(got), "1 lượt, ép chọn 2 lượt")
        self.assertEqual(facts.instead_of_d(got), "C 1; B 1 trong 2 lượt")
        self.assertEqual(reproduce.COLUMNS["Đúng khi ABC"](got[0]), 50.0)

    def test_same_place(self):
        """Bản gốc chọn Z và 1. Trong ba chữ viết nhầm, C và A cùng vị trí, B thì không."""
        def one(xyz, digits):
            got = self.saved("pairs", "X/Y/Z", ["Z"], xyz)
            got.answers["pairs"]["1/2/3"] = {"right": ["1"], "free": digits, "forced": digits}
            return got
        self.assertEqual(facts.same_place([one([["Z", "Z"]], [["1", "1"]]), one([["C", "B"]], [["A", "1"]])]), "67%")

    def test_ranks(self):
        self.assertEqual(facts.ranks([5, 1, 5, 9]), [1.5, 0, 1.5, 3])

    def test_answers_are_kept(self):
        """Câu trả lời của từng câu được giữ lại, và câu thiếu khoảng trắng của Mistral chỉ tính là lạc khi chấm từ token đầu tiên."""
        answers = [[(tuple("123"), "1", "1"), (tuple("123"), "2", "1")]]
        keep, usual = {}, measures.ask
        measures.ask = lambda *a: (answers, answers, [[True, False]])
        try:
            _, row = measures.score(None, None, None, "digit", keep=keep, name="1/2/3")
        finally:
            measures.ask = usual
        self.assertEqual((row["stray"], row["stray_from_start"]), (0.0, 50.0))
        self.assertEqual(keep, {"1/2/3": {"right": ["1"], "free": [["1", "2"]], "forced": [["1", "2"]]}})


class Controls(unittest.TestCase):
    def test_chosen_letters(self):
        rows = controls.chosen_letters(PREMISES, ("KPR",))
        self.assertEqual({tuple(s for s, _ in labels(x)) for row in rows for x in row}, {("K", "P", "R")})
        self.assertEqual(len({tuple(m for _, m in labels(x)) for row in rows for x in row}), 3)
        rows = controls.chosen_letters(PREMISES, ("ABC", "KPR"))
        self.assertEqual([labels(row[0])[0][0] for row in rows[:9]], [*"AAAKKKAAA"])
        self.assertEqual(controls.chosen_letters(PREMISES, orders=("012",)), calibration(PREMISES, "fixed", 1009))

    def test_one_eighth(self):
        """Đúng 16 trong 128 tiền đề được xáo chữ."""
        rows, usual = controls.partly_shuffled(PREMISES, 1009), calibration(PREMISES, "meaning", 1009)
        changed = {i // 3 for i, (a, b) in enumerate(zip(rows, usual, strict=True)) if a != b}
        self.assertEqual(len(changed), 16)
        four = controls.partly_shuffled(PREMISES, 1009, 4)
        self.assertEqual(len({i // 3 for i, (a, b) in enumerate(zip(four, usual, strict=True)) if a != b}), 4)
        self.assertTrue(all((a == b) == (i // 3 not in changed) for i, (a, b) in enumerate(zip(rows, usual))))

    def test_statement_answers(self):
        """Ở mỗi thứ tự, đáp án phải là giả thuyết suy ra được, và mỗi vị trí đúng như nhau."""
        questions = statement_questions(PREMISES[:4], ("X", "Y", "Z"), "letter")
        for k, (symbols, right, versions) in enumerate(questions):
            self.assertIn(f"\n{right}. h{k // 3}-0\n", versions[0])
        self.assertEqual({symbols.index(right) for symbols, right, _ in questions}, {0, 1, 2})

    def test_web_windows_keep_length(self):
        class Tokens:
            bos_token_id = None
            encode = staticmethod(lambda text, add_special_tokens=False: list(map(ord, text)))
        documents = {"en": ["a" * 50, "b" * 50], "vi": ["c" * 50, "d" * 50]}
        rows = controls.web_windows(Tokens, documents, [[[1] * 7, [2] * 9], [[3] * 5, [4] * 6]], 1009, 0, lambda i: i == 1)
        self.assertEqual(rows, [[[1] * 7, [2] * 9], [[98] * 5, [100] * 6]])


class Measures(unittest.TestCase):
    def test_positions(self):
        answers = [[(tuple("ABCD"), "D", "D"), (tuple("ABCD"), "A", "D")], [(tuple("ABCD"), "D", "A"), (tuple("ABCD"), "K", "A")]]
        found = scoring.positions(answers)
        self.assertEqual((found["chosen"], found["right_at"][0], found["right_at"][3]), ([25.0, 0.0, 0.0, 50.0], 0.0, 50.0))
        self.assertTrue(math.isnan(found["right_at"][1]))
        self.assertEqual((scoring.wrote(answers, "KPR"), scoring.wrote([[(tuple("XYZ"), "", "X")]], "ABC")), (25.0, 0.0))
        self.assertEqual(scoring.by_language(answers), [50.0, 0.0])

    def test_relations(self):
        """Mô hình luôn chọn 'không rõ' thì đúng hết câu không rõ và sai hết các câu khác."""
        questions = pair_questions(PREMISES[:4], ("X", "Y", "Z"), "letter")
        orders = [ORDERS[i % 2][k] for i in range(4) for k in range(3) for _ in range(3)]
        answers = [[(s, s[order.index("1")], right)] * 2 for (s, right, _), order in zip(questions, orders, strict=True)]
        found = measures.relations(answers)
        self.assertEqual(found["joint_by_relation"], {"entailed": 0.0, "neither": 100.0, "contradicted": 0.0})
        self.assertEqual(found["chosen_relation"], {"entailed": 0.0, "neither": 100.0, "contradicted": 0.0})


if __name__ == "__main__":
    unittest.main()
