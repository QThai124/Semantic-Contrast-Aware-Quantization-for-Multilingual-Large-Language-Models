"""Đối chiếu số trong tài liệu với bảng gốc.

    python -m unittest discover tests

Lớp Numbers tính lại từ results/tables các bảng trong README.md, results/README.md và ba báo cáo riêng, cùng các mức tăng,
giảm viết trong câu, kèm khoảng tin cậy 95%. Gõ nhầm một chữ số là kiểm thử báo lỗi. Lớp Links kiểm mọi liên kết giữa các tệp.
Ngưỡng và dự đoán ghi trước thì không tính lại được từ bảng, xem PROTOCOL.md của từng thí nghiệm.
"""
import re
import sys
import unittest
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tables import (
    FOUR, KPR_SETS, LLAMA, MISTRAL, MODELS, NEW_FOUR, NEW_PAIR, PAIR, PUBLIC, QWEN, REMEDIES, ROOT, average, cause, cells, change,
    each_set, existing_methods, four_measures, interval, original, pick, remedy, table, text_loss, vn,
)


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

    def test_readme(self):
        """README.md: ký hiệu mới, đáp án D, trộn hai loại câu mẫu, mức kém bản gốc và cái giá của xáo nhãn."""
        text, rows = self.text("README.md"), self.page("README.md")
        for name, source in MODELS:
            self.check(rows, (name,), [average(source, "nli", c, arm, NEW_PAIR) for c in ("wrong", "free") for arm in ("K012", "WIDE")] + [average(source, "nli", "free", "BF16", NEW_PAIR)])
            for prompt, symbols in (("A/B/C/D", FOUR), ("Ký hiệu mới", NEW_FOUR)):
                self.check(rows, (name, prompt), ["–" if (source, arm) == (LLAMA, "MIXFIX") else average(source, "four", "free", arm, symbols) for arm in ("WIDE", "MIXFIX", "MIX", "BF16")])
        behind = [average(source, "four", "free", "BF16", FOUR) - average(source, "four", "free", "MIX", FOUR) for _, source in MODELS]
        price = [average(source, "four", "free", "MIXFIX", FOUR) - average(source, "four", "free", "MIX", FOUR) for source in (QWEN, MISTRAL)]
        right = [average(source, "four", "right4", "WIDE", FOUR) for _, source in MODELS]
        self.says(text, f"còn kém {vn(behind[0])} điểm phần trăm trên Qwen3-4B, {vn(behind[1])} trên Mistral-7B và {vn(behind[2])} trên Llama-SEA-LION-8B",
                  f"thấp hơn nhãn cố định {vn(price[0])} điểm phần trăm trên Qwen3-4B và {vn(price[1])} trên Mistral-7B",
                  f"đạt {vn(right[0])}% trên Qwen3-4B, {vn(right[1])}% trên Mistral-7B và {vn(right[2])}% trên Llama-SEA-LION-8B",
                  f"viết K, P hoặc R ở {vn(mean(cause('own', 'pubmistral', 'KPR')))}% số câu")

    def test_recommended_recipe(self):
        """results/README.md, mục 1: viết nhầm chữ và JointAcc với ký hiệu mới, JointAcc với A/B/C."""
        rows = self.page("results/README.md")
        for name, source in MODELS:
            for label, arm in self.ARMS:
                self.check(rows, (name, label), [average(source, "nli", "wrong", arm, NEW_PAIR), average(source, "nli", "free", arm, NEW_PAIR), average(source, "nli", "free", arm, PAIR)])

    def test_answer_d(self):
        """Mục 2: câu bốn đáp án A/B/C/D bình thường."""
        rows = self.page("results/README.md")
        for name, source in MODELS:
            for label, arm in self.ARMS:
                self.check(rows, (name, label), [average(source, "four", c, arm, FOUR) for c in ("chosen4", "right4", "free")])

    def test_mistral_chose_d_twice(self):
        """Kiểm số lần chọn D trước khi làm tròn tỷ lệ hiển thị trong bảng."""
        rows = pick(table("12_four_options", "four"), model="pubmistral", calibration="K012@best", symbols="ABCD")
        self.assertCountEqual([r["seed"] for r in rows], ["1009", "1031", "1201"])
        # Mỗi câu Belebele có hai vị trí đáp án đúng và hai bản Anh, Việt.
        answers_per_set = 531 * 2 * 2
        count = sum(round(float(r["chosen4"]) * answers_per_set / 100) for r in rows)
        self.assertEqual(count, 2)
        self.says(self.text("results/README.md"), f"chọn {count} lần (Mistral-7B)")

    def test_llama_chose_d_four_times(self):
        """Như trên, cho mô hình thứ ba."""
        rows = pick(table("16_llama", "four"), calibration="K012", symbols="ABCD")
        self.assertCountEqual([r["seed"] for r in rows], ["1009", "1031", "1201"])
        self.assertEqual(sum(round(float(r["chosen4"]) * 531 * 2 * 2 / 100) for r in rows), 4)
        self.says(self.text("results/README.md"), "chọn 4 lần (Llama-SEA-LION-8B)")

    def test_mixed(self):
        """Mục 3: trộn hai loại câu mẫu."""
        rows = self.page("results/README.md")
        for label, arm in self.MIXED:
            self.check(rows, (label,), four_measures(QWEN, arm))
            for name, source in MODELS[1:]:
                if (source, arm) != (LLAMA, "MIXFIX"):  # lượt này không chạy trên Llama
                    self.check(rows, (name, label), four_measures(source, arm))

    def test_bits(self):
        """Mục 3: nén 2, 3 và 4 bit."""
        rows = self.page("results/README.md")
        for label, sets, arm, bits in (("Bản gốc 16 bit", "", "BF16", "16"), ("4 bit, chữ cố định", "1", "K012", "4"), ("3 bit, chữ cố định", "3", "K012", "3"),
                                       ("3 bit, xáo nhãn", "3", "WIDE", "3"), ("2 bit, chữ cố định", "3", "K012", "2"), ("2 bit, xáo nhãn", "3", "WIDE", "2")):
            source = ("14_mixed_calibration", {"bits": bits})
            self.check(rows, (label, sets), [average(source, "nli", "wrong", arm, NEW_PAIR), average(source, "nli", "free", arm, NEW_PAIR),
                                             average(source, "nli", "free", arm, PAIR), average(source, "four", "free", arm, FOUR)])

    def test_other_remedies(self):
        """Mục 4: các cách sửa khác, LoaQ-R trên hai mô hình công khai."""
        rows = self.page("results/README.md")
        for label, arm in REMEDIES:
            verdict = [r[3] for r in rows if r[:1] == [label] and len(r) == 4]
            self.check(rows, (label,), [remedy(m, arm) for m in PUBLIC] + verdict)

    def test_existing_methods(self):
        """Mục 5: so với các cách nén hiện có, hai mô hình của nhóm."""
        rows = self.page("results/README.md")
        for label, values in existing_methods().items():
            self.check(rows, (label,), values)

    def test_side_tasks(self):
        """Mục 6: hai bài phụ, chữ cố định → kho cũ → kho A–Z."""
        rows, runs = self.page("results/README.md"), table("13_symbol_pool", "runs")
        for title, task, symbols in (("Chọn câu chắc chắn đúng", "mc", NEW_PAIR), ("Đọc hiểu Belebele", "bele", NEW_FOUR)):
            for name, model in (("Mistral-7B", "pubmistral"), ("Qwen3-4B", "pubqwen")):
                get = lambda arm, column: mean(float(r[column]) for r in pick(runs, model=model, task=task, calibration=arm, symbols=symbols))
                path = lambda column: " → ".join(vn(get(arm, column)) for arm in ("CYC", "MULTI", "MULTI26"))
                verdict = [r[5] for r in rows if r[:2] == [title, name] and len(r) == 6]
                self.check(rows, (title, name), [path("stray"), path("free"), get("BF16", "free")] + verdict)

    def test_cause_report(self):
        """results/06_letter_copying.md: vì sao phải xáo nhãn, và thuật toán nào bị."""
        text, rows = self.text("results/06_letter_copying.md"), self.page("results/06_letter_copying.md")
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
        """results/15_mixed_mistral.md: trộn hai loại câu mẫu trên Mistral-7B."""
        text, rows = self.text("results/15_mixed_mistral.md"), self.page("results/15_mixed_mistral.md")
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
        """results/16_llama.md: mô hình thứ ba, thuộc họ Llama."""
        text, rows = self.text("results/16_llama.md"), self.page("results/16_llama.md")
        for label, arm in (("Bản gốc 16 bit", "BF16"), ("2 bit, câu cặp, chữ cố định", "K012"), ("2 bit, câu cặp, xáo nhãn", "WIDE"), ("2 bit, trộn hai loại, xáo nhãn", "MIX")):
            self.check(rows, (label,), four_measures(LLAMA, arm))
            self.check(rows, (label,), [average(LLAMA, "nli", "wrong", arm, NEW_PAIR), average(LLAMA, "nli", "invalid", arm, NEW_PAIR), average(LLAMA, "four", "invalid", arm, NEW_FOUR),
                                        average(LLAMA, "four", "chosen4", arm, FOUR), average(LLAMA, "four", "right4", arm, FOUR)])
            self.check(rows, (label,), [text_loss(LLAMA, x, arm) for x in ("en", "vi")], digits=2)
        gain = change(LLAMA, "nli", "free", "WIDE", "K012", PAIR)
        self.says(text, "ký hiệu mới " + change(LLAMA, "nli", "free", "WIDE", "K012", NEW_PAIR), "hỏi bằng chính A/B/C vẫn " + gain,
                  "đọc hiểu A/B/C/D " + change(LLAMA, "four", "free", "MIX", "WIDE", FOUR))
        self.says(self.text("results/README.md"), gain.replace("+", "").replace(" [", " điểm [") + " trên Llama-SEA-LION-8B")


class Links(unittest.TestCase):
    def test_links(self):
        """Mọi liên kết tương đối trong tài liệu đều trỏ tới tệp hoặc thư mục có thật."""
        pages = [ROOT / "README.md", ROOT / "experiments" / "README.md", *(p for d in ("results", "figures", "docs") for p in sorted((ROOT / d).glob("*.md")))]
        for page in pages:
            for target in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf8")):
                if "://" not in target:
                    with self.subTest(page=page.relative_to(ROOT).as_posix(), target=target):
                        self.assertTrue((page.parent / target).exists(), f"liên kết hỏng: {target}")


if __name__ == "__main__":
    unittest.main()
