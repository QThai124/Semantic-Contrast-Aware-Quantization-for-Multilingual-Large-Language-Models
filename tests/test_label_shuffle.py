"""Chạy: python -m unittest discover tests"""
import re
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from label_shuffle.data import IDS, READING_IDS
from label_shuffle.evaluation import first_tokens, four_questions, pair_questions
from label_shuffle.prompts import KINDS, POOLS, ROTATION, calibration, draw, mixed_calibration
from label_shuffle.quantization import pad_id
from label_shuffle.reproduce import SEEDS
from label_shuffle.scoring import stray, summary, wrong_letter

PREMISES = [
    [(f"premise {i}", [f"h{i}-{n}" for n in range(3)]), (f"tiền đề {i}", [f"g{i}-{n}" for n in range(3)])]
    for i in range(128)
]


def labels(text):
    return re.findall(r"^(\S+) = (entailed|neither|contradicted)", text, re.M)


def body(text):
    return re.search(r"Premise: .*\nHypothesis: .*\n", text)[0]


class Prompts(unittest.TestCase):
    def test_same_questions_in_every_kind(self):
        """Đổi cách viết không thêm, không bớt, không đổi nội dung câu nào."""
        base = [[body(x) for x in row] for row in calibration(PREMISES, "fixed", 1009)]
        self.assertEqual(len(base), 384)
        for kind in KINDS:
            self.assertEqual([[body(x) for x in row] for row in calibration(PREMISES, kind, 1009)], base)

    def test_fixed_kind_never_changes(self):
        seen = {tuple(labels(x)) for row in calibration(PREMISES, "fixed", 1009) for x in row}
        self.assertEqual(seen, {(("A", "entailed"), ("B", "neither"), ("C", "contradicted"))})

    def test_held_out_symbols(self):
        """X/Y/Z và 1/2/3 để dành cho đề kiểm tra."""
        self.assertFalse(set("XYZ123") & {s for symbols, _ in POOLS.values() for s in symbols})
        for kind in KINDS:
            used = {s for row in calibration(PREMISES, kind, 1031) for x in row for s, _ in labels(x)}
            self.assertFalse(set("XYZ123") & used)

    def test_symbols_and_orders_change(self):
        rows = calibration(PREMISES, "symbols", 1009)
        triples = [tuple(s for s, _ in labels(x)) for row in rows for x in row]
        self.assertGreater(len(set(triples)) / len(triples), 0.8)  # gần như câu nào cũng một bộ ký hiệu khác
        first = Counter(labels(row[0])[0][1] for row in rows)
        self.assertLessEqual(max(first.values()) - min(first.values()), 3)
        self.assertTrue(all(len({s for s, _ in labels(x)}) == 3 for row in rows for x in row))

    def test_repeatable(self):
        for kind in KINDS:
            self.assertEqual(calibration(PREMISES, kind, 1009), calibration(PREMISES, kind, 1009))
        self.assertNotEqual(calibration(PREMISES, "symbols", 1009), calibration(PREMISES, "symbols", 1031))

    def test_draws_of_the_experiments(self):
        """Vài lần rút của tập 1009 lúc thí nghiệm, để không ai vô tình đổi phép rút."""
        self.assertEqual(REAL, {k: (draw("symbols", 1009, *k)[0], ROTATION[k[0] // 3 % 3]) for k in REAL})

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            calibration(PREMISES, "abc", 1009)


READING = [(i % 4, [(f"passage {i}", f"question {i}?", [f"o{i}-{n}" for n in range(4)]), (f"đoạn {i}", f"câu hỏi {i}?", [f"p{i}-{n}" for n in range(4)])]) for i in range(108)]


class Mixed(unittest.TestCase):
    def test_size_and_shares(self):
        """276 câu cặp và 108 câu đọc hiểu, mỗi câu hai thứ tiếng, dù xáo nhãn hay không."""
        for kind in ("fixed", "symbols"):
            rows = mixed_calibration(PREMISES, READING, kind, 1009)
            self.assertEqual((len(rows), sum("Hypothesis:" in row[0] for row in rows)), (384, 276))
            self.assertTrue(all(len(row) == 2 for row in rows))

    def test_symbols_change_only_when_shuffled(self):
        new = lambda kind: sum("\nA. " not in row[0] for row in mixed_calibration(PREMISES, READING, kind, 1009) if "Hypothesis:" not in row[0])
        self.assertEqual(new("fixed"), 0)
        self.assertGreater(new("symbols"), 90)


class Questions(unittest.TestCase):
    """Cỡ của tập kiểm tra và vị trí của đáp án đúng."""

    def test_pairs(self):
        questions = pair_questions([PREMISES[i % 128] for i in range(200)], "XYZ", "letter")
        self.assertEqual(sum(len(versions) for *_, versions in questions), 3600)
        self.assertEqual(set(Counter(right for _, right, _ in questions).values()), {600})

    def test_four_options(self):
        questions = four_questions([READING[i % 108] for i in range(531)], "ABCD", "letter")
        self.assertEqual(sum(len(versions) for *_, versions in questions), 2124)
        for _, right, versions in questions[:40]:
            self.assertEqual(len(versions), 2)
            self.assertIn(right, "ABCD")


class QuestionNumbers(unittest.TestCase):
    """Kho chỉ giữ số thứ tự câu; các tập không được có câu chung."""

    def test_sets_do_not_overlap(self):
        seen = Counter(n for triples in IDS.values() for triple in triples for n in triple)
        self.assertEqual(max(seen.values()), 1)
        self.assertEqual([len(IDS[f"cal-{s}"]) for s in SEEDS] + [len(IDS["test"])], [128, 128, 128, 200])

    def test_reading_sets_do_not_overlap(self):
        self.assertEqual([int(s) for s in READING_IDS], list(SEEDS))
        seen = [n for numbers in READING_IDS.values() for n in numbers]
        self.assertEqual((len(seen), len(set(seen))), (324, 324))


class Scoring(unittest.TestCase):
    def test_kinds_of_error(self):
        self.assertTrue(wrong_letter("XYZ", "C") and stray("XYZ", "C"))
        self.assertTrue(stray("XYZ", "The") and not wrong_letter("XYZ", "The"))
        self.assertFalse(stray("XYZ", "Z") or wrong_letter("XYZ", "Z"))
        self.assertFalse(wrong_letter("ABC", "C"))

    def test_joint_needs_both_languages(self):
        both, one = [("XYZ", "X", "X")] * 2, [("XYZ", "X", "X"), ("XYZ", "Y", "X")]
        self.assertEqual(summary([both, one]), {"wrong_letter": 0, "stray": 0, "joint_acc": 50})


class Padding(unittest.TestCase):
    def test_padding_token_of_each_model(self):
        """Qwen khai báo token đệm, Llama 3 chỉ có trong bộ từ vựng, Mistral không có nên dùng token kết thúc câu."""
        def model(pad, eos, vocabulary):
            return SimpleNamespace(pad_token_id=pad, eos_token_id=eos, get_vocab=lambda: vocabulary)
        self.assertEqual(pad_id(model(151643, 151645, {})), 151643)
        self.assertEqual(pad_id(model(None, 128009, {"<|finetune_right_pad_id|>": 128004})), 128004)
        self.assertEqual(pad_id(model(None, 2, {})), 2)


@unittest.skipUnless(find_spec("torch"), "cần PyTorch")
class Reading(unittest.TestCase):
    def test_points_are_32_bit(self):
        """Hai token có điểm 20 và 20,004: bfloat16 coi là bằng nhau rồi lấy token đứng trước, số 32 bit chọn đúng token thứ hai."""
        import torch
        state = torch.tensor([1, 1 / 256], dtype=torch.bfloat16)
        head = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
        head.weight.data = torch.tensor([[20, 0], [20, 1], [1, 0]], dtype=torch.bfloat16)
        self.assertEqual(int(head(state).argmax()), 0)
        body = lambda input_ids, use_cache: SimpleNamespace(last_hidden_state=state.expand(*input_ids.shape, 2))
        model = SimpleNamespace(lm_head=head, model=body, parameters=head.parameters)
        self.assertEqual(first_tokens(model, [[5], [5, 6]], 0, 2, [0, 1]), [(1, 1, 1)] * 2)
        state[0] = torch.nan
        with self.assertRaises(ValueError):  # mô hình hỏng phải báo lỗi, không được lặng lẽ chấm 0%
            first_tokens(model, [[5]], 0, 2, [0, 1])


# (dòng, ngôn ngữ) -> (ba ký hiệu, thứ tự nghĩa); ngôn ngữ 0 là tiếng Anh, 1 là tiếng Việt.
REAL = {
    (0, 0): (("ζ", "λ", "α"), "012"),
    (0, 1): (("Gray", "Green", "Gold"), "012"),
    (1, 1): (("d", "b", "s"), "012"),
    (2, 0): (("5", "6", "4"), "012"),
    (3, 1): (("gold", "green", "blue"), "120"),
    (4, 1): (("F", "G", "O"), "120"),
    (5, 1): (("c", "g", "f"), "120"),
}

if __name__ == "__main__":
    unittest.main()
