"""Các con số nằm trong lời văn của báo cáo, không phải trong bảng: mức chênh kèm khoảng tin cậy, số lần chọn D, tương quan…

Lệnh reproduce in chúng ngay dưới bảng tương ứng, cạnh số trong báo cáo.
"""
from collections import Counter, namedtuple
from statistics import correlation, mean, stdev

from .reproduce import COLUMNS, NAMES, NEW, SEEDS, SIGNAL_RUNS, SIX_SEEDS, Run, vn

# runs: các lần chạy cần có. compute: nhận kết quả của các lần chạy đó, theo đúng thứ tự, trả về chuỗi để so với report.
Fact = namedtuple("Fact", "text runs compute report")
T_95 = {2: 12.706205, 3: 4.302653, 4: 3.182446, 6: 2.570582}  # phân phối t, hai phía 95%, theo số tập câu mẫu


def sets(model, method, calibration, seeds=SEEDS):
    return [Run(model, method, calibration, seed) for seed in seeds]


def original(model):
    return [Run(model)]


def interval(changes):
    """Trung bình và khoảng tin cậy 95% theo phân phối Student t trên các tập câu mẫu."""
    middle, half = mean(changes), T_95[len(changes)] * stdev(changes) / len(changes) ** 0.5
    return f"{vn(middle)} [{vn(middle - half)}; {vn(middle + half)}]"


def gap(text, column, high, low, report):
    """`high` hơn `low` bao nhiêu điểm phần trăm ở một cột. Có khoảng tin cậy nếu số trong báo cáo có."""
    def compute(got):
        a, b = ([COLUMNS[column](r) for r in part] for part in (got[:len(high)], got[len(high):]))
        return interval([x - y for x, y in zip(a, b, strict=True)]) if "[" in report else vn(mean(a) - mean(b))
    return Fact(text, [*high, *low], compute, report)


def lowest_highest(values, digits):
    low, high = vn(min(values), digits), vn(max(values), digits)
    return low if low == high else f"{low}–{high}"


def minutes(got):
    """Báo cáo lấy khoảng của mọi lần nhóm đã chạy, kể cả lần chạy lại, nên có thể rộng hơn khoảng đo được ở đây."""
    return lowest_highest([r.quantization["seconds"] / 60 for r in got], 0) + " phút"


def size(got):
    s = got[0].quantization["size_gb"]
    return f"{vn(s['original'])} GB → {vn(s['quantized'])} GB, giữ 16 bit {vn(s['kept_16bit'])} GB"


def more_tokens(got):
    """Tập trộn có nhiều hơn tập chỉ có câu cặp bao nhiêu phần trăm token. Nửa đầu kết quả là của tập trộn."""
    mixed, pairs = (sum(r.quantization["tokens"] for r in part) for part in (got[:len(got) // 2], got[len(got) // 2:]))
    return vn(100 * (mixed / pairs - 1)) + "%"


def gains(column):
    """Xáo nhãn hơn nhãn cố định bao nhiêu điểm phần trăm, mô hình thấp nhất và cao nhất. Sáu kết quả liền nhau là của một mô hình."""
    def compute(got):
        values = [COLUMNS[column](r) for r in got]
        return lowest_highest([mean(values[i:i + 3]) - mean(values[i + 3:i + 6]) for i in range(0, len(values), 6)], 1)
    return compute


def times_d(got):
    """Số lần chọn D với prompt A/B/C/D, khi mô hình tự viết và khi ép chọn trong bốn ký hiệu."""
    free, forced = (sum(said == "D" for r in got for versions in r.answers["reading"]["A/B/C/D"][how] for said in versions) for how in ("free", "forced"))
    return f"{free} lượt, ép chọn {forced} lượt"


def instead_of_d(got):
    """Mô hình viết gì ở những câu có đáp án D."""
    asked = [r.answers["reading"]["A/B/C/D"] for r in got]
    said = Counter(x for a in asked for right, versions in zip(a["right"], a["free"], strict=True) if right == "D" for x in versions)
    return "; ".join(f"{letter} {n}" for letter, n in said.most_common(4)) + f" trong {sum(said.values()):,} lượt".replace(",", ".")


def same_place(got):
    """Trong các chữ viết nhầm, bao nhiêu chữ (A, B, C) đứng đúng vị trí mà bản gốc chọn. Kết quả đầu tiên là của bản gốc."""
    first, *rest = got
    kept = []
    for symbols in NEW:
        offered, chosen = symbols.split("/"), first.answers["pairs"][symbols]["forced"]
        for r in rest:
            for mine, usual in zip(r.answers["pairs"][symbols]["free"], chosen, strict=True):
                kept += ["ABC".index(said) == offered.index(x) for said, x in zip(mine, usual, strict=True) if said in {"A", "B", "C"}]
    return f"{vn(100 * mean(kept), 0)}%" if kept else "không có chữ viết nhầm"


def ranks(values):
    """Thứ hạng, các giá trị bằng nhau có cùng hạng trung bình."""
    return [(sum(x < v for x in values) + sum(x <= v for x in values) - 1) / 2 for v in values]


def signal_against_errors(got):
    """Tương quan hạng giữa hệ số chiếu ở lớp cuối khi đổi ký hiệu và tỷ lệ nhầm chữ, trên các bản đã lượng tử hóa."""
    kept, wrong = (ranks([COLUMNS[c](r) for r in got]) for c in ("Chiếu ký hiệu", "Nhầm chữ"))
    return vn(correlation(kept, wrong), 2) if len(set(kept)) > 1 < len(set(wrong)) else "không tính được"


def perplexity_ratio(language=None):
    """Perplexity gấp mấy lần bản gốc (kết quả đầu tiên). Ba lần chạy liền nhau là ba tập câu mẫu của một cấu hình."""
    def compute(got):
        first, rest = got[0].scores["perplexity"], got[1:]
        groups = [rest[i:i + len(SEEDS)] for i in range(0, len(rest), len(SEEDS))]
        return lowest_highest([mean(r.scores["perplexity"][x] for r in g) / first[x] for g in groups for x in ([language] if language else first)], 1) + " lần"
    return compute


def language_gap(got):
    """Accuracy tiếng Anh hơn tiếng Việt bao nhiêu, thấp nhất và cao nhất trong các bản của bảng."""
    found = {}
    for r in got:
        found.setdefault((r.run.model, r.run.method), []).append(COLUMNS["Anh"](r) - COLUMNS["Việt"](r))
    return lowest_highest([mean(v) for v in found.values()], 1)


def best(model, calibration):
    return sets(model, "best", calibration)


def per_model(make, reports):
    """Cùng một phép tính cho từng mô hình có số trong báo cáo."""
    return [make(model, f"{NAMES[model]}: ", report) for model, report in reports.items()]


FACTS = {
    "main": [
        *per_model(lambda m, name, x: gap(name + "xáo nhãn hơn nhãn cố định, JointAcc với A/B/C", "JointAcc ABC", best(m, "symbols"), best(m, "fixed"), x),
               {"qwen": "4,1 [3,1; 5,1]", "mistral": "4,3 [1,8; 6,8]", "llama": "4,4 [0,7; 8,1]"}),
        *per_model(lambda m, name, x: gap(name + "xáo nhãn hơn nhãn cố định, ép chọn với ký hiệu mới", "Ép chọn", best(m, "symbols"), best(m, "fixed"), x),
               {"qwen": "7,5 [3,7; 11,3]", "mistral": "4,7 [4,6; 4,8]", "llama": "15,2 [11,1; 19,4]"}),
        *per_model(lambda m, name, x: gap(name + "xáo nhãn hơn nhãn cố định, A/B/C đúng thứ tự nghĩa của nhãn cố định", "Thứ tự quen", best(m, "symbols"), best(m, "fixed"), x),
               {"qwen": "−3,2 [−8,1; 1,6]", "mistral": "0,8 [−0,5; 2,0]", "llama": "−1,6 [−12,2; 9,1]"}),
        Fact("Xáo nhãn hơn nhãn cố định, A/B/C ở năm thứ tự nghĩa còn lại", [r for m in ("qwen", "mistral", "llama") for r in (*best(m, "symbols"), *best(m, "fixed"))], gains("Thứ tự khác"), "5,0–5,6"),
        *per_model(lambda m, name, x: gap(name + "bản gốc hơn xáo nhãn, JointAcc với ký hiệu mới", "JointAcc mới", original(m), best(m, "symbols"), x),
               {"qwen": "6,1", "llama": "1,7"}),
        *per_model(lambda m, name, x: Fact(name + "thời gian lượng tử hóa trên RTX 5090", [*best(m, "fixed"), *best(m, "symbols")], minutes, x),
               {"qwen": "14–16 phút", "mistral": "31–37 phút", "llama": "25–28 phút"}),
        Fact("Qwen3-4B: dung lượng ước tính", best("qwen", "symbols")[:1], size, "8,0 GB → 1,8 GB, giữ 16 bit 0,8 GB")],
    "reading": [
        *per_model(lambda m, name, x: Fact(name + "nhãn cố định chọn D trong 6.372 lượt", best(m, "fixed"), times_d, x),
               {"qwen": "0 lượt, ép chọn 0 lượt", "mistral": "2 lượt, ép chọn 2 lượt", "llama": "4 lượt, ép chọn 4 lượt"}),
        Fact("Qwen3-4B: nhãn cố định viết gì khi đáp án là D", best("qwen", "fixed"), instead_of_d, "C 926; B 519; A 145 trong 1.590 lượt"),
        *per_model(lambda m, name, x: gap(name + "xáo nhãn hơn nhãn cố định, đúng khi D đúng", "Đúng khi D", best(m, "symbols"), best(m, "fixed"), x),
               {"qwen": "73,5 [71,6; 75,4]", "mistral": "48,4 [45,6; 51,3]", "llama": "36,0 [10,5; 61,5]"}),
        *per_model(lambda m, name, x: gap(name + "xáo nhãn hơn nhãn cố định, JointAcc với A/B/C/D", "Đọc ABCD", best(m, "symbols"), best(m, "fixed"), x),
               {"qwen": "11,4 [7,6; 15,1]", "mistral": "4,7 [4,2; 5,2]", "llama": "6,4 [−1,8; 14,6]"}),
        *per_model(lambda m, name, x: gap(name + "nhãn cố định hơn xáo nhãn, đúng khi A/B/C đúng", "Đúng khi ABC", best(m, "fixed"), best(m, "symbols"), x),
               {"qwen": "4,7", "mistral": "4,6"}),
        gap("Qwen3-4B: xáo nhãn chọn D nhiều hơn bản gốc", "Chọn D", best("qwen", "symbols"), original("qwen"), "11,3"),
        gap("Llama-SEA-LION-8B: xáo nhãn chọn D ít hơn bản gốc", "Chọn D", original("llama"), best("llama", "symbols"), "9,6")],
    "mixed": [
        *per_model(lambda m, name, x: Fact(name + "tập trộn nhiều token hơn tập chỉ có câu cặp", [*best(m, "mixed-symbols"), *best(m, "symbols")], more_tokens, x),
               {"qwen": "27,2%", "mistral": "36,2%", "llama": "21,1%"}),
        *per_model(lambda m, name, x: gap(name + "trộn, xáo nhãn hơn nhãn cố định, JointAcc với ký hiệu mới", "Đọc mới", best(m, "mixed-symbols"), best(m, "mixed-fixed"), x),
               {"qwen": "69,9 [67,5; 72,4]", "mistral": "27,4 [16,2; 38,7]"}),
        *per_model(lambda m, name, x: gap(name + "xáo nhãn, trộn hơn chỉ câu cặp, JointAcc với A/B/C/D", "Đọc ABCD", best(m, "mixed-symbols"), best(m, "symbols"), x),
               {"qwen": "23,4 [16,9; 29,9]", "mistral": "11,0 [9,2; 12,9]", "llama": "27,3 [19,9; 34,7]"}),
        *per_model(lambda m, name, x: gap(name + "trộn, nhãn cố định hơn xáo nhãn, JointAcc với A/B/C/D", "Đọc ABCD", best(m, "mixed-fixed"), best(m, "mixed-symbols"), x),
               {"qwen": "0,4 [−1,3; 2,1]", "mistral": "2,7 [1,0; 4,5]"}),
        *per_model(lambda m, name, x: gap(name + "bản gốc hơn trộn và xáo nhãn, JointAcc với A/B/C/D", "Đọc ABCD", original(m), best(m, "mixed-symbols"), x),
               {"qwen": "9,2", "mistral": "8,8", "llama": "15,7"})],
    "ablation": [
        gap("Qwen3-4B: ba thứ tự nghĩa hơn một thứ tự, JointAcc với A/B/C", "JointAcc ABC", sets("qwen", "default", "meaning"), sets("qwen", "default", "fixed"), "15,6"),
        *per_model(lambda m, name, x: Fact(name + "chữ viết nhầm đứng đúng vị trí bản gốc chọn, ba thứ tự nghĩa", [*original(m), *sets(m, "default", "meaning")], same_place, x),
               {"qwen": "82%", "mistral": "75%"})],
    "algorithms": [
        gap("Qwen3-4B, LoaQ-R: xáo chữ hơn A/B/C, JointAcc với ký hiệu mới", "JointAcc mới", sets("qwen", "loaq-r", "letters", SIX_SEEDS), sets("qwen", "loaq-r", "meaning", SIX_SEEDS), "11,0 [4,6; 17,3]"),
        gap("Mistral-7B, LoaQ-R: xáo chữ hơn A/B/C, JointAcc với ký hiệu mới", "JointAcc mới", sets("mistral", "loaq-r", "letters", SIX_SEEDS[:4]), sets("mistral", "loaq-r", "meaning", SIX_SEEDS[:4]), "34,9 [30,2; 39,5]"),
        gap("Qwen3-4B, GPTQ: xáo chữ kém A/B/C, JointAcc với A/B/C", "JointAcc ABC", sets("qwen", "gptq-clip", "meaning", SEEDS[:2]), sets("qwen", "gptq-clip", "letters", SEEDS[:2]), "4,2")],
    "signal": per_model(lambda m, name, x: Fact(name + "tương quan hạng giữa hai cột trên", SIGNAL_RUNS[m], signal_against_errors, x), {"mistral": "−0,96", "qwen": "−0,45"}),
    "perplexity": [
        Fact("Mistral-7B: trộn và xáo nhãn so với bản gốc, tiếng Anh", [*original("mistral"), *best("mistral", "mixed-symbols")], perplexity_ratio("en"), "1,7 lần"),
        Fact("Mistral-7B: trộn và xáo nhãn so với bản gốc, tiếng Việt", [*original("mistral"), *best("mistral", "mixed-symbols")], perplexity_ratio("vi"), "1,4 lần"),
        Fact("Llama-SEA-LION-8B: các bản 2 bit so với bản gốc", [*original("llama"), *best("llama", "fixed"), *best("llama", "symbols"), *best("llama", "mixed-symbols")], perplexity_ratio(), "2,8–3,8 lần")],
    "languages": [
        Fact("Accuracy tiếng Anh hơn tiếng Việt", [r for m in ("qwen", "mistral", "llama") for r in (*original(m), *best(m, "symbols"))], language_gap, "9,6–17,2")],
}
