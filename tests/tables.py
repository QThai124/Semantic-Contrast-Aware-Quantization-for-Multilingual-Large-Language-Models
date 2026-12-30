"""Đọc các bảng trong results/tables và tính lại số dùng cho tài liệu, báo cáo. Hai tệp kiểm thử cùng dùng mô-đun này."""
import csv
import unittest
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
T_95 = {3: 4.302653, 4: 3.182446, 6: 2.570582}  # phân phối t, hai phía 95%, theo số bộ câu mẫu

PAIR, FOUR = ("ABC",), ("ABCD",)                       # ký hiệu quen
NEW_PAIR, NEW_FOUR = ("XYZ", "123"), ("WXYZ", "1234")  # ký hiệu không có trong câu mẫu

# Thí nghiệm có đủ bảng 2 bit của từng mô hình, và điều kiện để lấy đúng các hàng 2 bit
QWEN = ("14_mixed_calibration", {"bits": ("2", "16")})
MISTRAL = ("15_mixed_mistral", {})
LLAMA = ("16_llama", {})
MODELS = (("Qwen3-4B", QWEN), ("Mistral-7B", MISTRAL), ("Llama-SEA-LION-8B", LLAMA))
PUBLIC = ("pubqwen", "pubmistral")  # tên hai mô hình công khai trong bảng của các thí nghiệm 05–13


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
    """Thí nghiệm 06, bản gốc 16 bit."""
    return mean(float(r[column]) for r in pick(table("06_letter_copying", "runs"), family=model, bits="16", task=task, symbols=symbols))


def cause(column, model, calibration, task="nli", method="LoaQ-R", symbols=NEW_PAIR, seeds=None):
    """Thí nghiệm 06, bản 2 bit, để riêng từng bộ câu mẫu."""
    rows = pick(table("06_letter_copying", "runs"), family=model, bits="2", method=method, calibration=f"{task}-{calibration}", task=task, symbols=symbols)
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows}) if seeds is None or s in seeds]


def remedy(model, calibration, method="LoaQ-R", column="wrong"):
    """Thí nghiệm 08: so xáo nhãn với các cách sửa khác."""
    return mean(float(r[column]) for r in pick(table("08_other_fixes", "runs"), model=model, method=method, calibration=calibration, symbols=NEW_PAIR))


KPR_SETS = ("1009", "1031", "1201")  # ba bộ câu mẫu của phép thử K/P/R
REMEDIES = (("A/B/C cố định", "CYC"), ("Gấp ba số câu mẫu", "X3"), ("Tăng damping 10 lần", "DAMP10"), ("Tăng damping 100 lần", "DAMP100"),
            ("Thay nửa số câu bằng văn bản web", "TEXT"), ("Chữ lạ nhưng cố định, K/P/R", "KPR"), ("Xáo chữ ở 1/8 số câu", "MIX16"), ("Xáo chữ ở mọi câu", "MULTI"))


def existing_methods():
    """So với các cách nén hiện có, hai mô hình của nhóm: [Qwen, Mistral] cho từng cách."""
    first, meaning, web, both = table("01_baselines", "recovery"), table("03_label_order_confirm", "cells"), table("04_web_text", "cells"), ("qwen", "mistral")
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
