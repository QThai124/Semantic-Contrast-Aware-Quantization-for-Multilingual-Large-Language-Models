"""Đọc các bảng trong results/tables và tính lại số dùng trong báo cáo và README. Hai tệp kiểm thử cùng dùng mô-đun này."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
T_95 = {3: 4.302653, 4: 3.182446, 6: 2.570582}  # phân phối t, hai phía 95%, theo số tập câu mẫu

PAIR, FOUR = ("ABC",), ("ABCD",)                       # ký hiệu quen
NEW_PAIR, NEW_FOUR = ("XYZ", "123"), ("WXYZ", "1234")  # ký hiệu không có trong câu mẫu

# Thư mục bảng của từng mô hình, và điều kiện để lấy đúng các hàng 2 bit
QWEN = ("qwen", {"bits": ("2", "16")})
MISTRAL = ("mistral", {})
LLAMA = ("llama", {})
MODELS = (("Qwen3-4B", QWEN), ("Mistral-7B", MISTRAL), ("Llama-SEA-LION-8B", LLAMA))
PUBLIC = ("pubqwen", "pubmistral")  # tên hai mô hình công khai trong các bảng còn lại
ALL = (*PUBLIC, "pubsealion")


# ---------- đọc bảng và tính lại

def table(*name):
    """table("ablation") hoặc table("qwen", "nli")."""
    with open(TABLES.joinpath(*name).with_suffix(".csv"), encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, **where):
    """Các hàng có mọi cột đúng như đã nêu."""
    found = [r for r in rows if all(r[k] in v if isinstance(v, tuple) else r[k] == v for k, v in where.items())]
    if not found:
        raise AssertionError(f"bảng gốc không có hàng {where}")
    return found


def average(source, name, column, calibration, symbols, **where):
    """Trung bình trên các tập câu mẫu và các bộ ký hiệu đã chọn."""
    folder, base = source
    return mean(float(r[column]) for r in pick(table(folder, name), calibration=calibration, symbols=symbols, **{**base, **where}))


def each_set(source, name, column, calibration, symbols, **where):
    """Như trên nhưng để riêng từng tập câu mẫu, theo thứ tự seed."""
    folder, base = source
    rows = pick(table(folder, name), calibration=calibration, symbols=symbols, **{**base, **where})
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows})]


def text_loss(source, language, calibration):
    """Perplexity trên văn bản web, trung bình ba tập câu mẫu."""
    return mean(float(r["perplexity"]) for r in pick(table(source[0], "text"), calibration=calibration, language=language))


def cause(column, model, calibration, task="nli", method="LoaQ-R", symbols=NEW_PAIR, seeds=None):
    """GPTQ, GPTAQ-R, LoaQ-R 2 bit với chữ cố định A/B/C, K/P/R hoặc xáo chữ, để riêng từng tập câu mẫu."""
    rows = pick(table("letter_copying"), family=model, bits="2", method=method, calibration=f"{task}-{calibration}", task=task, symbols=symbols)
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows}) if seeds is None or s in seeds]


def remedy(model, calibration, method="LoaQ-R", column="wrong"):
    """So xáo nhãn với các cách khắc phục khác, và hai thuật toán GPTQ, ACBQ-R."""
    return mean(float(r[column]) for r in pick(table("other_fixes"), model=model, method=method, calibration=calibration, symbols=NEW_PAIR))


def detail(column, model, calibration, symbols):
    """Câu cặp với nhãn cố định hoặc xáo nhãn, để riêng từng tập câu mẫu."""
    rows = pick(table("pairs_detail"), model=model, calibration=calibration, symbols=symbols)
    return [mean(float(r[column]) for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows})]


KPR_SETS = ("1009", "1031", "1201")  # ba tập câu mẫu của phép thử K/P/R
REMEDIES = ("CYC", "X3", "DAMP10", "DAMP100", "TEXT", "KPR", "MIX16", "MULTI")  # theo thứ tự dòng của bảng trong báo cáo


# ---------- cách viết số trong tài liệu

def vn(x, digits=1, sign=False):
    """Dấu phẩy thập phân, dấu trừ thật."""
    s = f"{x:.{digits}f}"
    s = s[1:] if float(s) == 0 and s.startswith("-") else s
    return ("+" if sign and not s.startswith("-") else "") + s.replace(".", ",").replace("-", "−")


def interval(new, old):
    """Mức đổi trên cùng các tập câu mẫu, kèm khoảng tin cậy 95%: +27,3 [+19,9; +34,7]."""
    d = [a - b for a, b in zip(new, old, strict=True)]
    m, h = mean(d), T_95[len(d)] * stdev(d) / len(d) ** 0.5
    return f"{vn(m, sign=True)} [{vn(m - h, sign=True)}; {vn(m + h, sign=True)}]"


def change(source, name, column, new, old, symbols):
    return interval(each_set(source, name, column, new, symbols), each_set(source, name, column, old, symbols))


def cells(line):
    """Các ô của một hàng bảng Markdown, bỏ chữ đậm và dấu %."""
    return [c.strip().replace("*", "").rstrip("%").strip() for c in line.strip().strip("|").split("|")]
