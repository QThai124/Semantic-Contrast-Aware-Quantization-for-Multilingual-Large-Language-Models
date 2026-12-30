"""Tải XNLI và Belebele, làm sạch, rồi dựng lại đúng các tập câu đã dùng trong thí nghiệm.

Kho chỉ giữ số thứ tự câu (xnli_ids.json, belebele_ids.json), không giữ nội dung. Mỗi tệp tải về được đối chiếu SHA-256.
Tập câu trả về có dạng mà prompts.calibration nhận:

    [ [(tiền đề tiếng Anh, [ba giả thuyết]), (tiền đề tiếng Việt, [ba giả thuyết])], ... ]

Ba giả thuyết luôn theo thứ tự suy ra được, không rõ, mâu thuẫn.
"""
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from .prompts import digest

LANGUAGES = ("en", "vi")
FOLDER = Path("data")

XNLI = "facebook/xnli"
XNLI_REVISION = "b8dd5d7af51114dbda02c0e3f6133f332186418e"
XNLI_FILES = {
    "en/train-00000-of-00001.parquet": "6be63cec9ec932a5790de82caee7ee4d00e5a50ef19b79f23b740732da143424",
    "vi/train-00000-of-00001.parquet": "f0eefcc40a026d25745a8edc6080ab8200a2307f974f333af32552c323a3dddc",
    "en/validation-00000-of-00001.parquet": "42961a7b66dee147da655d78db8cbaac97b3dbcf898009acffec6cda2d80f2bf",
    "vi/validation-00000-of-00001.parquet": "ff6d6aa869a554c38e43be21be8e880e3422cbccc7cc04bd0544ff2931af6f82",
}
XNLI_LABELS = ("entailment", "neutral", "contradiction")

BELEBELE = "facebook/belebele"  # giấy phép CC BY-SA 4.0
BELEBELE_REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
BELEBELE_FILES = {
    "data/eng_Latn.jsonl": "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31",
    "data/vie_Latn.jsonl": "7c93436c0551a0a66f38e2c7ab7386accb23cced283f77300e50164105dbf88c",
}

IDS = json.loads(Path(__file__).with_name("xnli_ids.json").read_text(encoding="utf8"))
READING_IDS = json.loads(Path(__file__).with_name("belebele_ids.json").read_text(encoding="utf8"))  # vị trí trong belebele()
CALIBRATION_SEEDS = (1009, 1031, 1201)  # ba tập câu mẫu của các bảng kết quả chính


# ---------- tải và đối chiếu

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(repo, revision, files, folder):
    """Tải những tệp còn thiếu và kiểm mã băm của mọi tệp."""
    folder = Path(folder)
    for name, want in files.items():
        path = folder / name
        if not path.is_file():
            from huggingface_hub import hf_hub_download
            print(f"Tải {repo}/{name}", flush=True)
            hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=folder)
        if sha256(path) != want:
            raise ValueError(f"{path} khác bản đã dùng trong thí nghiệm. Hãy xóa tệp này rồi tải lại.")
    return folder


def fetch_xnli(folder=FOLDER, split="train"):
    return fetch(XNLI, XNLI_REVISION, {k: v for k, v in XNLI_FILES.items() if f"/{split}-" in k}, Path(folder) / "xnli")


def fetch_belebele(folder=FOLDER):
    return fetch(BELEBELE, BELEBELE_REVISION, BELEBELE_FILES, Path(folder) / "belebele")


# ---------- câu cặp NLI

def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def xnli_rows(numbers, folder=FOLDER, split="train"):
    """Các dòng XNLI theo số thứ tự: (tiền đề Anh, Việt), (giả thuyết Anh, Việt), nhãn. numbers=None là lấy tất cả."""
    import pyarrow.parquet as pq
    root, sides = fetch_xnli(folder, split), []
    for language in LANGUAGES:
        table = pq.read_table(root / language / f"{split}-00000-of-00001.parquet", columns=["premise", "hypothesis", "label"])
        sides.append((table if numbers is None else table.take(list(numbers))).to_pydict())
    en, vi = sides
    if en["label"] != vi["label"]:
        raise ValueError("Bản tiếng Anh và tiếng Việt không khớp nhãn")
    return [((clean(a), clean(b)), (clean(c), clean(d)), y)
            for a, b, c, d, y in zip(en["premise"], vi["premise"], en["hypothesis"], vi["hypothesis"], en["label"], strict=True)]


def as_premises(rows):
    """Gộp từng ba dòng cùng tiền đề, nhãn 0, 1, 2, thành một phần tử của tập câu."""
    out = []
    for i in range(0, len(rows), 3):
        block = rows[i:i + 3]
        if [y for _, _, y in block] != [0, 1, 2] or len({p[0] for p, _, _ in block}) != 1:
            raise ValueError(f"Ba dòng bắt đầu từ {i} không phải một tiền đề với đủ ba giả thuyết")
        out.append([(block[0][0][k], [h[k] for _, h, _ in block]) for k in range(len(LANGUAGES))])
    return out


def load_premises(name, folder=FOLDER):
    """Một tập có tên trong xnli_ids.json (cal-1009, cal-1031, cal-1201, dev, test...), hoặc tệp JSON tự tạo cùng dạng."""
    if name in IDS:
        return as_premises(xnli_rows([n for triple in IDS[name] for n in triple], folder))
    if not Path(name).is_file():
        raise ValueError(f"Không có tập {name!r}. Các tập có sẵn: {', '.join(IDS)}")
    return [[(premise, list(hypotheses)) for premise, hypotheses in versions] for versions in json.loads(Path(name).read_text(encoding="utf8"))]


# ---------- tự chọn tập câu mới từ XNLI

def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


class Screen:
    """Nhận ra tiền đề trùng hoặc gần trùng: giống hệt sau khi chuẩn hóa, hoặc Jaccard từ 0,85 trên các bộ ba từ liền nhau."""

    def __init__(self):
        self.exact, self.index = set(), defaultdict(list)

    def add(self, texts):
        for language, text in enumerate(texts):
            w = words(text)
            self.exact.add((language, "".join(w)))
            if len(w) >= 5:
                grams = frozenset(zip(w, w[1:], w[2:]))
                for g in self.prefix(grams):
                    self.index[language, g].append(grams)

    def seen(self, texts):
        for language, text in enumerate(texts):
            w = words(text)
            if (language, "".join(w)) in self.exact:
                return True
            if len(w) >= 5:
                grams = frozenset(zip(w, w[1:], w[2:]))
                for g in self.prefix(grams):
                    if any(len(grams & t) * 100 >= 85 * len(grams | t) for t in self.index.get((language, g), ())):
                        return True
        return False

    @staticmethod
    def prefix(grams):
        """Hai tập giống nhau từ 85% trở lên thì phần tử chung nhỏ nhất nằm trong đoạn đầu này của cả hai."""
        return sorted(grams)[:len(grams) * 15 // 100 + 1]


def select_premises(count, seed, folder=FOLDER, exclude=None):
    """Chọn thêm tiền đề từ phần train của XNLI. Trả về số thứ tự dòng, ba số cho mỗi tiền đề.

    Tiền đề phải có đủ ba loại giả thuyết, bản dịch thống nhất, ba giả thuyết khác nhau ở cả hai thứ tiếng, và không trùng
    hay gần trùng với tiền đề nào trong `exclude` (mặc định là mọi tập đã dùng). Thứ tự chọn chỉ phụ thuộc `seed`.
    """
    rows = xnli_rows(None, folder)
    taken = {n for triples in IDS.values() for triple in triples for n in triple} if exclude is None else set(exclude)
    screen, pool = Screen(), defaultdict(dict)
    for n, (premise, _, label) in enumerate(rows):
        if n in taken:
            screen.add(premise)
        else:
            pool[digest(premise[0])].setdefault(label, n)
    chosen = []
    for key in sorted(pool, key=lambda k: digest(f"{seed}-{k}")):
        group = pool[key]
        if len(group) != 3 or len({rows[n][0] for n in group.values()}) != 1 or screen.seen(rows[group[0]][0]):
            continue
        if any(len({"".join(words(rows[n][1][k])) for n in group.values()}) < 3 for k in range(len(LANGUAGES))):
            continue
        screen.add(rows[group[0]][0])
        chosen.append([group[y] for y in range(3)])
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Chỉ còn {len(chosen)} tiền đề đạt yêu cầu, cần {count}")


# ---------- câu đọc hiểu Belebele

PASSAGES_PER_SET = 96


def belebele(folder=FOLDER):
    """Câu dùng được, theo thứ tự cố định: khóa -> (phương án đúng 0–3, [(đoạn, câu hỏi, bốn phương án) Anh, Việt]).

    Bỏ câu có hai phương án trùng nhau và câu có phương án chỉ gồm một chữ hoặc số, vì dễ lẫn với ký hiệu đáp án.
    """
    root, sides = fetch_belebele(folder), []
    for name in BELEBELE_FILES:
        with open(root / name, encoding="utf8") as f:
            sides.append({(r["link"], r["question_number"]): r for r in map(json.loads, f)})
    squeeze, out = lambda s: " ".join(s.split()), {}
    for key in sorted(sides[0]):
        rows = [side[key] for side in sides]
        versions = [(squeeze(r["flores_passage"]), squeeze(r["question"]), [squeeze(r[f"mc_answer{i}"]) for i in range(1, 5)]) for r in rows]
        if all(len({o.lower() for o in v[2]}) == 4 and not any(re.fullmatch(r"[^\W_]", o) for o in v[2]) for v in versions):
            out[key] = (int(rows[0]["correct_answer_num"]) - 1, versions)
    return out


def belebele_parts(questions):
    """Chia theo đoạn văn: 288 đoạn để kiểm tra, phần còn lại để làm câu mẫu. Không đoạn nào ở cả hai bên."""
    place = {link: i for i, link in enumerate(sorted({k[0] for k in questions}, key=lambda s: digest("w2h-passage-" + s)))}
    part = lambda key: min(place[key[0]] // PASSAGES_PER_SET, 3)
    order = sorted(questions, key=lambda k: (place[k[0]], k[1]))
    return [k for k in order if part(k) < 3], [k for k in order if part(k) == 3]


def reading_test(folder=FOLDER):
    """531 câu đọc hiểu dùng để kiểm tra."""
    questions = belebele(folder)
    return [questions[k] for k in belebele_parts(questions)[0]]


def reading_set(seed, folder=FOLDER):
    """108 câu đọc hiểu làm câu mẫu cho một trong ba tập 1009, 1031, 1201. Không đoạn văn nào thuộc hai tập.

    Các câu đã được chọn sẵn trong thí nghiệm 14 (chỉ lấy câu không quá 320 token) và dùng chung cho mọi mô hình, nên kho
    giữ luôn số thứ tự của chúng.
    """
    if str(seed) not in READING_IDS:
        raise ValueError(f"Câu đọc hiểu chỉ chia sẵn cho ba tập {', '.join(READING_IDS)}")
    questions = list(belebele(folder).values())
    return [questions[n] for n in READING_IDS[str(seed)]]
