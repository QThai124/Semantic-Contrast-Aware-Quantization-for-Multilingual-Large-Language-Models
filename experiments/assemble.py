"""Ráp lại một gói thí nghiệm đúng như lúc chạy, hoặc kiểm tra cả 16 gói.

    python experiments/assemble.py --check
    python experiments/assemble.py 06_letter_copying ~/NLP-Quantization-W2G

Mỗi gói lúc chạy là một thư mục tự đủ, nên mười mô-đun như common.py hay solver.py có mặt ở nhiều gói. Trong kho,
mỗi mô-đun như vậy chỉ giữ một bản ở experiments/shared. Chương trình này đọc SHA256SUMS của gói, tìm từng tệp theo
mã băm rồi chép về đúng tên cũ. Mã trong gói gọi nhau theo tên thư mục gốc, nên hãy ráp vào đúng tên ở cột "Mã gói".
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE / "shared"

# Thư mục trong kho -> mã gói dùng trong PROTOCOL.md, trong mã nguồn và trong tên thư mục lúc chạy.
CODES = {
    "01_baselines": "W2B", "02_label_order": "W2C", "03_label_order_confirm": "W2D", "04_web_text": "W2E",
    "05_letter_copying_pilot": "W2F", "06_letter_copying": "W2G", "07_belebele": "W2H", "08_other_fixes": "W2I",
    "09_autoround_default": "W2J", "10_autoround_best": "W2L", "11_loaq_acbq": "W2M", "12_four_options": "W2N",
    "13_symbol_pool": "W2O", "14_mixed_calibration": "W2P", "15_mixed_mistral": "W2Q", "16_llama": "W2R",
}
CODE_FILES = (".py", ".sh")
REWORDED = {("06_letter_copying", "PROTOCOL.md"), ("10_autoround_best", "PROTOCOL.md")}  # chỉ sửa câu chữ, đầu tệp ghi mã băm gốc


def sha(path):
    """Mã băm tính với dấu xuống dòng kiểu Linux, là kiểu của gói lúc chạy."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def locate(name):
    """Từng tệp trong SHA256SUMS: (tên, tệp tìm thấy trong kho hoặc None)."""
    folder = HERE / name
    shared = {sha(p): p for p in SHARED.iterdir() if p.is_file()}
    out = []
    for line in (folder / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        want, file = line.split(maxsplit=1)
        file = file.lstrip("*")
        own = folder / file
        if own.is_file() and (sha(own) == want or (name, file) in REWORDED):
            out.append((file, own))
        else:
            out.append((file, shared.get(want)))
    return out


def report(name):
    """Một dòng tóm tắt. Trả về False nếu thiếu tệp mã nào."""
    files = locate(name)
    missing = [f for f, p in files if p is None]
    code = [f for f in missing if f.endswith(CODE_FILES)]
    extra = f", ngoài kho: {len(missing)} tệp dữ liệu" if missing else ""
    print(f"{name} ({CODES[name]}): đủ {len(files) - len(missing)} tệp mã và tài liệu{extra}" + (f"\n  THIẾU MÃ: {', '.join(code)}" if code else ""))
    return not code


def assemble(name, target):
    target = Path(target).expanduser()
    if target.exists():
        sys.exit(f"{target} đã có. Hãy chọn thư mục chưa tồn tại.")
    missing = []
    for file, source in locate(name):
        if source is None:
            missing.append(file)
            continue
        (target / file).parent.mkdir(parents=True, exist_ok=True)
        (target / file).write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    shutil.copy(HERE / name / "SHA256SUMS", target / "SHA256SUMS")
    print(f"Đã ráp {name} vào {target}.")
    if missing:
        print(f"Còn {len(missing)} tệp dữ liệu không có trong kho:", *missing, sep="\n  ")


def main():
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    sys.stderr.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", choices=CODES, metavar="gói")
    parser.add_argument("target", nargs="?", metavar="thư_mục_đích")
    parser.add_argument("--check", action="store_true", help="kiểm tra cả 16 gói còn đủ mã, đúng mã băm lúc chạy")
    args = parser.parse_args()
    if args.check:
        sys.exit(0 if all([report(name) for name in CODES]) else 1)
    if not (args.name and args.target):
        parser.error("cần tên gói và thư mục đích, hoặc --check")
    assemble(args.name, args.target)


if __name__ == "__main__":
    main()
