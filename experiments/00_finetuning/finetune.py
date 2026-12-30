"""Fine-tune Qwen3-4B hoặc Mistral-7B cho bài NLI Anh–Việt bằng LoRA, tạo hai mô hình riêng của nhóm.

    python experiments/00_finetuning/finetune.py qwen --output outputs/qwen3-4b-nli --check-data
    python experiments/00_finetuning/finetune.py qwen --output outputs/qwen3-4b-nli

Lệnh đầu chỉ viết dữ liệu và đối chiếu mã băm, chạy trên CPU. Lệnh sau huấn luyện, cần GPU 32 GB và thư viện peft.
Hàm huấn luyện nằm ở tune.py, giữ nguyên như lúc tạo hai mô hình. Bị ngắt thì chạy lại đúng lệnh đó để tiếp tục.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parents[1])]

from label_shuffle import data
from label_shuffle.prompts import digest, question
from label_shuffle.quantization import locate, open_tokenizer

IDS = json.loads((HERE / "xnli_ids.json").read_text(encoding="utf8"))
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf8"))

VIETNAMESE = (
    "Chỉ dùng thông tin trong tiền đề để đánh giá giả thuyết.\n"
    "A = chắc chắn đúng theo tiền đề\nB = chưa đủ thông tin để kết luận\nC = mâu thuẫn với tiền đề\n"
    "Tiền đề: {p}\nGiả thuyết: {h}\nChỉ trả lời bằng một chữ cái A, B hoặc C."
)


def write_set(name, part, tokenizer, folder, xnli):
    """Viết train.jsonl hoặc dev.jsonl: câu tiếng Anh dùng lời dẫn tiếng Anh, câu tiếng Việt dùng lời dẫn tiếng Việt."""
    split = "train" if part == "train" else "validation"
    numbers = IDS[part]
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{part}.jsonl", "w", encoding="utf8", newline="\n") as f:
        for n, (premise, hypothesis, label) in zip(numbers, data.xnli_rows(numbers, xnli, split), strict=True):
            texts = question("ABC", "letter", "012", premise[0], hypothesis[0]), VIETNAMESE.format(p=premise[1], h=hypothesis[1])
            ids = [tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=True, add_generation_prompt=True) for t in texts]
            f.write(json.dumps({"id": f"{split}-{n}", "pid": digest(premise[0]), "y": label, "ids": ids}, sort_keys=True) + "\n")
    got, want = data.sha256(folder / f"{part}.jsonl"), CONFIG[name]["data_sha256"][part]
    if got != want:
        raise ValueError(f"{part}.jsonl khác dữ liệu đã dùng để fine-tune {name}: {got}")
    print(f"{part}.jsonl: {len(numbers)} câu Anh–Việt, đúng mã băm", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    sys.stderr.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=CONFIG, metavar="mô_hình", help="qwen hoặc mistral")
    parser.add_argument("--output", type=Path, required=True, help="thư mục làm việc; mô hình cuối nằm ở <output>/teacher/merged")
    parser.add_argument("--model", type=Path, help="thư mục mô hình gốc đã tải (mặc định: tải đúng phiên bản từ Hugging Face)")
    parser.add_argument("--data", type=Path, default=Path("data"), help="thư mục chứa XNLI")
    parser.add_argument("--check-data", action="store_true", help="chỉ viết và đối chiếu dữ liệu, không huấn luyện")
    args = parser.parse_args()
    config = CONFIG[args.name]
    base = locate(args.model or config["model"], weights=not args.check_data)
    tokenizer, folder = open_tokenizer(base), args.output / "data"
    for part in ("train", "dev"):
        write_set(args.name, part, tokenizer, folder, args.data)
    (folder / "meta.json").write_text(json.dumps({"labels": config["labels"], "pad": config["pad"]}), encoding="utf8")
    if args.check_data:
        return
    from tune import train
    train(args.output, config["training"], str(base), "cuda", digest(json.dumps(config, sort_keys=True)), folder)


if __name__ == "__main__":
    main()
