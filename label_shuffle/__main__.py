"""Lệnh chung của dự án.

    python -m label_shuffle reproduce main                  chạy lại một bảng của báo cáo
    python -m label_shuffle quantize --model … --output …   chạy một cấu hình riêng: viết câu mẫu, lượng tử hóa, đánh giá
    python -m label_shuffle evaluate --model …              đánh giá một mô hình có sẵn

Dữ liệu và mô hình được tải tự động ở lần chạy đầu. Thêm --help sau tên lệnh để xem các tùy chọn.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .algorithms import ALGORITHMS
from .prompts import KINDS, calibration, mixed_calibration


def show(scores):
    """Bảng kết quả: mỗi hàng một kiểu ký hiệu trong đề."""
    print(f"\n{'Đề':<12}{'Đáp án':<11}{'Số câu':>8}{'Nhầm chữ %':>13}{'Trả lời lạc %':>16}{'JointAcc %':>13}")
    for row in scores:
        print(f"{row['task']:<12}{row['symbols']:<11}{row['questions']:>8}{row['wrong_letter']:>13.1f}{row['stray']:>16.1f}{row['joint_acc']:>13.1f}")
    for row in scores:
        if row["symbols"] == "A/B/C/D":
            print(f"Đáp án D: được chọn ở {row['chosen'][3]:.1f}% số câu; khi D đúng, mô hình trả lời đúng {row['right_at'][3]:.1f}%.")


def evaluate_model(path, args):
    from . import data, measures
    from .quantization import load_model, locate, open_tokenizer
    folder = locate(path)
    model, tokenizer = load_model(folder, "cuda"), open_tokenizer(folder)
    tasks = {"Câu cặp": measures.pairs(model, tokenizer, data.load_premises("test", args.data)[:args.premises], args.batch)}
    if args.reading:
        tasks["Đọc hiểu"] = measures.reading(model, tokenizer, data.reading_test(args.data)[:args.premises * 3], args.batch)
    return [{"task": task, "symbols": symbols, **row} for task, rows in tasks.items() for symbols, row in rows.items()]


def save_scores(path, scores):
    path.write_text(json.dumps(scores, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print("\nĐã lưu", path)


def run_evaluate(args):
    scores = evaluate_model(args.model, args)
    show(scores)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_scores(args.output, scores)


def calibration_prompts(args):
    """Danh sách câu mẫu theo các tùy chọn của lệnh quantize."""
    from . import data
    premises = data.load_premises(f"cal-{args.seed}", args.data)
    if args.mixed:
        rows = mixed_calibration(premises, data.reading_set(args.seed, args.data), args.labels, args.seed)
    else:
        rows = calibration(premises, args.labels, args.seed)
    return [text for versions in rows for text in versions]


def run_quantize(args):
    from .quantization import locate, quantize
    if args.output.exists() and any(args.output.iterdir()):
        sys.exit(f"{args.output} đã có tệp. Hãy chọn thư mục khác.")
    if args.mixed and args.labels not in ("fixed", "symbols"):
        sys.exit("--mixed chỉ dùng được với --labels fixed hoặc symbols.")
    prompts = calibration_prompts(args)
    print(f"{len(prompts)} câu mẫu, nhãn '{args.labels}': {KINDS[args.labels]}\n\nCâu mẫu đầu tiên:\n{prompts[0]}\n", flush=True)
    info = quantize(locate(args.model), prompts, args.output, args.bits, args.recipe, args.iters, args.method, args.damping)
    print(f"Lượng tử hóa {args.bits} bit xong sau {info['seconds']:.0f} giây, dùng nhiều nhất {info['peak_gib']} GiB bộ nhớ GPU: {args.output}", flush=True)
    scores = evaluate_model(args.output, args)
    show(scores)
    save_scores(args.output / "scores.json", scores)


def prepare_memory():
    """Hai tùy chọn bộ nhớ đã dùng khi làm thí nghiệm, chỉ có trên Linux.

    Thiếu chúng thì khi hỏi các câu dài ngắn khác nhau, bộ đệm của PyTorch phình to hơn bộ nhớ GPU. Trên WSL, phần thừa bị đẩy sang
    RAM mà không báo lỗi, nên chạy chậm đi nhiều lần. Cách cấp phát này mở nhiều tệp cùng lúc nên cần nâng giới hạn số tệp.
    """
    if sys.platform == "linux":
        import resource
        # PyTorch 2.9.1 báo rằng tên này đã cũ, nhưng chưa đọc tên mới (PYTORCH_ALLOC_CONF).
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        most = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        resource.setrlimit(resource.RLIMIT_NOFILE, (most, most))


def main():
    prepare_memory()
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    sys.stderr.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(prog="python -m label_shuffle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="lệnh")

    def add(name, run, text):
        p = commands.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        p.add_argument("--model", required=True, help="thư mục mô hình hoặc tên trên Hugging Face")
        p.add_argument("--data", type=Path, default=Path("data"), help="thư mục dữ liệu, thiếu thì tự tải về (mặc định: data)")
        p.add_argument("--premises", type=int, default=200, help="số tiền đề dùng để kiểm tra, nhiều nhất 200")
        p.add_argument("--reading", action="store_true", help="hỏi thêm câu đọc hiểu bốn đáp án")
        p.add_argument("--batch", type=int, default=16, help="số câu hỏi cùng lúc")
        return p

    p = add("quantize", run_quantize, "Viết câu mẫu, lượng tử hóa, rồi đánh giá mô hình vừa tạo")
    p.add_argument("--output", type=Path, required=True, help="thư mục lưu mô hình")
    p.add_argument("--labels", choices=KINDS, default="symbols", help="cách gán nhãn câu mẫu (mặc định: symbols, tức là xáo nhãn)")
    p.add_argument("--mixed", action="store_true", help="trộn thêm 108 câu đọc hiểu vào câu mẫu")
    p.add_argument("--seed", type=int, choices=(1009, 1031, 1201), default=1009, help="tập câu mẫu và seed xáo nhãn (mặc định: 1009)")
    p.add_argument("--bits", type=int, choices=(2, 3, 4), default=2)
    p.add_argument("--method", choices=("autoround", *ALGORITHMS), default="autoround", help="thuật toán lượng tử hóa (mặc định: autoround)")
    p.add_argument("--damping", type=float, help="damping của GPTQ, GPTAQ-R và LoaQ-R (mặc định: 0.01)")
    p.add_argument("--recipe", choices=("best", "default"), default="best", help="công thức AutoRound (mặc định: best, khuyên dùng cho 2 bit)")
    p.add_argument("--iters", type=int, help="đổi số bước tối ưu, chỉ để chạy thử nhanh")

    p = add("evaluate", run_evaluate, "Đánh giá một mô hình: tỷ lệ nhầm chữ, trả lời lạc và JointAcc")
    p.add_argument("--output", type=Path, help="tệp JSON để lưu kết quả")

    from . import reproduce
    tables = "\n".join(f"  {name:<14}{table.title}" for name, table in reproduce.TABLES.items())
    p = commands.add_parser("reproduce", help="Chạy lại một bảng của báo cáo rồi in số đo cạnh số trong báo cáo", formatter_class=argparse.RawDescriptionHelpFormatter,
                            description="Chạy lại một bảng của báo cáo. Bị ngắt thì gọi lại để chạy tiếp.\n\nCác bảng:\n" + tables)
    p.set_defaults(run=reproduce.main)
    p.add_argument("table", choices=reproduce.TABLES, metavar="bảng")
    p.add_argument("--list", action="store_true", help="chỉ liệt kê các lần chạy và in phần đã có")
    p.add_argument("--only", nargs="+", choices=reproduce.MODELS, help="chỉ chạy các mô hình này")
    p.add_argument("--seeds", nargs="+", type=int, help="chỉ chạy các tập câu mẫu này")
    p.add_argument("--model", action="append", default=[], metavar="TÊN=THƯ_MỤC", help="dùng mô hình ở thư mục khác, ví dụ mistral-nli=outputs/mistral-7b-nli/merged")
    p.add_argument("--data", type=Path, default=Path("data"), help="thư mục dữ liệu, thiếu thì tự tải về (mặc định: data)")
    p.add_argument("--output", type=Path, default=Path("outputs/reproduce"), help="nơi lưu kết quả từng lần chạy")
    p.add_argument("--batch", type=int, default=12, help="số câu hỏi cùng lúc")
    p.add_argument("--premises", type=int, help="chạy thử: chỉ hỏi chừng này tiền đề, kết quả lưu ở thư mục con trial")
    p.add_argument("--prompts", type=int, help="chạy thử: chỉ dùng chừng này câu mẫu")
    p.add_argument("--iters", type=int, help="chạy thử: số bước của AutoRound")
    p.add_argument("--run-one", help=argparse.SUPPRESS)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
