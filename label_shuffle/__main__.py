"""Lệnh chung của dự án.

    python -m label_shuffle demo                       in câu mẫu trước và sau khi xáo, không cần GPU
    python -m label_shuffle data                       tải và kiểm dữ liệu XNLI, Belebele
    python -m label_shuffle quantize --model … --output …   xáo nhãn, lượng tử hóa, rồi hỏi thử
    python -m label_shuffle evaluate --model …         chấm một mô hình bất kỳ

Thêm --help sau tên lệnh để xem các tùy chọn.
"""
import argparse
import json
import sys
from pathlib import Path

from . import KINDS, POOLS, calibration, mixed_calibration, summary


def show(scores):
    """Bảng kết quả: mỗi hàng một kiểu ký hiệu trong đề."""
    print(f"\n{'Đề':<12}{'Đáp án':<11}{'Số câu':>8}{'Nhầm chữ %':>13}{'Trả lời lạc %':>16}{'JointAcc %':>13}")
    for row in scores:
        print(f"{row['task']:<12}{row['symbols']:<11}{row['questions']:>8}{row['wrong_letter']:>13.1f}{row['stray']:>16.1f}{row['joint_acc']:>13.1f}")


def run_demo(args):
    from . import demo
    demo.main()


def run_data(args):
    from . import data
    data.fetch_xnli(args.data)
    data.fetch_belebele(args.data)
    print("Đã có đủ dữ liệu, đúng mã băm:", args.data)
    for name in ("cal-1009", "cal-1031", "cal-1201", "test"):
        print(f"  {name}: {len(data.load_premises(name, args.data))} tiền đề, mỗi tiền đề ba giả thuyết, tiếng Anh và tiếng Việt")
    print(f"  Đọc hiểu để kiểm tra: {len(data.reading_test(args.data))} câu Belebele")
    if args.select:
        chosen = data.select_premises(args.select, args.seed, args.data)
        rows = data.as_premises(data.xnli_rows([n for triple in chosen for n in triple], args.data))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
        print(f"Đã chọn {len(rows)} tiền đề mới, không trùng tập nào đã dùng: {args.output}")


def evaluate_model(path, args):
    from . import data, evaluation
    from .quantization import load_model, locate, open_tokenizer
    folder = locate(path)
    model, tokenizer, scores = load_model(folder, "cuda"), open_tokenizer(folder), []
    premises = data.load_premises("test", args.data)[:args.premises]
    tasks = [("Câu cặp", evaluation.PAIR_FORMATS, lambda *f: evaluation.pair_questions(premises, *f))]
    if args.reading:
        questions = data.reading_test(args.data)[:args.premises * 3]
        tasks.append(("Đọc hiểu", evaluation.FOUR_FORMATS, lambda *f: evaluation.four_questions(questions, *f)))
    for task, formats, write in tasks:
        for name, (symbols, word) in formats.items():
            answers = evaluation.ask(model, tokenizer, write(symbols, word), word, args.batch)
            scores.append({"task": task, "symbols": name, "questions": len(answers), **summary(answers)})
    return scores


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
    pools = json.loads(args.pools.read_text(encoding="utf8")) if args.pools else POOLS
    premises = data.load_premises(args.calibration, args.data)
    if args.mixed:
        rows = mixed_calibration(premises, data.reading_set(args.seed, args.data), args.labels, args.seed, pools)
    else:
        rows = calibration(premises, args.labels, args.seed, pools)
    return [text for versions in rows for text in versions]


def run_quantize(args):
    from .quantization import locate, quantize
    if args.output.exists() and any(args.output.iterdir()):
        sys.exit(f"{args.output} đã có tệp. Hãy chọn thư mục khác.")
    if args.mixed and args.labels not in ("fixed", "symbols"):
        sys.exit("--mixed chỉ dùng được với --labels fixed hoặc symbols.")
    args.calibration = args.calibration or f"cal-{args.seed}"
    prompts = calibration_prompts(args)
    print(f"{len(prompts)} câu mẫu, nhãn '{args.labels}': {KINDS[args.labels]}\n\nCâu mẫu đầu tiên:\n{prompts[0]}\n", flush=True)
    info = quantize(locate(args.model), prompts, args.output, args.bits, args.recipe, args.iters, args.packed)
    print(f"Lượng tử hóa {args.bits} bit xong sau {info['seconds']:.0f} giây, dùng nhiều nhất {info['peak_gib']} GiB bộ nhớ GPU: {args.output}", flush=True)
    if not args.no_evaluation:
        scores = evaluate_model(args.output, args)
        show(scores)
        save_scores(args.output / "scores.json", scores)


def main():
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    sys.stderr.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(prog="python -m label_shuffle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="lệnh")

    def add(name, run, text, model=False, evaluation=False):
        p = commands.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        if model:
            p.add_argument("--model", required=True, help="thư mục mô hình hoặc tên trên Hugging Face")
        if name != "demo":
            p.add_argument("--data", type=Path, default=Path("data"), help="thư mục dữ liệu, thiếu thì tự tải về (mặc định: data)")
        if evaluation:
            p.add_argument("--premises", type=int, default=200, help="số tiền đề dùng để kiểm tra, nhiều nhất 200")
            p.add_argument("--reading", action="store_true", help="hỏi thêm câu đọc hiểu bốn đáp án")
            p.add_argument("--batch", type=int, default=16, help="số câu hỏi cùng lúc")
        return p

    add("demo", run_demo, "In câu mẫu trước và sau khi xáo nhãn, rồi chấm thử hai bản trả lời")
    p = add("data", run_data, "Tải XNLI và Belebele, kiểm mã băm, đếm các tập câu")
    p.add_argument("--select", type=int, metavar="N", help="chọn thêm N tiền đề mới từ XNLI, không trùng tập đã dùng")
    p.add_argument("--seed", type=int, default=1, help="hạt giống khi chọn tiền đề mới")
    p.add_argument("--output", type=Path, default=Path("data/new_premises.json"), help="nơi ghi các tiền đề mới")

    p = add("quantize", run_quantize, "Viết câu mẫu, lượng tử hóa bằng AutoRound, rồi hỏi thử mô hình vừa tạo", model=True, evaluation=True)
    p.add_argument("--output", type=Path, required=True, help="thư mục lưu mô hình")
    p.add_argument("--labels", choices=KINDS, default="symbols", help="cách gán nhãn câu mẫu (mặc định: symbols, tức là xáo nhãn)")
    p.add_argument("--mixed", action="store_true", help="trộn thêm 108 câu đọc hiểu vào câu mẫu")
    p.add_argument("--seed", type=int, default=1009, help="bộ câu mẫu và hạt giống xáo nhãn: 1009, 1031 hoặc 1201")
    p.add_argument("--calibration", help="tập tiền đề khác: tên trong xnli_ids.json hoặc tệp JSON (mặc định: cal-<seed>)")
    p.add_argument("--pools", type=Path, help="tệp JSON khai báo kho ký hiệu riêng")
    p.add_argument("--bits", type=int, choices=(2, 3, 4), default=2)
    p.add_argument("--recipe", choices=("best", "default"), default="best", help="công thức AutoRound (mặc định: best, khuyên dùng cho 2 bit)")
    p.add_argument("--iters", type=int, help="đổi số bước tối ưu, chỉ để chạy thử nhanh")
    p.add_argument("--packed", action="store_true", help="lưu thêm bản đóng gói, nhỏ hơn nhiều lần")
    p.add_argument("--no-evaluation", action="store_true", help="không hỏi thử sau khi lượng tử hóa")

    p = add("evaluate", run_evaluate, "Hỏi một mô hình rồi in tỷ lệ nhầm chữ, trả lời lạc và JointAcc", model=True, evaluation=True)
    p.add_argument("--output", type=Path, help="tệp JSON để lưu kết quả")

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
