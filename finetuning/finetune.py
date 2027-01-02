"""Fine-tune Mistral-7B cho bài toán NLI Anh–Việt bằng LoRA. Chỉ cần cho bảng `finetuned` của lệnh reproduce.

    pip install peft==0.18.0
    python finetuning/finetune.py --output outputs/mistral-7b-nli

Cần GPU 32 GB. Mô hình cuối nằm ở <output>/merged. Bị ngắt thì chạy lại đúng lệnh đó để tiếp tục.
Thêm --check-data để chỉ viết dữ liệu và đối chiếu mã băm, chạy được trên CPU.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from label_shuffle import data
from label_shuffle.prompts import digest, question
from label_shuffle.quantization import load_model, locate, open_tokenizer

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf8"))
VIETNAMESE = (
    "Chỉ dùng thông tin trong tiền đề để đánh giá giả thuyết.\n"
    "A = chắc chắn đúng theo tiền đề\nB = chưa đủ thông tin để kết luận\nC = mâu thuẫn với tiền đề\n"
    "Tiền đề: {p}\nGiả thuyết: {h}\nChỉ trả lời bằng một chữ cái A, B hoặc C."
)


def write_set(part, tokenizer, folder, source, config=CONFIG):
    """Viết train.jsonl hoặc dev.jsonl: câu tiếng Anh dùng lời dẫn tiếng Anh, câu tiếng Việt dùng lời dẫn tiếng Việt."""
    split = "train" if part == "train" else "validation"
    numbers = json.loads((HERE / "xnli_ids.json").read_text(encoding="utf8"))[part]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{part}.jsonl"
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for n, (premise, hypothesis, label) in zip(numbers, data.xnli_rows(numbers, source, split), strict=True):
            texts = question("ABC", "letter", "012", premise[0], hypothesis[0]), VIETNAMESE.format(p=premise[1], h=hypothesis[1])
            ids = [tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=True, add_generation_prompt=True) for t in texts]
            f.write(json.dumps({"id": f"{split}-{n}", "pid": digest(premise[0]), "y": label, "ids": ids}, sort_keys=True) + "\n")
    if (got := data.sha256(path)) != config["data_sha256"][part]:
        raise ValueError(f"{path} khác dữ liệu đã dùng để fine-tune: {got}")
    print(f"{part}.jsonl: {len(numbers)} câu Anh–Việt, đúng mã băm", flush=True)


# ---------- huấn luyện

def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def logits(model, rows, pad):
    """Điểm số ngay sau token cuối của từng câu. rows: danh sách (câu, ngôn ngữ, token, nhãn)."""
    import torch
    device = model.get_input_embeddings().weight.device
    lengths = [len(x[2]) for x in rows]
    ids = torch.tensor([x[2] + [pad] * (max(lengths) - len(x[2])) for x in rows], dtype=torch.long, device=device)
    last = torch.tensor(lengths, device=device) - 1
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(rows), device=device), last]).float()


def joint_accuracy(model, rows, config):
    """Tỷ lệ câu mà mô hình chọn đúng ở cả bản tiếng Anh và bản tiếng Việt, ép chọn trong A/B/C."""
    import torch
    model.eval()
    right = torch.ones(rows[-1][0] + 1, dtype=torch.bool)
    with torch.inference_mode():
        for batch in batches(sorted(rows, key=lambda x: len(x[2])), config["training"]["eval_batch"]):
            picked = logits(model, batch, config["pad"])[:, config["labels"]].argmax(-1).tolist()
            for (i, _, _, label), choice in zip(batch, picked, strict=True):
                right[i] &= choice == label
    return float(right.double().mean())


def save(value, path):
    """Ghi ra tệp tạm rồi mới đổi tên, để bị ngắt giữa chừng cũng không hỏng tệp cũ."""
    import torch
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    os.replace(partial, path)


def train(output, base, folder, config=CONFIG, device="cuda", stop_after=None):
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    if (output / "merged" / "config.json").is_file():
        return print("Đã có", output / "merged")
    cfg, seed = config["training"], config["training"]["seed"]
    for start_from in (torch.manual_seed, random.seed, np.random.seed):
        start_from(seed)

    def read(part):
        with open(folder / f"{part}.jsonl", encoding="utf8") as f:
            return [(i, k, ids, r["y"]) for i, r in enumerate(map(json.loads, f)) for k, ids in enumerate(r["ids"])]
    rows, dev = read("train"), read("dev")
    model = load_model(base, device)
    size, accumulate = cfg["train_batch"], cfg["grad_accum"]
    total = math.ceil(len(rows) / (size * accumulate))
    checks = {math.ceil(total * k / 4) for k in (1, 2, 3, 4)}
    wrapper = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], bias="none",
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    if device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=.01)
    warm = max(1, math.ceil(.03 * total))
    # Trộn câu, rồi xếp các câu dài gần bằng nhau vào cùng một lô.
    rng, order = random.Random(seed), []
    rng.shuffle(rows)
    for bucket in batches(rows, size * accumulate * 16):
        groups = list(batches(sorted(bucket, key=lambda x: len(x[2])), size))
        rng.shuffle(groups)
        order.extend(groups)
    resume, history, done = output / "resume.pt", {}, 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(wrapper, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        history, done = state["history"], state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        print("Chạy tiếp sau bước", done, flush=True)
    else:
        history[0] = joint_accuracy(model, dev, config)
        print(f"Mô hình gốc: JointAcc trên dev {100 * history[0]:.1f}%", flush=True)
        save(get_peft_model_state_dict(wrapper), output / "best-0.pt")
    for step, group in enumerate(batches(order, accumulate), 1):
        if step <= done:
            continue
        wrapper.train()
        optimizer.zero_grad(set_to_none=True)
        for o in optimizer.param_groups:
            o["lr"] = cfg["learning_rate"] * min(step / warm, (total - step + 1) / max(1, total - warm))
        count, loss_sum = sum(map(len, group)), 0.
        for batch in group:
            target = torch.tensor([config["labels"][x[3]] for x in batch], device=device)
            loss = torch.nn.functional.cross_entropy(logits(model, batch, config["pad"]), target, reduction="sum") / count
            loss.backward()
            loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            print(f"Bước {step}/{total}, loss {float(loss_sum):.4f}", flush=True)
        if step in checks:
            score = joint_accuracy(model, dev, config)
            if score > max(history.values()):
                save(get_peft_model_state_dict(wrapper), output / f"best-{step}.pt")
            history[step] = score
            print(f"Bước {step}: JointAcc trên dev {100 * score:.1f}%", flush=True)
        if step % 50 == 0 or step in checks or step == stop_after:
            save({"step": step, "adapter": get_peft_model_state_dict(wrapper), "optimizer": optimizer.state_dict(), "history": history,
                  "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None}, resume)
        if step == stop_after:
            return None
    best = max(history, key=history.get)
    set_peft_model_state_dict(wrapper, torch.load(output / f"best-{best}.pt", map_location="cpu", weights_only=True))
    wrapper.eval()
    model.gradient_checkpointing_disable()
    merged = wrapper.merge_and_unload(safe_merge=True).eval()
    print(f"Chọn bước {best}. Sau khi gộp LoRA: JointAcc trên dev {100 * joint_accuracy(merged, dev, config):.1f}%", flush=True)
    merged.save_pretrained(output / "merged", safe_serialization=True, max_shard_size="3GB")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(Path(base) / name, output / "merged" / name)


def main():
    sys.stdout.reconfigure(encoding="utf8")  # Windows có thể mặc định dùng bảng mã không có tiếng Việt
    sys.stderr.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="thư mục làm việc; mô hình cuối nằm ở <output>/merged")
    parser.add_argument("--model", default=CONFIG["model"], help="thư mục mô hình gốc đã tải (mặc định: tải đúng phiên bản từ Hugging Face)")
    parser.add_argument("--data", type=Path, default=Path("data"), help="thư mục chứa XNLI")
    parser.add_argument("--check-data", action="store_true", help="chỉ viết và đối chiếu dữ liệu, không huấn luyện")
    args = parser.parse_args()
    base = locate(args.model, weights=not args.check_data)
    tokenizer, folder = open_tokenizer(base), args.output / "data"
    for part in ("train", "dev"):
        write_set(part, tokenizer, folder, args.data)
    if not args.check_data:
        train(args.output, base, folder)


if __name__ == "__main__":
    main()
