"""Lượng tử hóa bằng AutoRound bản phát hành, không sửa công cụ. Phần duy nhất của nhóm là tập câu mẫu đưa vào.

Các thuật toán khác (GPTQ, GPTAQ-R, LoaQ-R, ACBQ-R) nằm ở algorithms.py và cũng gọi qua hàm quantize của mô-đun này.

Hai công thức đúng như trong thí nghiệm: "best" là công thức tài liệu AutoRound khuyên dùng cho 2 bit, "default" là mặc định.
"""
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RECIPES = {
    "best": {"recipe": "auto-round-best", "alg_configs": "auto_round_v2", "iters": 1000},
    "default": {},
}
BATCH = 8


# Ba mô hình công khai trong báo cáo, kèm đúng phiên bản đã đo.
MODELS = {
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "mistralai/Mistral-7B-Instruct-v0.3": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "aisingapore/Llama-SEA-LION-v3-8B-IT": "8c47429ff91723eb72dc2845e6d6f47ef6d49e18",
}


def locate(model, weights=True):
    """Thư mục chứa mô hình. Nếu là tên trên Hugging Face thì tải về, ba mô hình ở trên lấy đúng phiên bản đã đo."""
    if Path(model).is_dir():
        return Path(model)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", str(model)):
        raise ValueError(f"Không có thư mục mô hình {model}")
    from huggingface_hub import snapshot_download
    patterns = ["*.json", "*.jinja", "merges.txt", "tokenizer.model"] + (["model*.safetensors"] if weights else [])
    return Path(snapshot_download(str(model), revision=MODELS.get(str(model)), allow_patterns=patterns))


def open_tokenizer(folder):
    """Mở tokenizer đúng cách đã dùng trong thí nghiệm: Mistral lấy thẳng tokenizer.json, các mô hình khác dùng AutoTokenizer."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    settings = json.loads((Path(folder) / "tokenizer_config.json").read_text(encoding="utf8"))
    if settings.get("tokenizer_class") not in ("LlamaTokenizer", "LlamaTokenizerFast"):
        return AutoTokenizer.from_pretrained(str(folder))
    return PreTrainedTokenizerFast(tokenizer_file=str(Path(folder) / "tokenizer.json"),
                                   **{k: settings[k] for k in ("bos_token", "eos_token", "unk_token", "chat_template")})


def pad_id(tokenizer):
    """Token đệm khi xếp các câu dài ngắn khác nhau vào một lô. AutoRound cho kết quả khác đi nếu đổi token này.

    Llama 3 có token đệm trong bộ từ vựng nhưng tokenizer không khai báo. Mô hình không có token đệm thì dùng token kết thúc câu.
    """
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.get_vocab().get("<|finetune_right_pad_id|>", tokenizer.eos_token_id)


def encode(tokenizer, text):
    """Đưa một câu hỏi qua mẫu hội thoại của mô hình, tắt phần suy nghĩ ở những mô hình có phần này."""
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, enable_thinking=False)


def load_model(path, device=None):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    model.config.use_cache = False
    return model if device is None else model.to(device)


def stored_size(model, bits):
    """Dung lượng (GB) ước tính theo cách lưu của GPTQ: cứ 128 trọng số thêm 40 bit cho hệ số và điểm không."""
    from .solvers.layers import quantized_weights
    small = quantized_weights(model)
    rest = 2 * (sum(p.numel() for p in model.parameters()) - small) / 1e9
    return {"original": round(rest + 2 * small / 1e9, 2), "quantized": round(rest + small * (bits + 40 / 128) / 8e9, 2), "kept_16bit": round(rest, 2)}


def quantize(model_path, prompts, output, bits=2, recipe="best", iters=None, method="autoround", damping=None):
    """Lượng tử hóa mô hình theo tập câu mẫu `prompts` rồi lưu vào `output`.

    Mỗi câu mẫu là một chuỗi, hoặc một danh sách token nếu không muốn đưa qua mẫu hội thoại (dùng cho văn bản web).

    Trọng số đã làm tròn được lưu ở dạng bfloat16, mở bằng Transformers như mô hình thường. Tệp vẫn nặng bằng bản gốc.
    AutoRound chạy trong một tiến trình riêng như khi làm thí nghiệm, nên tiến trình đánh giá không bao giờ nạp công cụ này.
    """
    output, tokenizer = Path(output).resolve(), open_tokenizer(model_path)
    rows, pad = [encode(tokenizer, p) if isinstance(p, str) else list(p) for p in prompts], pad_id(tokenizer)
    if method != "autoround":
        from .algorithms import DAMPING, quantize_in_place
        model = load_model(model_path, "cuda")
        info = {"model": str(model_path), "method": method, "bits": bits, "prompts": len(rows), "longest_prompt": max(map(len, rows)),
                **quantize_in_place(model, rows, pad, method, bits, DAMPING if damping is None else damping)}
        save(model, tokenizer, output, info)
        return info
    job = {"model": str(Path(model_path).resolve()), "output": str(output), "rows": rows, "pad": pad, "bits": bits, "recipe": recipe, "iters": iters}
    with tempfile.TemporaryDirectory() as folder:
        place = Path(folder) / "job.json"
        place.write_text(json.dumps(job), encoding="utf8")
        subprocess.run([sys.executable, "-m", "label_shuffle.quantization", str(place)], check=True, cwd=Path(__file__).resolve().parents[1])
    return json.loads((output / "quantization.json").read_text(encoding="utf8"))


def run_autoround(job):
    """Phần chạy trong tiến trình riêng: lượng tử hóa bằng AutoRound rồi lưu mô hình. job: nội dung tệp mà quantize viết ra."""
    import torch
    from auto_round import AutoRound
    model_path, rows, pad, bits, recipe, iters = (job[k] for k in ("model", "rows", "pad", "bits", "recipe", "iters"))
    tokenizer = open_tokenizer(model_path)
    width = max(map(len, rows)) + 1  # AutoRound luôn che vị trí cuối của mỗi câu mẫu nên thêm một cột đệm
    data = torch.utils.data.DataLoader(
        [{"input_ids": torch.tensor(x + [pad] * (width - len(x))), "attention_mask": torch.tensor([1] * len(x) + [0] * (width - len(x)))} for x in rows],
        batch_size=BATCH, shuffle=False)
    options = dict(RECIPES[recipe])
    if iters is not None:
        options["iters"] = iters
    model = load_model(model_path)
    size, start = stored_size(model, bits), time.monotonic()
    tool = AutoRound(model, tokenizer, scheme=f"W{bits}A16", dataset=data, nsamples=len(rows), seqlen=width, device_map=0,
                     enable_torch_compile=False, **options)
    rounded, _ = tool.quantize()
    info = {"model": str(model_path), "method": "autoround", "bits": bits, "recipe": recipe, "iters": tool.quantize_config.iters, "lr": tool.quantize_config.lr,
            "prompts": len(rows), "longest_prompt": width - 1, "size_gb": size, "seconds": round(time.monotonic() - start, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    save(rounded, tokenizer, Path(job["output"]), info)


def save(model, tokenizer, output, info):
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / "quantization.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    run_autoround(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
