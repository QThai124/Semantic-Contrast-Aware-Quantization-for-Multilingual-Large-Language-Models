"""Lượng tử hóa bằng AutoRound bản phát hành, không sửa công cụ. Phần duy nhất của nhóm là tập câu mẫu đưa vào.

Hai công thức đúng như trong thí nghiệm: "best" là công thức tài liệu AutoRound khuyên dùng cho 2 bit, "default" là mặc định.
"""
import json
import re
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
    return tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id


def encode(tokenizer, text):
    """Đưa một câu hỏi qua mẫu hội thoại của mô hình, tắt phần suy nghĩ ở những mô hình có phần này."""
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, enable_thinking=False)


def load_model(path, device=None):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    model.config.use_cache = False
    return model if device is None else model.to(device)


def quantize(model_path, prompts, output, bits=2, recipe="best", iters=None, packed=False):
    """Lượng tử hóa mô hình theo tập câu mẫu `prompts` (danh sách chuỗi) rồi lưu vào `output`.

    Mặc định lưu trọng số đã làm tròn ở dạng bfloat16: mở bằng Transformers như mô hình thường, đúng cách nhóm đo, nhưng tệp
    vẫn nặng bằng bản gốc. packed=True lưu thêm bản đóng gói thật ở output/packed; bản đó cần cài auto-round để mở.
    """
    import torch
    from auto_round import AutoRound

    output, tokenizer = Path(output), open_tokenizer(model_path)
    rows, pad = [encode(tokenizer, p) for p in prompts], pad_id(tokenizer)
    width = max(map(len, rows)) + 1  # AutoRound luôn che vị trí cuối của mỗi câu mẫu nên thêm một cột đệm
    data = torch.utils.data.DataLoader(
        [{"input_ids": torch.tensor(x + [pad] * (width - len(x))), "attention_mask": torch.tensor([1] * len(x) + [0] * (width - len(x)))} for x in rows],
        batch_size=BATCH, shuffle=False)
    options = dict(RECIPES[recipe])
    if iters is not None:
        options["iters"] = iters
    model, start = load_model(model_path), time.monotonic()
    tool = AutoRound(model, tokenizer, scheme=f"W{bits}A16", dataset=data, nsamples=len(rows), seqlen=width, device_map=0,
                     enable_torch_compile=False, **options)
    rounded, _ = tool.quantize()
    info = {"model": str(model_path), "bits": bits, "recipe": recipe, "iters": tool.quantize_config.iters, "lr": tool.quantize_config.lr,
            "prompts": len(rows), "longest_prompt": width - 1, "seconds": round(time.monotonic() - start, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    output.mkdir(parents=True, exist_ok=True)
    if packed:
        tool.save_quantized(str(output / "packed"), format="auto_round", inplace=False)
        tokenizer.save_pretrained(output / "packed")
    rounded.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / "quantization.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    return info


def weight_levels(path, group=128):
    """Số giá trị khác nhau nhiều nhất trong một nhóm trọng số của các lớp chiếu. Bản 2 bit phải cho không quá 4."""
    import torch
    most = 0
    for name, weight in load_model(path).named_parameters():
        if name.endswith("_proj.weight"):
            x = weight.detach().float().reshape(-1, group).sort(1).values
            most = max(most, int((x[:, 1:] != x[:, :-1]).sum(1).max()) + 1)
    return most
