"""Các thuật toán lượng tử hóa dùng để so sánh với AutoRound: GPTQ, GPTAQ-R, LoaQ-R, ACBQ-R.

Đuôi "-r" là bản nhóm cài đặt lại theo bài báo, có thể kém bản của tác giả. Phần tính toán nằm ở thư mục solvers.
Khác với AutoRound, các thuật toán này sửa thẳng trọng số của mô hình đang nằm trên GPU, lần lượt từng lớp.
"""
import gc
import random
import time

ALGORITHMS = {
    "gptq": {"solver": "GPTQ", "clip": 0},           # lưới lấy theo giá trị nhỏ nhất và lớn nhất
    "gptq-clip": {"solver": "GPTQ", "clip": 2.4},    # lưới cắt bớt hai đầu
    "gptaq-r": {"solver": "GPTAQ", "clip": 2.4, "alpha": 0.25, "beta": 0.0},
    "loaq-r": {"solver": "LoaQ", "clip": 2.4, "alpha": 0.4, "beta": 0.15},
    "acbq-r": {"solver": "ACBQ", "bins": 32, "epochs": 5, "lr": 5e-05, "kl": 10, "grid_samples": 8, "seed": 7321,
               "grid": (1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)},
}
GROUP = 128     # số trọng số dùng chung một lưới
BATCH = 4       # số câu mẫu tính cùng lúc
DAMPING = 0.01
SEED = 23005


def quantize_in_place(model, rows, pad, algorithm, bits=2, damping=DAMPING):
    """Lượng tử hóa mô hình đang ở trên GPU.

    rows: danh sách câu mẫu, mỗi câu là một danh sách token. Thứ tự câu ảnh hưởng tới kết quả vì chúng được tính theo lô.
    """
    import numpy as np
    import torch

    from .solvers import acbq, gptq, layers
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    for seed in (torch.manual_seed, random.seed, np.random.seed):
        seed(SEED)
    settings, on_gpu = ALGORITHMS[algorithm], model.device.type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    model.eval().requires_grad_(False)
    layers.check_same_as_transformers(model, rows, pad)
    begin = time.monotonic()
    with torch.no_grad():
        streams = layers.start(model, rows, pad, BATCH)
    if settings["solver"] == "ACBQ":
        used = acbq.quantize(model, streams, bits, GROUP, settings, BATCH)
    else:
        used = gptq.quantize(model, streams, bits, GROUP, settings, damping, on_gpu)
    del streams
    gc.collect()
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    seconds = time.monotonic() - begin
    layers.check_same_as_transformers(model, rows, pad)
    return {"damping": damping, "bits_per_weight": round(8 * used / layers.quantized_weights(model), 3), "seconds": round(seconds, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if on_gpu else None}
