"""GPTQ, và hai thuật toán dựng trên GPTQ mà nhóm viết lại theo bài báo: GPTAQ-R, LoaQ-R. Trọng số có dạng (đầu ra, đầu vào).

GPTAQ-R theo mã công bố của tác giả: hệ số alpha, ma trận P, lưới tính lại cho từng nhóm, chọn mức cắt theo |sai số|^2,4.
LoaQ-R theo Thuật toán 1 của arXiv 2509.06297v2, với hai khác biệt để so công bằng với các thuật toán còn lại: lưới theo nhóm 128
trọng số có cắt bớt hai đầu thay cho lưới theo kênh, và không đổi thứ tự cột.
"""
import copy

import torch

from .layers import GROUPS, run_and_capture, run_layer, stored_bytes, valid

WRITERS = ("self_attn.o_proj", "mlp.down_proj")  # hai ma trận ghi kết quả vào đường tắt


# ---------- lưới và một nhóm 128 cột

def grid(w, bits, power):
    """Hệ số và điểm 0 cho từng hàng của một nhóm cột. power=0: lưới min/max. power>0: thử co lưới còn 100%, 99%, ..., 21% rồi lấy
    mức có tổng |sai số|^power nhỏ nhất."""
    top = (1 << bits) - 1
    low, high = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
    width = high - low
    full = torch.where(width > 0, width / top, 1.)
    zero = (-low / full).round().clamp_(0, top)
    if not power:
        return full, zero
    scale, best = full.clone(), torch.full_like(full, torch.inf)
    for ratios in torch.arange(100, 20, -1, device=w.device, dtype=w.dtype).div_(100).split(20):
        s = ratios[:, None] * full
        error = (w / s[..., None]).round_().add_(zero[:, None]).clamp_(0, top).sub_(zero[:, None]).mul_(s[..., None])
        value, j = error.sub_(w).abs_().pow_(power).sum(-1).min(0)
        scale = torch.where(value < best, s.gather(0, j[None])[0], scale)
        best = torch.minimum(best, value)
    return scale, zero


def round_group(w, u, scale, zero, top):
    """GPTQ trong một nhóm: làm tròn từng cột, bù sai số vào các cột sau."""
    work = w.clone()
    out, errors = torch.empty_like(work), torch.empty_like(work)
    for i in range(work.shape[1]):
        x = work[:, i]
        q = ((x / scale).round() + zero).clamp_(0, top).sub_(zero).mul_(scale)
        e = (x - q) / u[i, i]
        out[:, i].copy_(q)
        errors[:, i].copy_(e)
        work[:, i + 1:].addcmul_(e[:, None], u[i, i + 1:][None, :], value=-1.)
    return out, errors


def round_group_shifted(w, u, p, scale, zero, top):
    """Như round_group, thêm số hạng P của GPTAQ."""
    work = w.clone()
    out, errors = torch.empty_like(work), torch.empty_like(work)
    move = torch.stack((-u, p), 1)
    for i in range(work.shape[1]):
        x = work[:, i].clone()
        q = ((x / scale).round_() + zero).clamp_(0, top).sub_(zero).mul_(scale)
        e = (x - q) / u[i, i]
        out[:, i] = q
        errors[:, i] = e
        if i + 1 < work.shape[1]:
            work[:, i + 1:].addmm_(torch.stack((e, x), 1), move[i, :, i + 1:])
    return out, errors


class Compiled:
    """Ghi lại các phép tính của `function` thành một CUDA graph cho mỗi kích thước rồi phát lại, nhanh hơn nhiều. Trên CPU thì gọi thẳng."""

    def __init__(self, function, graphs):
        self.function, self.graphs, self.cache = function, graphs, {}

    def __call__(self, *args, top):
        if not self.graphs or not args[0].is_cuda:
            return self.function(*args, top)
        key = args[0].shape, top
        if key not in self.cache:
            held = [v.contiguous().clone() for v in args]
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.function(*held, top)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.function(*held, top)
            self.cache[key] = held, graph, result
        held, graph, result = self.cache[key]
        for a, b in zip(held, args, strict=True):
            a.copy_(b)
        graph.replay()
        return result


def solve(w, u, p, bits, size, power, fixed_grid, plain, shifted):
    """Lượng tử hóa một ma trận. Trả về trọng số đã làm tròn, hệ số và điểm 0. fixed_grid=True: tính mọi lưới từ trọng số ban đầu."""
    if w.shape[1] % size:
        raise ValueError(f"Số cột {w.shape[1]} không chia hết cho {size}")
    top, work = (1 << bits) - 1, w.float().clone()
    starts = range(0, work.shape[1], size)
    grids = [grid(work[:, a:a + size], bits, power) for a in starts] if fixed_grid else None
    scales, zeros = [], []
    for k, a in enumerate(starts):
        b = a + size
        scale, zero = grids[k] if fixed_grid else grid(work[:, a:b], bits, power)
        if p is None:
            q, e = plain(work[:, a:b], u[a:b, a:b], scale, zero, top=top)
        else:
            q, e = shifted(work[:, a:b], u[a:b, a:b], p[a:b, a:b], scale, zero, top=top)
        work[:, a:b].copy_(q)
        if b < work.shape[1]:
            work[:, b:].addmm_(e, u[a:b, b:], alpha=-1.)
            if p is not None:
                work[:, b:].addmm_(work[:, a:b], p[a:b, b:])
        scales.append(scale)
        zeros.append(zero)
    if not torch.isfinite(work).all():
        raise ValueError("Trọng số không hữu hạn")
    return work, torch.stack(scales, 1), torch.stack(zeros, 1)


# ---------- thống kê trên câu mẫu

def grams(layer, streams):
    """E[a aᵀ] của đầu vào từng nhóm ma trận, chỉ tính token thật."""
    total, count = {}, 0
    for stream in streams:
        _, inputs = run_and_capture(layer, stream)
        mask = valid(stream[0], stream[1])
        for name, x in inputs.items():
            flat = (x * mask.unsqueeze(-1)).flatten(0, 1).float()
            total[name] = total[name].addmm_(flat.T, flat) if name in total else flat.T @ flat
        count = count + mask.sum()
    return {k: v.div_(count) for k, v in total.items()}


class Reached(Exception):
    pass


def input_of(layer, stream, name, writer):
    """Đầu vào của một nhóm ma trận trên các token thật, kèm hidden state ở đường tắt nếu là ma trận ghi. Dừng lớp ngay tại đó."""
    seen = {}

    def stop(_module, args):
        seen["x"] = args[0]
        raise Reached

    def shortcut(_module, args):
        seen["h"] = args[0]
    hooks = [layer.get_submodule(name).register_forward_pre_hook(stop)]
    if writer:
        norm = "input_layernorm" if name == WRITERS[0] else "post_attention_layernorm"
        hooks.append(layer.get_submodule(norm).register_forward_pre_hook(shortcut))
    try:
        run_layer(layer, stream)
    except Reached:
        pass
    finally:
        for h in hooks:
            h.remove()
    mask = valid(stream[0], stream[1])
    return seen["x"][mask].float(), seen["h"][mask].float() if writer else None


def moments(original, layer, full, streams, names, beta):
    """H = E[a aᵀ], D = E[(a gốc − a) aᵀ], G = E[(h gốc − h) aᵀ]. Ở ma trận ghi, LoaQ chia mỗi token cho RMS của đầu ra."""
    name, h, d, g, count = names[0], 0, 0, 0, 0
    writer = name in WRITERS and beta > 0
    w = layer.get_submodule(name).weight.float() if writer else None  # lúc này vẫn là trọng số gốc
    inverse_rms = lambda x: (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    for a, b in zip(full, streams, strict=True):
        x, hx = input_of(original, a, name, writer)
        y, hy = input_of(layer, b, name, writer)
        if writer:
            sx, sy = inverse_rms(hx + x @ w.T), inverse_rms(hy + y @ w.T)
            x, hx, y, hy = x.mul_(sx), hx.mul_(sx), y.mul_(sy), hy.mul_(sy)
            g = g + (hx - hy).T @ y
        h = h + y.T @ y
        d = d + x.sub_(y).T @ y
        count += len(y)
    return h / count, d / count, g / count if writer else None


# ---------- cả mô hình

@torch.no_grad()
def quantize(model, streams, bits, size, settings, damping, graphs):
    """Lượng tử hóa lần lượt từng lớp, sửa thẳng trọng số của `model`. Trả về số byte cần để lưu các ma trận."""
    solver, used, layers = settings["solver"], 0, model.model.layers
    plain, shifted = Compiled(round_group, graphs), Compiled(round_group_shifted, graphs)
    full = list(streams)  # hidden state của bản gốc, còn `streams` là của bản đang lượng tử hóa
    device = streams[0][0].device
    layers.to("cpu")  # chỉ giữ lớp đang làm trên GPU, để tập nhiều câu mẫu vẫn vừa bộ nhớ
    for i, layer in enumerate(layers):
        layer.to(device)
        original = copy.deepcopy(layer)
        gram = grams(layer, streams) if solver == "GPTQ" else None
        for names in GROUPS:
            target, p = {n: layer.get_submodule(n).weight.float() for n in names}, None
            if solver == "GPTQ":
                h = gram.pop(names[0])
                h.diagonal().add_(h.diagonal().mean() * damping)
                inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
                u = torch.linalg.cholesky(inverse, upper=True)
            else:
                h, d, g = moments(original, layer, full, streams, names, settings["beta"])
                h.diagonal().add_(damping * h.diagonal().mean())
                inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
                if solver == "LoaQ":  # sửa trọng số trước khi làm tròn
                    for n, w in target.items():
                        fix = settings["alpha"] * (w @ d)
                        if g is not None:
                            fix.add_(g, alpha=settings["beta"])
                        target[n] = w + fix @ inverse
                u = torch.linalg.cholesky(inverse, upper=True)
                if solver == "GPTAQ":  # sửa trong lúc làm tròn
                    p = settings["alpha"] * ((d @ u.T).triu_(1) @ u)
                del d, g
            del h, inverse
            for n in names:
                module = layer.get_submodule(n)
                if module.bias is not None:
                    raise ValueError(f"{n} có bias, chưa hỗ trợ")
                q, scale, zero = solve(target.pop(n), u, p, bits, size, settings["clip"], solver == "GPTQ", plain, shifted)
                used += stored_bytes(q, scale, zero, bits, size)
                module.weight.copy_(q)
        streams[:] = [run_layer(layer, s) for s in streams]
        if solver != "GPTQ":
            full = [run_layer(original, s) for s in full]
        layer.to("cpu")
        if i == 0 or (i + 1) % 6 == 0:
            print(f"{solver}: lớp {i + 1}/{len(layers)}", flush=True)
    layers.to(device)
    return used
