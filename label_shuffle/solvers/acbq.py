"""ACBQ-R: bản nhóm viết lại ACBQ (ACL 2026) theo công thức 5–12 của bài báo, vì tác giả chưa công bố mã.

Các bước: chia lớp thành nhóm một hoặc hai lớp theo entropy có điều kiện giữa hai lớp liền nhau, chọn lưới ban đầu cho từng nhóm
128 trọng số, rồi tối ưu hệ số và điểm 0 của cả nhóm lớp để đầu ra gần với bản gốc. Những chỗ bài báo không nói rõ thì nhóm tự chọn;
thông số nằm ở dòng "acbq-r" trong algorithms.py và ở phụ lục của báo cáo.
"""
import math

import torch
import torch.nn.functional as F

from .layers import GROUPS, run_and_capture, run_layer, stored_bytes, valid


def codes(w, scale, zero, top):
    """Mã đã làm tròn trừ điểm 0. Nhân với hệ số thì ra trọng số."""
    zero = zero.round().clamp(0, top)
    return ((w.view(*scale.shape, -1).float() / scale[..., None]).round() + zero[..., None]).clamp(0, top) - zero[..., None]


class Rounded(torch.autograd.Function):
    """Lượt đi làm tròn thật. Lượt về coi phép làm tròn như hàm đồng nhất (straight-through), để có gradient theo hệ số và điểm 0."""

    @staticmethod
    def forward(ctx, w, scale, zero, top):
        ctx.save_for_backward(w, scale, zero)
        ctx.top = top
        return (codes(w, scale, zero, top) * scale[..., None]).reshape_as(w).to(w.dtype)

    @staticmethod
    def backward(ctx, gradient):
        w, scale, zero = ctx.saved_tensors
        x = w.view(*scale.shape, -1).float() / scale[..., None]
        offset = zero.round().clamp(0, ctx.top)[..., None]
        raw = x.round() + offset
        inside = (raw >= 0) & (raw <= ctx.top)
        signed = raw.clamp(0, ctx.top) - offset
        gradient = gradient.reshape_as(x).float()
        return None, ((signed - x * inside) * gradient).sum(-1), -(gradient * (~inside)).sum(-1) * scale, None


# ---------- chia nhóm lớp

def conditional_entropy(x, y, bins):
    """H(Y|X) của hai hidden state, tính trên biểu đồ tần suất sau khi chuẩn hóa."""
    def place(t):
        t = t.float().flatten()
        return (((t - t.mean()) / t.std().clamp_min(1e-7) + 4) * (bins / 8)).long().clamp_(0, bins - 1)
    counts = torch.bincount(place(x) * bins + place(y), minlength=bins * bins).view(bins, bins).double()
    share = counts / counts.sum(1, keepdim=True).clamp_min(1)
    return float(-(counts * share.clamp_min(1e-30).log()).sum() / counts.sum())


@torch.no_grad()
def layer_groups(layers, probe, bins):
    """Hai lớp liền nhau vào chung một nhóm nếu entropy giữa chúng từ mức trung vị trở lên."""
    edges, previous = [], None
    for layer in layers:
        probe = [run_layer(layer, s) for s in probe]
        current = torch.cat([x[valid(x, n)][:, ::8].flatten() for x, n, _ in probe])  # lấy 1/8 số chiều cho nhẹ
        if previous is not None:
            edges.append(conditional_entropy(previous, current, bins))
        previous = current
    threshold = float(torch.tensor(edges, dtype=torch.float64).median()) if edges else 0.
    groups, i = [], 0
    while i <= len(edges):
        paired = i < len(edges) and edges[i] >= threshold
        groups.append([i, i + 1] if paired else [i])
        i += 1 + int(paired)
    return groups


# ---------- lưới ban đầu

@torch.no_grad()
def first_grid(w, energy, size, top, ratios):
    """Mức cắt cho từng nhóm trọng số, chọn theo sai số bình phương có trọng số là năng lượng của đầu vào."""
    scales, zeros, energy = [], [], energy.reshape(1, -1, size)
    for part in w.split(512):
        x = part.float().reshape(len(part), -1, size)
        low, high = x.amin(-1).clamp(max=0), x.amax(-1).clamp(min=0)
        best, scale, zero = torch.full_like(low, torch.inf), torch.ones_like(low), torch.zeros_like(low)
        for ratio in ratios:
            s = ((high - low) * ratio / top).clamp_min(1e-7)
            z = (-low * ratio / s).round().clamp(0, top)
            error = ((codes(part, s, z, top) * s[..., None] - x).square() * energy).sum(-1)
            better = error < best
            scale, zero, best = torch.where(better, s, scale), torch.where(better, z, zero), torch.minimum(best, error)
        scales.append(scale)
        zeros.append(zero)
    return torch.cat(scales), torch.cat(zeros)


@torch.no_grad()
def first_parameters(layers, probe, bits, size, ratios):
    """Hệ số và điểm 0 ban đầu của mọi ma trận trong nhóm lớp, là các biến sẽ được tối ưu."""
    out = []
    for layer in layers:
        energy, after = {}, []
        for stream in probe:
            following, inputs = run_and_capture(layer, stream)
            after.append(following)
            for name, x in inputs.items():
                energy[name] = energy.get(name, 0) + x[valid(x, stream[1])].float().square().sum(0)
        probe, parameters = after, {}
        for names in GROUPS:
            for name in names:
                module = layer.get_submodule(name)
                if module.bias is not None:
                    raise ValueError(f"{name} có bias, chưa hỗ trợ")
                scale, zero = first_grid(module.weight, energy[names[0]], size, 2**bits - 1, ratios)
                parameters[name] = scale.requires_grad_(), zero.requires_grad_()
        out.append(parameters)
    return out


# ---------- hàm mất mát

def forward(layer, x, arguments, parameters=None, top=None):
    """Tính một lớp, trả về thêm đầu ra của attention, log xác suất attention và đầu ra của MLP. Có parameters thì dùng trọng số đã làm tròn."""
    def linear(name, t):
        w = layer.get_submodule(name).weight
        return F.linear(t, w if parameters is None else Rounded.apply(w, *parameters[name], top))
    batch, length, _ = x.shape
    attention, u = layer.self_attn, layer.input_layernorm(x)
    cos, sin = (t[:, None, :, :] for t in arguments["position_embeddings"])

    def head(k):
        h = linear(f"self_attn.{k}_proj", u).view(batch, length, -1, attention.head_dim)
        norm = getattr(attention, f"{k}_norm", None)
        if norm is not None:
            h = norm(h)
        h = h.transpose(1, 2)
        if k != "v":
            r, s = h.chunk(2, -1)
            h = h * cos + torch.cat((-s, r), -1) * sin
        return h if k == "q" else h.repeat_interleave(attention.num_key_value_groups, 1)
    q, k, v = map(head, "qkv")
    scores = (q @ k.transpose(-1, -2)).float() * attention.scaling
    future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
    log_share = scores.masked_fill(future, -1.e9).log_softmax(-1)
    h = (log_share.exp().to(v.dtype) @ v).transpose(1, 2).reshape(batch, length, -1)
    attended = linear("self_attn.o_proj", h)
    middle = x + attended
    f = layer.post_attention_layernorm(middle)
    mlp = linear("mlp.down_proj", layer.mlp.act_fn(linear("mlp.gate_proj", f)) * linear("mlp.up_proj", f))
    return middle + mlp, attended, log_share, mlp


def loss(layers, parameters, full, stream, top, kl):
    """Sai số của attention, xác suất attention và MLP ở từng lớp, cộng sai số của đầu ra cả nhóm lớp."""
    t, lengths, arguments = full
    x, total = stream[0], 0.
    mask = valid(x, lengths)
    count = mask.sum()
    mse = lambda a, b: ((a.float() - b.float()).square().mean(-1) * mask).sum() / count
    for layer, p in zip(layers, parameters, strict=True):
        with torch.no_grad():
            t, attended, log_share, mlp = forward(layer, t, arguments)
        x, attended_q, log_share_q, mlp_q = forward(layer, x, arguments, p, top)
        divergence = (log_share.exp() * (log_share - log_share_q)).sum(-1).mean(1)
        total = total + mse(attended, attended_q) + kl * (divergence * mask).sum() / count + mse(mlp, mlp_q)
    return total / len(layers) + mse(t, x)


def fit(layers, parameters, full, streams, bits, settings):
    pairs = [pair for p in parameters for pair in p.values()]
    variables = [v for pair in pairs for v in pair]
    adam = torch.optim.Adam(variables, lr=settings["lr"], foreach=False)
    order, total = torch.Generator().manual_seed(settings["seed"]), 0.
    for _ in range(settings["epochs"]):
        for i in torch.randperm(len(full), generator=order).tolist():
            adam.zero_grad(set_to_none=True)
            value = loss(layers, parameters, full[i], streams[i], 2**bits - 1, settings["kl"])
            value.backward()
            torch.nn.utils.clip_grad_norm_(variables, 1., error_if_nonfinite=True)
            adam.step()
            with torch.no_grad():
                for scale, zero in pairs:
                    scale.clamp_(min=1.e-7)
                    zero.clamp_(0, 2**bits - 1)
            total = total + value.detach()
    if not math.isfinite(float(total)):
        raise ValueError("Hàm mất mát của ACBQ-R không hữu hạn")


# ---------- cả mô hình

@torch.no_grad()
def write(layer, parameters, bits, size):
    """Ghi trọng số đã làm tròn vào lớp. Trả về số byte cần để lưu."""
    used = 0
    for name, (scale, zero) in parameters.items():
        w, zero = layer.get_submodule(name).weight, zero.round().clamp(0, 2**bits - 1)
        value = (codes(w, scale, zero, 2**bits - 1) * scale[..., None]).view_as(w)
        used += stored_bytes(value, scale, zero, bits, size)
        w.copy_(value)
    return used


def quantize(model, streams, bits, size, settings, batch):
    """Tối ưu xong một nhóm lớp mới sang nhóm sau, sửa thẳng trọng số của `model`. Trả về số byte cần để lưu các ma trận."""
    layers, probe, used = model.model.layers, settings["grid_samples"] // batch, 0
    full = list(streams)  # hidden state của bản gốc, còn `streams` là của bản đang lượng tử hóa
    for group in layer_groups(layers, streams[:probe], settings["bins"]):
        print("ACBQ: lớp", *(i + 1 for i in group), "/", len(layers), flush=True)
        blocks = [layers[i] for i in group]
        parameters = first_parameters(blocks, full[:probe], bits, size, settings["grid"])
        fit(blocks, parameters, full, streams, bits, settings)
        with torch.no_grad():
            for layer, p in zip(blocks, parameters, strict=True):
                full = [run_layer(layer, s) for s in full]  # bản gốc đi trước khi lớp này bị làm tròn
                used += write(layer, p, bits, size)
                streams[:] = [run_layer(layer, s) for s in streams]
    return used
