"""Chạy mô hình lần lượt từng lớp và lấy đầu vào của các ma trận trọng số cần lượng tử hóa.

Một "stream" là hidden state của một lô câu mẫu: (hidden state, độ dài thật của từng câu, tham số của lớp).
"""
import torch

# Các ma trận trong cùng một nhóm có chung đầu vào.
GROUPS = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.o_proj",),
          ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",))


def quantized_weights(model):
    """Số trọng số được lượng tử hóa: các lớp Linear trong attention và MLP."""
    return sum(layer.get_submodule(name).weight.numel() for layer in model.model.layers for names in GROUPS for name in names)


def valid(x, lengths):
    """Mặt nạ các vị trí là token thật, bỏ phần đệm bên phải."""
    return torch.arange(x.shape[1], device=lengths.device)[None, :] < lengths[:, None]


def pad(rows, token, device):
    lengths = [len(x) for x in rows]
    ids = [x + [token] * (max(lengths) - len(x)) for x in rows]
    return torch.tensor(ids, dtype=torch.long, device=device), torch.tensor(lengths, device=device)


def start(model, rows, token, batch):
    """Đầu vào của lớp đầu tiên. Tham số của lớp phải giống hệt khi gọi mô hình bằng Transformers 4.57.3, kể cả mặt nạ nhân quả:
    thiếu mặt nạ thì PyTorch chọn cách tính attention khác và kết quả lệch."""
    from transformers.masking_utils import create_causal_mask
    if getattr(model.model, "has_sliding_layers", False):
        raise ValueError("Chỉ hỗ trợ mô hình dùng full attention ở mọi lớp")
    device, streams = model.get_input_embeddings().weight.device, []
    for i in range(0, len(rows), batch):
        ids, lengths = pad(rows[i:i + batch], token, device)
        x = model.model.embed_tokens(ids)
        cache = torch.arange(0, x.shape[1], device=device)
        positions = cache.unsqueeze(0)
        mask = create_causal_mask(config=model.model.config, input_embeds=x, attention_mask=None, cache_position=cache,
                                  past_key_values=None, position_ids=positions)
        streams.append((x, lengths, {"attention_mask": mask, "position_ids": positions, "cache_position": cache,
                                     "position_embeddings": model.model.rotary_emb(x, positions), "past_key_values": None, "use_cache": False}))
    return streams


def run_layer(layer, stream):
    x, lengths, arguments = stream
    return layer(x, **arguments), lengths, arguments


def run_and_capture(layer, stream):
    """Đầu ra của lớp, và đầu vào của từng nhóm ma trận (khóa là tên ma trận đầu tiên trong nhóm)."""
    seen = {}

    def capture(name):
        def hook(_module, args):
            seen[name] = args[0]
        return hook
    hooks = [layer.get_submodule(names[0]).register_forward_pre_hook(capture(names[0])) for names in GROUPS]
    try:
        return run_layer(layer, stream), seen
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def check_same_as_transformers(model, rows, token):
    """Chạy từng lớp phải cho kết quả trùng từng bit với Transformers. Gọi trước và sau khi lượng tử hóa."""
    ids, lengths = pad(rows[:2], token, model.get_input_embeddings().weight.device)
    expected = model.model(input_ids=ids, use_cache=False).last_hidden_state
    stream = start(model, rows[:2], token, 2)[0]
    for layer in model.model.layers:
        stream = run_layer(layer, stream)
    got, mask = model.model.norm(stream[0]), valid(ids, lengths)
    if not torch.isfinite(expected[mask]).all():
        raise ValueError("Hidden state có giá trị không hữu hạn")
    torch.testing.assert_close(got[mask], expected[mask], rtol=0, atol=0, msg=lambda text: f"Chạy từng lớp khác với Transformers. {text}")


def stored_bytes(w, scale, zero, bits, size):
    """Kiểm rằng mọi trọng số nằm đúng trên lưới `bits` bit, rồi trả về số byte cần để lưu: mã, hệ số (4 byte) và điểm 0 (1 byte)."""
    codes = (w.float().view(*scale.shape, size) / scale[..., None]).round() + zero[..., None]
    back = ((codes - zero[..., None]) * scale[..., None]).reshape(w.shape)
    if not ((codes >= 0) & (codes < 2**bits)).all() or not (scale > 0).all() or not torch.equal(back, w.float()):
        raise ValueError(f"Có trọng số không nằm trên lưới {bits} bit")
    return w.numel() * bits // 8 + 5 * scale.numel()
