"""Các phép đo của báo cáo: chấm đủ một mô hình, thay đổi của hidden state, perplexity trên văn bản web."""
import math

from . import scoring
from .evaluation import FOUR_FORMATS, ORDERS, PAIR_FORMATS, answer_tokens, ask, four_questions, pair_questions, statement_questions
from .prompts import MEANINGS, question
from .quantization import encode, pad_id

WORDS = (("yes", "maybe", "no"), "word")
SIGNAL_PREMISES = 32
BLOCKS, BLOCK_SIZE = 128, 2048


def score(model, tokenizer, questions, word, batch=16, keep=None, name=None):
    """Mọi con số của một bộ câu hỏi, gồm cả cách chấm ép chọn. keep: nơi ghi lại câu trả lời của từng câu, dưới tên `name`."""
    answers, forced, begun = ask(model, tokenizer, questions, word, batch)
    if keep is not None:
        written = lambda rows: [[said for _, said, _ in versions] for versions in rows]
        keep[name] = {"right": [versions[0][2] for versions in answers], "free": written(answers), "forced": written(forced)}
    from_start = scoring.share(not b or scoring.stray(offered, said) for versions, marks in zip(answers, begun) for (offered, said, _), b in zip(versions, marks))
    return answers, {"questions": len(answers), **scoring.summary(answers), "stray_from_start": from_start,
                     "forced_joint_acc": scoring.summary(forced)["joint_acc"], **scoring.positions(answers), "by_language": scoring.by_language(answers)}


def relations(answers):
    """JointAcc theo quan hệ đúng của câu cặp, và mô hình chọn quan hệ nào bao nhiêu. Dùng thứ tự câu của pair_questions."""
    names = [m.split()[0] for m in MEANINGS]
    picked = [ORDERS[k // 9 % 2][k % 9 // 3][offered.index(said)] if said in offered else None
              for k, versions in enumerate(answers) for offered, said, _ in versions]
    return {"joint_by_relation": {name: scoring.summary(answers[n::3])["joint_acc"] for n, name in enumerate(names)},
            "chosen_relation": {name: scoring.share(x == str(n) for x in picked) for n, name in enumerate(names)}}


def pairs(model, tokenizer, premises, batch=16, words=False, keep=None):
    """Câu cặp NLI với ba bộ ký hiệu. words=True hỏi thêm yes/maybe/no, chỉ một thứ tự nghĩa."""
    out = {}
    for name, (symbols, word) in PAIR_FORMATS.items():
        answers, row = score(model, tokenizer, pair_questions(premises, symbols, word), word, batch, keep, name)
        out[name] = {**row, **relations(answers), "wrote_ABC": scoring.wrote(answers, "ABC"), "wrote_KPR": scoring.wrote(answers, "KPR")}
    if words:
        symbols, word = WORDS
        questions = [(symbols, symbols[n], [question(symbols, word, "012", p, h[n]) for p, h in versions]) for versions in premises for n in range(3)]
        answers, row = score(model, tokenizer, questions, word, batch, keep, "yes/maybe/no")
        out["yes/maybe/no"] = {**row, "wrote_ABC": scoring.wrote(answers, "ABC"), "capitalized": scoring.capitalized(answers)}
    return out


def reading(model, tokenizer, questions, batch=16, keep=None):
    return {name: score(model, tokenizer, four_questions(questions, *f), f[1], batch, keep, name)[1] for name, f in FOUR_FORMATS.items()}


def statements(model, tokenizer, premises, batch=16, keep=None):
    return {name: score(model, tokenizer, statement_questions(premises, *f), f[1], batch, keep, name)[1] for name, f in PAIR_FORMATS.items()}


# ---------- thay đổi của hidden state

def last_states(model, rows, pad, batch=12):
    """Hidden state ở vị trí trả lời, sau từng lớp: [câu, lớp, chiều]."""
    import torch
    out, order = None, sorted(range(len(rows)), key=lambda i: len(rows[i]))
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            sizes = torch.tensor([len(rows[i]) for i in part], device=device)
            ids = torch.tensor([rows[i] + [pad] * (int(sizes.max()) - len(rows[i])) for i in part], device=device)
            states = model.model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
            x = torch.stack([h[torch.arange(len(part), device=device), sizes - 1] for h in states], 1).float().cpu()
            out = torch.zeros(len(rows), *x.shape[1:]) if out is None else out
            out[part] = x
    return out


def changes(model, tokenizer, premises):
    """Hidden state đổi bao nhiêu khi đề đổi đúng một thứ: ký hiệu đáp án (A/B/C thành X/Y/Z hoặc 1/2/3), hoặc giả thuyết (suy ra
    được thành mâu thuẫn).
    """
    chosen, pad = premises[::2][:SIGNAL_PREMISES], pad_id(tokenizer)

    def states(name, relations=(0, 1, 2)):
        symbols, word = PAIR_FORMATS[name]
        lead, _ = answer_tokens(tokenizer, symbols, word)
        return last_states(model, [encode(tokenizer, question(symbols, word, "012", p, h[n])) + lead
                                   for versions in chosen for n in relations for p, h in versions], pad)
    # Mỗi nhóm câu đi qua mô hình riêng, như trong thí nghiệm: chia lô khác đi thì số bfloat16 lệch nhẹ.
    usual = states("A/B/C")
    return {"letters": states("X/Y/Z") - usual, "digits": states("1/2/3") - usual, "content": states("A/B/C", (2,)) - states("A/B/C", (0,))}


def signal(before, after):
    """100 lần hệ số chiếu sau từng lớp: chiếu thay đổi của bản đã lượng tử hóa lên thay đổi của bản gốc. Phần tử đầu là embedding."""
    out = {}
    for name, old in before.items():
        kept, whole = (after[name] * old).sum((0, 2)), old.square().sum((0, 2))
        out[name] = [round(100 * float(k / w), 4) if w > 0 else None for k, w in zip(kept, whole)]
    return out


# ---------- văn bản web

def perplexity(model, tokenizer, documents, count=BLOCKS, size=BLOCK_SIZE, batch=4):
    """Perplexity trên `count` đoạn C4 mỗi thứ tiếng. Lấy từ cuối danh sách, còn câu mẫu lấy từ đầu, nên không trùng văn bản nào."""
    import torch
    head, out = model.lm_head.weight.float(), {}
    for language, texts in documents.items():
        rows = []
        for text in reversed(texts):
            tokens = tokenizer.encode(text)[:size]
            if len(tokens) == size:
                rows.append(tokens)
            if len(rows) == count:
                break
        losses = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch):
                ids = torch.tensor(rows[start:start + batch], device=head.device)
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                for x, y in zip(hidden, ids):
                    losses.append(torch.nn.functional.cross_entropy(torch.nn.functional.linear(x[:-1].float(), head), y[1:]).item())
        out[language] = math.exp(sum(losses) / len(losses))
    return out
