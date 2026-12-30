import random
import torch
import numpy as np
from common import require


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_model(path,device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,
                dtype=torch.bfloat16 if device=="cuda" else torch.float32,
                attn_implementation="sdpa",use_safetensors=True)
    require(m.config.model_type in ("qwen3","mistral","llama") and not getattr(m.config,"sliding_window",None) and not getattr(m.config,"use_sliding_window",False),
            "This package requires dense Qwen3 / Mistral / Llama with full attention")
    m.config.use_cache=False
    return m.to(device).eval()


def batches(seq,n):
    for i in range(0,len(seq),n):
        yield seq[i:i+n]


def pad_batch(batch,pad_id,device):
    seq = [x[2] for x in batch]
    lengths = [len(x) for x in seq]
    n = max(lengths)
    t = torch.tensor([x+[pad_id]*(n-len(x)) for x in seq],dtype=torch.long,device=device)
    return t,torch.tensor(lengths,device=device)


def inputs(rows):
    return [(i,j,x) for i,r in enumerate(rows) for j,x in enumerate(r["ids"])]


def heads(m,labels):
    ids=torch.tensor(labels,device=m.lm_head.weight.device)
    require(m.lm_head.bias is None,"Expected a bias-free LM head")
    return m.lm_head.weight.index_select(0,ids)


@torch.inference_mode()
def score(m,rows,meta,bs,cycle=False):
    """Return scores in E,N,C order, including when the prompt states A=N B=C C=E."""
    m.eval()
    width=len(rows[0]['ids'])
    require(width in (1,2) and all(len(r['ids'])==width for r in rows),"Inconsistent languages")
    labels=heads(m,meta["labels"])
    h32=labels.float()
    out=np.zeros((len(rows),width,3),dtype=np.float32)
    low=np.zeros_like(out)
    for batch in batches(sorted(inputs(rows),key=lambda item:len(item[2])),bs):
        tokens,n=pad_batch(batch,meta["pad"],labels.device)
        h=m.model(input_ids=tokens,use_cache=False).last_hidden_state
        last=h[torch.arange(len(n),device=n.device),n-1]
        fp=torch.nn.functional.linear(last.float(),h32)
        native=torch.nn.functional.linear(last,labels).float()
        for (i,l,_),v in zip(batch,torch.stack([fp,native],dim=1).cpu().numpy(),strict=True):
            out[i,l],low[i,l]=v
    require(np.isfinite(out).all() and np.isfinite(low).all(),"Non-finite scores")
    if cycle:
        out,low=out[...,[2,0,1]],low[...,[2,0,1]]
    return out,low


