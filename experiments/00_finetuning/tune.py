"""Single-GPU BF16 LoRA tuning and closed-set EN/VI evaluation."""
import math
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from common import atomic, save, load, require, log, sha
from common import records
from net import seed_all,load_model,batches,pad_batch

def paired_outcomes(gold, preds):
    """Class IDs in {0,1,2}, shape (n,2). Use local labels if available."""
    y, p = np.asarray(gold), np.asarray(preds)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2 or not len(y):
        raise ValueError("Gold and predictions must be nonempty paired arrays")
    if not (np.isin(y, [0, 1, 2]).all() and np.isin(p, [0, 1, 2]).all()):
        raise ValueError("Missing or invalid label")
    correct = y == p
    agree = p[:, 0] == p[:, 1]
    return dict(joint=correct.all(axis=1), single=correct.sum(axis=1) == 1,
                same_wrong=(~correct).all(axis=1) & agree,
                different_wrong=(~correct).all(axis=1) & ~agree,
                agreement=agree)


def inputs(rows):
    return [(i,l,x,r["y"]) for i,r in enumerate(rows) for l,x in enumerate(r["ids"])]


def pad_batch(batch,pad_id,device):
    seq = [x[2] for x in batch]
    lengths = [len(x) for x in seq]
    n = max(lengths)
    t = torch.tensor([x+[pad_id]*(n-len(x)) for x in seq],dtype=torch.long,device=device)
    return t,torch.tensor(lengths,device=device)


def logits(model,tokens,lens):
    # Right padding is strictly after every prediction. All blocks are causal.
    # Project only final real tokens, also for variable length batches.
    hidden = model.model(input_ids=tokens,use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(lens),device=tokens.device),lens-1]).float()


def metrics(gold,pred):
    parts=paired_outcomes(gold,pred)
    ans={k:float(v.mean()) for k,v in parts.items()}
    for j,lang in enumerate(("en","vi")):
        y,p=gold[:,j],pred[:,j]
        matrix=np.zeros((3,3),dtype=int)
        np.add.at(matrix,(y,p),1)
        ans[lang+"_confusion"]=matrix.tolist()
        ans[lang+"_acc"]=float((y==p).mean())
        ans[lang+"_f1"]=float((2*matrix.diagonal()/np.maximum(
            matrix.sum(0)+matrix.sum(1),1)).mean())
    return ans


@torch.inference_mode()
def evaluate(m,rows,meta,bs):
    m.eval()
    data = sorted(inputs(rows),key=lambda x:len(x[2]))
    device = m.get_input_embeddings().weight.device
    out = np.empty((len(rows),2,5),dtype=np.float32)
    for batch in batches(data,bs):
        x,n=pad_batch(batch,meta["pad"],device)
        scores=logits(m,x,n)
        values=torch.cat([scores[:,meta["labels"]],scores.argmax(-1,keepdim=True).float(),
                          scores.logsumexp(-1,keepdim=True)],1).cpu().numpy()
        for (i,l,_,_),v in zip(batch,values):
            out[i,l]=v
    require(np.isfinite(out).all(),"Nonfinite logits")
    pred=out[:,:,:3].argmax(-1)
    gold=np.array([[r["y"]]*2 for r in rows])
    report=metrics(gold,pred)
    report["top1_code_accuracy"]=float((out[:,:,3]==np.array(meta["labels"])[gold]).mean())
    report["n_pairs"]=len(rows)
    predictions=[dict(id=r["id"],pid=r["pid"],gold=r["y"],pred=pred[i].tolist(),
                   logits=out[i,:,:3].tolist(),argmax_token=out[i,:,3].astype(int).tolist(),
                   log_partition=out[i,:,4].tolist(),tokens=list(map(len,r["ids"])))
                 for i,r in enumerate(rows)]
    return report,predictions


def model_hashes(folder):
    return {p.name:sha(p) for p in sorted(Path(folder).glob("*"))
            if p.suffix in (".json",".safetensors")}


def train(root,cfg,base,device,identity,data,stop_after=None):
    from peft import LoraConfig,get_peft_model
    from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
    d=root/"teacher"
    d.mkdir(exist_ok=True,parents=True)
    marker=d/"report.json"
    if marker.exists():
        state=load(marker)
        require(state["identity"]==identity and model_hashes(d/"merged")==state["files"],
                "Inconsistent merged model")
        return state
    meta=load(data/"meta.json")
    seed=cfg["teacher_seed"]
    seed_all(seed)
    trainrows=inputs(records(data/"train.jsonl"))
    dev=records(data/"dev.jsonl")
    model=load_model(base,device)
    def measure():
        return evaluate(model,dev,meta,cfg["eval_batch"])
    bs,accum=cfg["train_batch"],cfg["grad_accum"]
    total=math.ceil(len(trainrows)/(bs*accum))
    checks={math.ceil(total*t/4) for t in (1,2,3,4)}
    adapter=LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=cfg["dropout"],bias="none",
              target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM")
    wrapper=get_peft_model(model,adapter)
    if device=="cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=[p for p in wrapper.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg["learning_rate"],weight_decay=.01)
    warm=max(1,math.ceil(.03*total))
    rng=random.Random(seed)
    rng.shuffle(trainrows)
    order=[]
    for bucket in batches(trainrows,bs*accum*16):
        groups=list(batches(sorted(bucket,key=lambda e:len(e[2])),bs))
        rng.shuffle(groups)
        order.extend(groups)
    log("Optimizer steps",total,"checks",sorted(checks))
    resume=d/"resume.pt"
    history=[]
    start=0
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        require(state["identity"]==identity,"Stale LoRA checkpoint")
        set_peft_model_state_dict(wrapper,state["adapter"])
        optimizer.load_state_dict(state["optim"])
        history=state["history"]
        start=state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        log("Resume after", start)
    else:
        score,_=measure()
        history=[dict(step=0,**score)]
        log("Original BF16 dev joint",score["joint"])
        atomic(d/"best-0.pt", lambda p:torch.save(get_peft_model_state_dict(wrapper),p))
    clock=time.monotonic()
    for step,group in enumerate(batches(order,accum),1):
        if step<=start:
            continue
        wrapper.train()
        optimizer.zero_grad(set_to_none=True)
        for o in optimizer.param_groups:
            o["lr"]=cfg["learning_rate"]*min(step/warm,(total-step+1)/max(1,total-warm))
        nrows=sum(map(len,group))
        loss_sum=torch.zeros((),device=device)
        for batch in group:
            ids,lens=pad_batch(batch,meta["pad"],device)
            y=torch.tensor([meta["labels"][x[3]] for x in batch],device=device)
            loss=F.cross_entropy(logits(model,ids,lens),y,reduction="sum")/nrows
            loss.backward()
            loss_sum+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%20==0 or step in checks:
            log(f"Train {step}/{total} loss={loss_sum.item():.4f} norm={norm.item():.3f}",
                f"elapsed={time.monotonic()-clock:.1f}s")
        if step in checks:
            score,_=measure()
            if score["joint"]>max(s["joint"] for s in history):
                atomic(d/f"best-{step}.pt",lambda p:torch.save(get_peft_model_state_dict(wrapper),p))
            history.append(dict(step=step,**score))
            log("dev",step,score)
        if step%50==0 or step in checks or step==stop_after:
            state=dict(identity=identity,step=step,adapter=get_peft_model_state_dict(wrapper),
                       optim=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),history=history,
                       cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None)
            atomic(resume,lambda p:torch.save(state,p))
        if stop_after==step:
            return None
    best=max(history,key=lambda s:s["joint"])["step"]
    set_peft_model_state_dict(wrapper,torch.load(d/f"best-{best}.pt",map_location="cpu",weights_only=True))
    wrapper.eval()
    model.gradient_checkpointing_disable()
    pre,pr=measure()
    merged=wrapper.merge_and_unload(safe_merge=True).eval()
    post,po=evaluate(merged,dev,meta,cfg["eval_batch"])
    diff=float(np.abs(np.array([p["logits"] for p in pr])-np.array([p["logits"] for p in po])).max())
    flips=sum(a!=b for p,q in zip(pr,po) for a,b in zip(p["pred"],q["pred"]))
    merged.save_pretrained(d/"merged",safe_serialization=True,max_shard_size="3GB")
    result=dict(identity=identity,trainable=sum(p.numel() for p in params),
             selected_step=max(history,key=lambda s:s["joint"])["step"], history=history,
             before_merge=pre,after_merge=post,merge_flips=flips,max_abs_logit_delta=diff,
             files=model_hashes(d/"merged"))
    save(marker,result)
    log("Selected",result["selected_step"],"post-merge dev",post,"merge flips",flips)
    return result
