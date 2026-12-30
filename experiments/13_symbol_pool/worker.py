"""One GPU job in its own process. Test questions never reach the quantizer."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require,records
from design import C,DATA,TASKS,family,weights,write_npz,job,plan,views,rows_of,reference,pinned
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,inputs,batches,pad_batch
from prepare import set_name

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def calibration(folder,key):
    f,s,t,c=key;name=set_name(family(f),s,t,c);p=folder/'inputs/cal'/name
    require(sha(p)==load(folder/'inputs/receipt.json')['cal/'+name],'Changed calibration set '+name)
    return [dict(ids=r['ids']) for r in records(p)]

def questions(f,task):
    """The test questions of W2G or W2H, only those of this task."""
    out={v:[] for v in views(task)}
    for r in records(pinned(C['tasks'][task]['package'],f'eval/{family(f)}.jsonl')):
        if r['view'] in out:out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==rows_of(v) for v,x in out.items()),'Missing test questions')
    return out

@torch.inference_mode()
def read_answers(m,rows,labels,lead,letters,pad,bs):
    """labels: the n offered answer tokens of each row. letters: both tokens of each letter of the old pool.
    2n+2 numbers per prompt, the same as in W2G and W2H: logits of the offered symbols, of the first n letters (larger spelling), of the best letter, and log-sum-exp.
    top: the token that wins over the whole vocabulary at the answer.
    first: the token that wins at the very start. It differs from top only where W2G and W2H had already written lead tokens for the model (Mistral puts a separate space before a digit)."""
    m.eval()
    full=m.lm_head.weight.float();require(m.lm_head.bias is None,'Expected a bias-free LM head')
    n=len(labels[0]);labels,letters=torch.tensor(labels,device=full.device),torch.tensor(letters,device=full.device)
    out,top,first=np.zeros((len(rows),2,2*n+2),np.float32),np.zeros((len(rows),2),np.int32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),bs):
        ids,size=pad_batch(batch,pad,full.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state;at=torch.arange(len(size),device=size.device)
        z=torch.nn.functional.linear(h[at,size-1].float(),full)
        said=z[:,letters].amax(-1)
        v=torch.cat((z.gather(1,labels[[i for i,_,_ in batch]]),said[:,:n],said.amax(1,keepdim=True),z.logsumexp(1,keepdim=True)),1).cpu().numpy()
        w=z.argmax(1);back=torch.tensor([lead[i] for i,_,_ in batch],device=size.device)
        u=torch.where(back>0,torch.nn.functional.linear(h[at,size-1-back].float(),full).argmax(1),w) if back.any() else w
        for (i,l,_),a,b,c in zip(batch,v,w.cpu().numpy(),u.cpu().numpy(),strict=True):out[i,l],top[i,l],first[i,l]=a,b,c
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top,first

def answers(m,meta,spec,task,ask):
    """All views of one task in one pass, sorted by length, so every model sees exactly the same batches. As stored before: bele in symbol order, mc with the right statement first."""
    rows=[r for x in ask.values() for r in x];kinds=[spec[task][v.split('-')[1]] for v,x in ask.items() for _ in x]
    z,top,first=read_answers(m,rows,[k['labels'] for k in kinds],[len(k['lead']) for k in kinds],spec[task]['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy()
        if task=='mc':y[...,:3]=z[a:b][...,np.argsort([int(c) for c in v.split('-')[2]]).tolist()]
        out[v],out[v+'-top'],out[v+'-first']=y,top[a:b],first[a:b];a=b
    return out

def compare(what,out,old):
    """An earlier run must come back. Otherwise the new numbers and the stored ones do not describe the same system."""
    r=dict(exact=all(bool(np.array_equal(out[k],old[k])) for k in old),agreement=min(float((out[k]==old[k]).mean()) for k in old if k.endswith('-top')),
        max_abs=max(float(np.abs(out[k]-old[k]).max()) for k in old if not k.endswith('-top')))
    log('Repeat of',what,r)
    require(r['agreement']>=C['repeat_agreement'],f"{what} does not come back ({r['agreement']:.4f}). Stop and report this.")
    return r

def quantizable(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def quantize(m,meta,cal,graphs):
    """LoaQ-R at 2 bits. Same steps as W2B-W2H."""
    m.eval().requires_grad_(False)
    parity(m,cal,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,cal,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,2,C['group_size'],C['arm'],C['damping'],graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,cal,meta['pad'])
    return dict(quant_s=clock(m)-t,effective_bpw=8*used/quantizable(m),tokens=sum(len(x) for r in cal for x in r['ids']))

def begin(folder,f):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(weights(f),'cuda'),load(DATA/'meta.json')[family(f)],load(folder/'inputs/formats.json')[family(f)]

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_bf16(folder,f,uid):
    ask={t:questions(f,t) for t in TASKS};m,meta,spec=begin(folder,f)
    t0=clock(m);out={};same={}
    for t in TASKS:
        x=answers(m,meta,spec,t,ask[t]);same[t]=compare(f'bf16-{f} {t}',x,reference(f,t));out.update(x)
    finish(folder,'bf16-'+f,uid,out,dict(seconds=clock(m)-t0,same=same))

def run_job(folder,key,uid):
    f,s,t,c=key;cal,ask=calibration(folder,key),questions(f,t)
    m,meta,spec=begin(folder,f)
    t0=clock(m)
    info=quantize(m,meta,cal,True)
    out=answers(m,meta,spec,t,ask)
    if c=='MULTI':info['same']={t:compare(job(*key),out,reference(f,t,s,c))}
    finish(folder,job(*key),uid,out,dict(seconds=clock(m)-t0,**info))
