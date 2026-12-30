"""One GPU job in its own process. Test questions never reach the quantizer."""
import gc,time
from pathlib import Path
import numpy as np
import torch
import arms
from common import sha,save,load,log,require,records
from design import C,W2G,DATA,family,weights,write_npz,read_npz,job,views,asked,w2g_views,w2g_rows,nli_views,w2g_input
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,inputs,batches,pad_batch
from prepare import set_name

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """W2G stores symbol logits in E,N,C order. The three digits give the class of the three symbols."""
    return np.argsort([int(x) for x in code]).tolist()

def calibration(folder,f,s,c):
    name=set_name(family(f),s,c)
    if c.startswith('nli'):p=w2g_input('cal/'+name)
    else:
        p=folder/'inputs/cal'/name
        require(sha(p)==load(folder/'inputs/receipt.json')['cal/'+name],'Changed calibration set '+name)
    return [dict(ids=r['ids']) for r in records(p)]

def prompts(p,names,rows):
    out={v:[] for v in names}
    for r in records(p):
        if r['view'] in out:out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==rows(v) for v,x in out.items()),'Missing prompts')
    return out

def bele(folder,f):
    p=folder/'inputs/eval'/(family(f)+'.jsonl')
    require(sha(p)==load(folder/'inputs/receipt.json')[f'eval/{p.name}'],'Changed evaluation prompts')
    return prompts(p,views(),lambda v:len(asked(v)))

def older(f,names):
    """Prompts of W2G."""
    return prompts(w2g_input(f'eval/{family(f)}.jsonl'),names,w2g_rows)

@torch.inference_mode()
def read_answers(m,rows,labels,letters,pad,bs):
    """labels: the n offered answer tokens of each row, n is the same in all rows. letters: both tokens of each calibration letter.
    2n+2 numbers per prompt: logits of the offered symbols, of the first n letters (larger spelling), of the best letter, and log-sum-exp. Then the token that wins over the whole vocabulary.
    With n=3 and the letters A-W this is the scoring of W2G."""
    m.eval()
    full=m.lm_head.weight.float();require(m.lm_head.bias is None,'Expected a bias-free LM head')
    n=len(labels[0]);labels,letters=torch.tensor(labels,device=full.device),torch.tensor(letters,device=full.device)
    out,top=np.zeros((len(rows),2,2*n+2),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),bs):
        ids,size=pad_batch(batch,pad,full.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        z=torch.nn.functional.linear(h[torch.arange(len(size),device=size.device),size-1].float(),full)
        said=z[:,letters].amax(-1)
        v=torch.cat((z.gather(1,labels[[i for i,_,_ in batch]]),said[:,:n],said.amax(1,keepdim=True),z.logsumexp(1,keepdim=True)),1).cpu().numpy()
        w=z.argmax(1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,v,w,strict=True):out[i,l],top[i,l]=a,b
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top

def answers(m,meta,spec,ask):
    """All given views in one pass, sorted by length, so every model sees exactly the same batches. Belebele in symbol order, W2G questions in E,N,C order."""
    rows=[r for x in ask.values() for r in x];labels=[spec[v.split('-')[1]]['labels'] for v,x in ask.items() for _ in x]
    z,top=read_answers(m,rows,labels,spec['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy();task,_,code=v.split('-')
        if task!='bele':y[...,:3]=z[a:b][...,order(code)]
        out[v],out[v+'-top']=y,top[a:b];a=b
    return out

def compare(name,out):
    """The same run of W2G must come back. Otherwise the two packages do not describe the same system."""
    p=Path.home()/W2G['folder']/'jobs'/(name+'.npz')
    require(p.is_file(),f'Missing {p}. W2G has to finish first.')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==W2G['lock'] and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch in W2G '+name)
    old=read_npz(p);require(set(old)==set(out),'Other views in W2G '+name)
    r=dict(exact=all(bool(np.array_equal(out[k],old[k])) for k in out),agreement=min(float((out[k]==old[k]).mean()) for k in out if k.endswith('-top')),
        max_abs=max(float(np.abs(out[k]-old[k]).max()) for k in out if not k.endswith('-top')))
    log('Repeat of W2G',name,r)
    require(r['agreement']>=C['repeat_agreement'],f"The W2G run does not come back ({r['agreement']:.4f}). Stop and report this.")
    return r

def quantizable(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def quantize(m,meta,cal,graphs):
    """LoaQ-R at 2 bits. Same steps as W2B-W2G."""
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
    """Model, padding token, answer tokens for Belebele and for the questions of W2G."""
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(weights(f),'cuda'),load(DATA/'meta.json')[family(f)],load(folder/'inputs/formats.json')[family(f)],load(DATA/'w2g-formats.json')[family(f)]

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def again(m,meta,old,f,name):
    """Everything W2G asked, compared with the stored run. Keeps the NLI questions with new symbols."""
    out=answers(m,meta,old,older(f,w2g_views()));r=compare(name,out)
    return {k:out[k] for v in nli_views() for k in (v,v+'-top')},r

def run_bf16(folder,f,uid):
    m,meta,spec,old=begin(folder,f)
    t=clock(m);name='bf16-'+f
    out=answers(m,meta,spec,bele(folder,f));nli,same=again(m,meta,old,f,name)
    finish(folder,name,uid,{**out,**nli},dict(seconds=clock(m)-t,**same))

def run_job(folder,key,uid):
    f,s,c=key
    cal,ask=calibration(folder,f,s,c),bele(folder,f)
    m,meta,spec,old=begin(folder,f)
    t=clock(m)
    info=quantize(m,meta,cal,True)
    if c.startswith('nli'):
        nli,same=again(m,meta,old,f,job(*key));info.update(same)
    else:nli=answers(m,meta,old,older(f,nli_views()))
    out=answers(m,meta,spec,ask)
    finish(folder,job(*key),uid,{**out,**nli},dict(seconds=clock(m)-t,**info))
