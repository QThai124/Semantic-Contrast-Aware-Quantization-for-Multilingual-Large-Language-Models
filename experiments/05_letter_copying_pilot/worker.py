"""One GPU job in its own process. Evaluation rows never reach the quantizer."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require,records
from design import C,DATA,TEAM,family,weights,arrays,scored,rows_of,write_npz,read_old,job,views,stored
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,score,inputs,batches,pad_batch,heads
from prepare import rebuild,set_name

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """The three digits give the meaning of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return np.argsort([int(x) for x in code]).tolist()

def calibration(folder,f,s,c):
    name=set_name(family(f),s,c);p=folder/'inputs/cal'/name
    require(sha(p)==load(folder/'inputs/receipt.json')['cal/'+name],'Changed calibration set '+name)
    return [dict(ids=r['ids']) for r in records(p)]

@torch.inference_mode()
def read_answers(m,rows,labels,pad,bs):
    """Logits of the three symbols with the arithmetic of net.score, plus the token that wins over the whole vocabulary."""
    m.eval()
    few,full=heads(m,labels).float(),m.lm_head.weight.float()
    out,top=np.zeros((len(rows),2,3),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:len(item[2])),bs):
        ids,n=pad_batch(batch,pad,few.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        last=h[torch.arange(len(n),device=n.device),n-1].float()
        z=torch.nn.functional.linear(last,few).cpu().numpy();w=torch.nn.functional.linear(last,full).argmax(-1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,z,w,strict=True):out[i,l],top[i,l]=a,b
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top

def answers(folder,f,m,meta,names,limit=None):
    """Every view on the 200 scored premises. Only the code table and the last line change, premise and hypothesis tokens stay."""
    spec=load(folder/'inputs/formats.json')[family(f)]
    base=arrays(family(f),'dev');rows=[base[i] for i in rows_of(scored())][:limit];out={}
    for v in names:
        fmt,code=v.split('-')
        z,top=read_answers(m,rebuild(rows,spec['ABC'],spec[fmt],code),spec[fmt]['labels'],meta['pad'],C['eval_batch'])
        out[v],out[v+'-top']=z[...,order(code)].copy(),top
    return out

def quantizable(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def quantize(m,meta,cal,bits,graphs):
    """Same steps as W2B-W2E."""
    m.eval().requires_grad_(False)
    parity(m,cal,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,cal,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,bits,C['group_size'],C['arm'],C['damping'],graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,cal,meta['pad'])
    return dict(quant_s=clock(m)-t,effective_bpw=8*used/quantizable(m),tokens=sum(len(x) for r in cal for x in r['ids']))

def begin(f):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(weights(f),'cuda'),load(DATA/family(f)/'meta.json')

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def compare(name,out,old):
    """Codes 012 and 210 must give the stored logits again. Otherwise old and new numbers are not comparable."""
    r=dict(exact=all(bool(np.array_equal(out[v],old[v])) for v in out),max_abs=max(float(np.abs(out[v]-old[v]).max()) for v in out),
        agreement=min(float((out[v].argmax(-1)==old[v].argmax(-1)).mean()) for v in out))
    log('Repeat',name,r)
    require(r['agreement']>=C['repeat_agreement'],f"{name} no longer matches the stored logits ({r['agreement']:.4f}). Stop and report this.")
    return r

def again(m,f,meta):
    """The stored prompts of all 400 premises, scored exactly as in W2B-W2E."""
    return {v:score(m,[dict(ids=r['ids']) for r in arrays(f,'dev',v)],meta,C['eval_batch'])[0][...,order(v)].copy() for v in ('012','210')}

def run_bf16(folder,f,uid):
    m,meta=begin(f)
    t=clock(m)
    info=compare('BF16 '+f,again(m,f,meta),read_old(f)) if f in TEAM else {}
    out=answers(folder,f,m,meta,views())
    finish(folder,'bf16-'+f,uid,out,dict(seconds=clock(m)-t,**info))

def run_job(folder,key,uid):
    f,s,bits,c=key;name=job(*key)
    cal=calibration(folder,f,s,c)
    m,meta=begin(f)
    t=clock(m)
    info=quantize(m,meta,cal,bits,True)
    if stored(*key):info.update(compare(name,again(m,f,meta),read_old(f,s,c)))      # before the new views, so a mismatch stops early
    out=answers(folder,f,m,meta,views(c))
    finish(folder,name,uid,out,dict(seconds=clock(m)-t,**info))
