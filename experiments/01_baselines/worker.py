"""One GPU job in its own process. Evaluation rows never reach the quantizers."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require
from design import C,DATA,ARMS,teacher,arrays,write_npz,read_old,job
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,score

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def ids_only(rows):return [dict(ids=r['ids']) for r in rows]

def evaluate(m,rows,view,meta):
    got=score(m,rows,meta,C['eval_batch'])[0]
    # The digits of a view give the semantic value of A,B,C. Return E,N,C order, as in V6.
    return got[...,np.argsort([int(x) for x in view]) if view!='local' else [0,1,2]].copy()

def weights(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def execute(m,meta,cal,views,arm,graphs):
    m.eval().requires_grad_(False)
    parity(m,cal,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,cal,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,C['bits'],C['group_size'],C['arms'][arm],C['damping'],graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,cal,meta['pad'])
    stop=clock(m)
    out={v:evaluate(m,rows,v,meta) for v,rows in views.items()}
    out['cal']=evaluate(m,cal,'012',meta)
    n=weights(m)
    return out,dict(quant_s=stop-t,seconds=clock(m)-t,projections=n,effective_bpw=8*used/n)

def begin(f):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(teacher(f)/'merged','cuda'),load(DATA/f/'meta.json')

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_job(folder,key,uid):
    f,s,a=key
    m,meta=begin(f)
    views={v:ids_only(arrays(f,'dev',v)) for v in C['views']}
    scores,info=execute(m,meta,ids_only(arrays(f,'cal'+str(s))),views,a,True)
    finish(folder,job(*key),uid,scores,info)

def run_anchor(folder,f,uid):
    """BF16 on 012 must match the stored V6 logits. Otherwise the old and new numbers are not comparable."""
    m,meta=begin(f)
    t=clock(m)
    out={'012':evaluate(m,ids_only(arrays(f,'dev')),'012',meta)}
    for s in C['seeds']:out[f'cal{s}']=evaluate(m,ids_only(arrays(f,f'cal{s}')),'012',meta)
    old=read_old(f,0,'BF16')['012']
    same=float((out['012'].argmax(-1)==old.argmax(-1)).mean())
    info=dict(exact=bool(np.array_equal(out['012'],old)),max_abs=float(np.abs(out['012']-old).max()),agreement=same)
    log('Anchor',f,info)
    require(same>=C['anchor_agreement'],f'{f}: BF16 no longer matches V6 ({same:.4f}). Stop and report this.')
    finish(folder,'anchor-'+f,uid,out,dict(seconds=clock(m)-t,**info))
