"""One GPU job in its own process. Evaluation rows never reach the quantizer."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require
from design import C,DATA,F,CAL,teacher,arrays,write_npz,read_old,job
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,score

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def ids_only(rows):return [dict(ids=r['ids']) for r in rows]

def order(view):
    """The digits of a view give the meaning of A,B,C. This index list puts letter logits in E,N,C order, as in V6."""
    return [0,1,2] if view=='local' else np.argsort([int(x) for x in view]).tolist()

def evaluate(m,rows,view,meta):
    return score(m,rows,meta,C['eval_batch'])[0][...,order(view)].copy()

def evaluate_coded(m,rows,meta):
    """Calibration prompts carry one code per row."""
    got=score(m,ids_only(rows),meta,C['eval_batch'])[0]
    return np.stack([x[:,order(r['code'])] for x,r in zip(got,rows,strict=True)])

def weights(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def execute(m,meta,cal,views,graphs):
    """Same steps as W2B. Only the calibration token ids differ between jobs."""
    m.eval().requires_grad_(False)
    ids=ids_only(cal)
    parity(m,ids,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,ids,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,C['bits'],C['group_size'],C['quantizer'],C['damping'],graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,ids,meta['pad'])
    stop=clock(m)
    out={v:evaluate(m,rows,v,meta) for v,rows in views.items()}
    out['cal']=evaluate_coded(m,cal,meta)
    n=weights(m)
    return out,dict(quant_s=stop-t,seconds=clock(m)-t,projections=n,effective_bpw=8*used/n)

def begin():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(teacher()/'merged','cuda'),load(DATA/F/'meta.json')

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_job(folder,key,uid):
    s,a=key
    m,meta=begin()
    views={v:ids_only(arrays('dev',v)) for v in C['views']}
    scores,info=execute(m,meta,arrays(f'cal{s}',a),views,True)
    finish(folder,job(*key),uid,scores,info)

def run_anchor(folder,uid):
    """BF16 on codes 012 and 210 must match the stored V6 logits. Otherwise old and new numbers are not comparable."""
    m,meta=begin()
    t=clock(m)
    out={v:evaluate(m,ids_only(arrays('dev',v)),v,meta) for v in ('012','210')}
    for k in CAL:out[k]=evaluate_coded(m,arrays(*k.split('-')),meta)
    old=read_old(0,'BF16')
    same=min(float((out[v].argmax(-1)==old[v].argmax(-1)).mean()) for v in ('012','210'))
    info=dict(exact=all(bool(np.array_equal(out[v],old[v])) for v in ('012','210')),max_abs=max(float(np.abs(out[v]-old[v]).max()) for v in ('012','210')),agreement=same)
    log('Anchor',info)
    require(same>=C['anchor_agreement'],f'BF16 no longer matches V6 ({same:.4f}). Stop and report this.')
    finish(folder,'anchor',uid,out,dict(seconds=clock(m)-t,**info))
