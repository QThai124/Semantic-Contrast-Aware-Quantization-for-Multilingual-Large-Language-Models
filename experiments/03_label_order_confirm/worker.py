"""One GPU job in its own process. Evaluation rows never reach the quantizer."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require
from design import C,DATA,CAL,teacher,arrays,write_npz,read_old,job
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
    return np.stack([x[:,order(r.get('code','012'))] for x,r in zip(got,rows,strict=True)])

def weights(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def execute(m,meta,cal,views,arm,graphs):
    """Same steps as W2B and W2C. Only the calibration token ids differ from the K012 references."""
    m.eval().requires_grad_(False)
    ids=ids_only(cal)
    parity(m,ids,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,ids,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,C['bits'],C['group_size'],C['arms'][arm],C['damping'],graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,ids,meta['pad'])
    stop=clock(m)
    out={v:evaluate(m,rows,v,meta) for v,rows in views.items()}
    out['cal']=evaluate_coded(m,cal,meta)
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
    scores,info=execute(m,meta,arrays(f,f'cal{s}','CYC'),views,a,True)
    finish(folder,job(*key),uid,scores,info)

def compare(out,old):
    keys=('012','210')
    return dict(exact=all(bool(np.array_equal(out[v],old[v])) for v in keys),max_abs=max(float(np.abs(out[v]-old[v]).max()) for v in keys),
        agreement=min(float((out[v].argmax(-1)==old[v].argmax(-1)).mean()) for v in keys))

def run_anchor(folder,f,uid):
    """BF16 on codes 012 and 210 must match the stored V6 logits. Otherwise old and new numbers are not comparable."""
    m,meta=begin(f)
    t=clock(m)
    out={v:evaluate(m,ids_only(arrays(f,'dev',v)),v,meta) for v in ('012','210')}
    for k in CAL:out[k]=evaluate_coded(m,arrays(f,*k.split('-')),meta)
    info=compare(out,read_old(f))
    log('Anchor',f,info)
    require(info['agreement']>=C['anchor_agreement'],f"{f}: BF16 no longer matches V6 ({info['agreement']:.4f}). Stop and report this.")
    finish(folder,'anchor-'+f,uid,out,dict(seconds=clock(m)-t,**info))

def run_repro(folder,uid):
    """The GPTQ reference came from the V6 code. Repeat one job (Qwen, 2609, code 012) with this code. A mismatch is reported, not fatal."""
    m,meta=begin('qwen')
    out,info=execute(m,meta,arrays('qwen','cal2609'),{v:ids_only(arrays('qwen','dev',v)) for v in ('012','210')},'GPTQ',True)
    info.update(compare(out,read_old('qwen',2609,'GPTQ')))
    log('Repeat of V6 GPTQ',{k:info[k] for k in ('exact','max_abs','agreement')})
    finish(folder,'repeat-gptq',uid,out,info)
