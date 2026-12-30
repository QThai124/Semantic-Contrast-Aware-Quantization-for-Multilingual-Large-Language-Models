"""One GPU job in its own process. Evaluation rows never reach the quantizers."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require,records
from design import C,DATA,teacher,arrays,write_npz,read_old,job,new_views,job_views
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,score
from prepare import rebuild,check_text,text_name

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def ids_only(rows):return [dict(ids=r['ids']) for r in rows]

def order(view):
    """The three digits give the meaning of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return [0,1,2] if view=='local' else np.argsort([int(x) for x in view[-3:]]).tolist()

def evaluate(m,rows,view,meta):
    return score(m,rows,meta,C['eval_batch'])[0][...,order(view)].copy()

def dev(folder,f,view,meta):
    """Rows and answer tokens of one view. Old views are the stored V6 prompts, new ones keep the same premise and hypothesis tokens."""
    if '-' not in view:return ids_only(arrays(f,'dev',view)),meta
    fmt,code=view.split('-')
    spec=load(folder/'inputs/formats.json')[f]
    return ids_only(rebuild(arrays(f,'dev'),spec['ABC'],spec[fmt],code)),dict(meta,labels=spec[fmt]['labels'])

def calibration(folder,f,s,c):
    return ids_only(records(folder/'inputs/text'/text_name(f,s)) if c=='TEXT' else arrays(f,f'cal{s}','012' if c=='K012' else 'CYC'))

def weights(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def execute(m,meta,cal,views,arm,graphs):
    """Same steps as W2B-W2D. views maps a name to (rows, meta)."""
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
    out={v:evaluate(m,rows,v,k) for v,(rows,k) in views.items()}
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

def repeat(name,out,old):
    """Codes 012 and 210 must give the stored logits again. Otherwise old and new numbers are not comparable."""
    keys=('012','210')
    r=dict(exact=all(bool(np.array_equal(out[v],old[v])) for v in keys),max_abs=max(float(np.abs(out[v]-old[v]).max()) for v in keys),
        agreement=min(float((out[v].argmax(-1)==old[v].argmax(-1)).mean()) for v in keys))
    log('Repeat',name,r)
    require(r['agreement']>=C['repeat_agreement'],f"{name} no longer matches the stored logits ({r['agreement']:.4f}). Stop and report this.")
    return r

def run_bf16(folder,f,fmt,uid):
    m,meta=begin(f)
    t=clock(m)
    out={v:evaluate(m,*(lambda x:(x[0],v,x[1]))(dev(folder,f,v,meta))) for v in ['012','210',*new_views(fmt)]}
    info=repeat('BF16 '+f,out,read_old(f))
    finish(folder,f'bf16-{f}-{fmt}',uid,out,dict(seconds=clock(m)-t,**info))

def run_job(folder,key,fmt,uid):
    f,s,a,c=key
    text=dict(text_sha=check_text(folder)[text_name(f,s)]) if c=='TEXT' else {}
    m,meta=begin(f)
    out,info=execute(m,meta,calibration(folder,f,s,c),{v:dev(folder,f,v,meta) for v in job_views(c,fmt)},a,True)
    if c!='TEXT':info.update(repeat(job(*key),out,read_old(f,s,a,c)))
    finish(folder,job(*key),uid,out,dict(format=fmt,**text,**info))
