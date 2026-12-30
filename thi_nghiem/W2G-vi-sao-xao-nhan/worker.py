"""One GPU job in its own process. Evaluation prompts never reach the quantizer."""
import gc,time
import numpy as np
import torch
import arms
from common import sha,save,load,log,require,records
from design import C,DATA,OLD,REPEAT,REPEAT_VIEWS,family,arm,weights,write_npz,read_npz,job,layer_job,layer_views,layer_sets,views,truth
from engine import GROUPS,parity,hidden_batches
from net import load_model,seed_all,inputs,batches,pad_batch,heads
from prepare import set_name

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """The three digits give the class of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return np.argsort([int(x) for x in code]).tolist()

def calibration(folder,f,s,c):
    name=set_name(family(f),s,c);p=folder/'inputs/cal'/name
    require(sha(p)==load(folder/'inputs/receipt.json')['cal/'+name],'Changed calibration set '+name)
    return [dict(ids=r['ids']) for r in records(p)]

@torch.inference_mode()
def read_answers(m,rows,labels,letters,pad,bs):
    """labels: three answer tokens per row. letters: both tokens of each letter A-W.
    Eight numbers per prompt: logits of the three offered symbols, of A, B, C (larger spelling), of the best letter A-W, and log-sum-exp. Then the token that wins over the whole vocabulary."""
    m.eval()
    full=m.lm_head.weight.float();require(m.lm_head.bias is None,'Expected a bias-free LM head')
    labels,letters=torch.tensor(labels,device=full.device),torch.tensor(letters,device=full.device)
    out,top=np.zeros((len(rows),2,8),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),bs):
        ids,n=pad_batch(batch,pad,full.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        z=torch.nn.functional.linear(h[torch.arange(len(n),device=n.device),n-1].float(),full)
        said=z[:,letters].amax(-1)
        v=torch.cat((z.gather(1,labels[[i for i,_,_ in batch]]),said[:,:3],said.amax(1,keepdim=True),z.logsumexp(1,keepdim=True)),1).cpu().numpy()
        w=z.argmax(1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,v,w,strict=True):out[i,l],top[i,l]=a,b
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top

def questions(folder,f,names,first=None):
    """Stored prompts of the wanted views. first keeps only the leading rows of each view."""
    p=folder/'inputs/eval'/(family(f)+'.jsonl')
    require(sha(p)==load(folder/'inputs/receipt.json')[f'eval/{p.name}'],'Changed evaluation prompts')
    out={v:[] for v in names}
    for r in records(p):
        if r['view'] in out and (first is None or len(out[r['view']])<first):out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==(first or len(truth(v))) for v,x in out.items()),'Missing evaluation prompts')
    return out

def answers(m,meta,spec,ask):
    """All views in one pass, sorted by length, so every model sees exactly the same batches."""
    rows=[r for x in ask.values() for r in x];labels=[spec[v.split('-')[1]]['labels'] for v,x in ask.items() for _ in x]
    z,top=read_answers(m,rows,labels,spec['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy();y[...,:3]=z[a:b][...,order(v.split('-')[2])];out[v],out[v+'-top']=y,top[a:b];a=b
    return out

def quantizable(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def quantize(m,meta,cal,bits,method,graphs):
    """Same steps as W2B-W2F."""
    m.eval().requires_grad_(False)
    parity(m,cal,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,cal,meta['pad'],C['cal_batch'])
    used=arms.quantize(m,streams,bits,C['group_size'],method,C['damping'],graphs)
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
    return load_model(weights(f),'cuda'),load(DATA/family(f)/'meta.json'),load(folder/'inputs/formats.json')[family(f)]

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_bf16(folder,f,uid):
    m,meta,spec=begin(folder,f)
    t=clock(m)
    out=answers(m,meta,spec,questions(folder,f,views()))
    finish(folder,'bf16-'+f,uid,out,dict(seconds=clock(m)-t))

def run_job(folder,key,uid):
    f,s,bits,a,c=key
    cal,ask=calibration(folder,f,s,c),questions(folder,f,views())
    m,meta,spec=begin(folder,f)
    t=clock(m)
    info=quantize(m,meta,cal,bits,arm(f,a),True)
    out=answers(m,meta,spec,ask)
    finish(folder,job(*key),uid,out,dict(seconds=clock(m)-t,**info))

@torch.inference_mode()
def as_w2f(m,rows,labels,pad):
    """Scoring of W2F, line by line: one view at a time, the three offered logits and the winning token."""
    few,full=heads(m,labels).float(),m.lm_head.weight.float()
    out,top=np.zeros((len(rows),2,3),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:len(item[2])),C['eval_batch']):
        ids,n=pad_batch(batch,pad,few.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        last=h[torch.arange(len(n),device=n.device),n-1].float()
        z=torch.nn.functional.linear(last,few).cpu().numpy();w=torch.nn.functional.linear(last,full).argmax(-1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,z,w,strict=True):out[i,l],top[i,l]=a,b
    return out,top

def compare(out,old):
    """A W2F run must come back. Otherwise the new numbers do not belong to the same system."""
    r=dict(exact=all(bool(np.array_equal(out[k],old[k])) for k in out),agreement=min(float((out[k]==old[k]).mean()) for k in out if k.endswith('-top')),
        max_abs=max(float(np.abs(out[k]-old[k]).max()) for k in out if not k.endswith('-top')))
    log('Repeat of',REPEAT,r)
    require(r['agreement']>=C['repeat_agreement'],f"The W2F run does not come back ({r['agreement']:.4f}). Stop and report this.")
    return r

def run_repeat(folder,uid):
    f='pubqwen';p=folder/'inputs/eval/repeat.jsonl'
    require(sha(p)==load(folder/'inputs/receipt.json')['eval/repeat.jsonl'],'Changed evaluation prompts')
    rows=records(p);cal=[dict(ids=r['ids']) for r in records(DATA/'qwen/cal2609-CYC.jsonl')]
    m,meta,spec=begin(folder,f)
    t=clock(m)
    info=quantize(m,meta,cal,2,arm(f,'LoaQ-R'),True);out={}
    for v in REPEAT_VIEWS:
        k,code=v.split('-');z,top=as_w2f(m,[dict(ids=r['ids']) for r in rows if r['view']=='nli-'+v],spec[k]['labels'],meta['pad'])
        out[v],out[v+'-top']=z[...,order(code)].copy(),top
    info.update(compare(out,read_npz(OLD/(REPEAT+'.npz'))))
    finish(folder,'repeat',uid,out,dict(seconds=clock(m)-t,**info))

def layer_study(m,meta,spec,ask,cal,graphs):
    """Quantize with CYC, then give groups of layers their BF16 weights back. Only the first premises, only the new symbols."""
    names=[[f'{i}.{k}' for g in GROUPS for k in g] for i in range(len(m.model.layers))]
    copy=lambda:{n:m.model.layers.get_submodule(n).weight.detach().to('cpu',copy=True) for x in names for n in x}
    out={'before|'+k:x for k,x in answers(m,meta,spec,ask).items()};full=copy()
    info=quantize(m,meta,cal,2,arm('pubqwen','LoaQ-R'),graphs);low=copy();now=set()
    for tag,layers in layer_sets(len(names)).items():
        for i in now^set(layers):
            for n in names[i]:m.model.layers.get_submodule(n).weight.data.copy_((full if i in layers else low)[n])
        now=set(layers)
        out.update({f'{tag}|{k}':x for k,x in answers(m,meta,spec,ask).items()})
    require(all(np.array_equal(out['before|'+k],out['all|'+k]) for v in ask for k in (v,v+'-top')),'BF16 does not come back when every layer is restored')
    return out,info

def run_layers(folder,f,s,uid):
    cal,ask=calibration(folder,f,s,'nli-CYC'),questions(folder,f,layer_views(),3*C['layer_premises']//2)
    m,meta,spec=begin(folder,f)
    t=clock(m)
    out,info=layer_study(m,meta,spec,ask,cal,True)
    finish(folder,layer_job(f,s),uid,out,dict(seconds=clock(m)-t,**info))
