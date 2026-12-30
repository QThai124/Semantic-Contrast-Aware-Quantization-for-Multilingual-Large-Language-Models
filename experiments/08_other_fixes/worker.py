"""One GPU job in its own process. Evaluation prompts never reach the quantizer."""
import gc,time
import numpy as np
import torch
import acbq,arms,codec
from common import sha,save,load,log,require,records
from design import C,DATA,KINDS,CODES,SEEDS,family,arm,weights,write_npz,job,views,rows_of,set_name,data_kind,w2g_input,reference,old_name,repeats
from engine import GROUPS,parity,hidden_batches,run_layer
from net import load_model,seed_all,inputs,batches,pad_batch

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """The three digits give the class of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return np.argsort([int(x) for x in code]).tolist()

def calibration(folder,f,s,k):
    name=set_name(family(f),s,data_kind(k));p=folder/'inputs/cal'/name
    require(sha(p)==load(folder/'inputs/receipt.json')['cal/'+name],'Changed calibration set '+name)
    return [dict(ids=r['ids']) for r in records(p)]

def questions(f,names):
    """W2G's own test questions of the wanted views."""
    out={v:[] for v in names}
    for r in records(w2g_input(f'eval/{family(f)}.jsonl')):
        if r['view'] in out:out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==rows_of(v) for v,x in out.items()),'Missing evaluation prompts')
    return out

@torch.inference_mode()
def read_answers(m,rows,labels,letters,pad,bs,blur=None):
    """Same as W2G. labels: three answer tokens per row. letters: both tokens of each letter A-W.
    Eight numbers per prompt: logits of the three offered symbols, of A, B, C (larger spelling), of the best letter A-W, and log-sum-exp. Then the token that wins over the whole vocabulary.
    blur[row][language]: token positions of the symbols and their spelling (0 bare, 1 after a space). Their embeddings are replaced by the average letter A-W."""
    m.eval()
    full=m.lm_head.weight.float();require(m.lm_head.bias is None,'Expected a bias-free LM head')
    table=m.get_input_embeddings().weight
    average=table[torch.tensor(letters,device=table.device)].float().mean(0).to(table.dtype)
    labels,letters=torch.tensor(labels,device=full.device),torch.tensor(letters,device=full.device)
    out,top=np.zeros((len(rows),2,8),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),bs):
        ids,n=pad_batch(batch,pad,full.device)
        if blur is None:h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        else:
            e=m.get_input_embeddings()(ids).clone()
            for b,(i,l,_) in enumerate(batch):
                at,kind=blur[i][l];e[b,at]=average[kind]
            h=m.model(inputs_embeds=e,use_cache=False).last_hidden_state
        z=torch.nn.functional.linear(h[torch.arange(len(n),device=n.device),n-1].float(),full)
        said=z[:,letters].amax(-1)
        v=torch.cat((z.gather(1,labels[[i for i,_,_ in batch]]),said[:,:3],said.amax(1,keepdim=True),z.logsumexp(1,keepdim=True)),1).cpu().numpy()
        w=z.argmax(1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,v,w,strict=True):out[i,l],top[i,l]=a,b
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top

def answers(m,meta,spec,ask):
    """All views in one pass, sorted by length, so every model sees exactly the same batches."""
    rows=[r for x in ask.values() for r in x];labels=[spec[v.split('-')[1]]['labels'] for v,x in ask.items() for _ in x]
    z,top=read_answers(m,rows,labels,spec['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy();y[...,:3]=z[a:b][...,order(v.split('-')[2])];out[v],out[v+'-top']=y,top[a:b];a=b
    return out

def quantizable(m):
    return sum(l.get_submodule(k).weight.numel() for l in m.model.layers for g in GROUPS for k in g)

def pairs(ask):
    """Test questions that differ in one thing only: the letters, letters against digits, the label code, or the hypothesis (entailed against contradicted)."""
    n=3*C['why_premises'];a=ask['nli-ABC-012'][:n]
    return dict(letters=(a,ask['nli-XYZ-012'][:n]),digits=(a,ask['nli-123-012'][:n]),code=(a,ask['nli-ABC-120'][:n]),content=(a[0::3],a[2::3]))

@torch.inference_mode()
def last_states(m,rows,pad):
    """rows x languages x (layers+1) x width: the state at the last token after the embedding and after every layer. The last one is after the final norm."""
    m.eval();out=None
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),C['eval_batch']):
        ids,n=pad_batch(batch,pad,m.device);hs=m.model(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states
        x=torch.stack([h[torch.arange(len(n),device=n.device),n-1] for h in hs],1).float().cpu()
        if out is None:out=torch.zeros(len(rows),2,*x.shape[1:])
        for (i,l,_),v in zip(batch,x,strict=True):out[i,l]=v
    return out

def changes(m,meta,ask):
    """How the last state moves when one thing in the question changes."""
    seen={}
    def states(rows):
        k=str([r['ids'] for r in rows])
        if k not in seen:seen[k]=last_states(m,rows,meta['pad'])
        return seen[k]
    return {k:states(b)-states(a) for k,(a,b) in pairs(ask).items()}

def survival(before,after):
    """Per layer: <new change, old change>, |old change|^2, |new change|^2, summed over questions. The first over the second is the share of the change that is left."""
    return {'why|'+k:torch.stack([(after[k]*d).sum((0,1,3)),d.square().sum((0,1,3)),after[k].square().sum((0,1,3))],1).numpy().astype(np.float32) for k,d in before.items()}

def acbq_r(m,streams,bits,size):
    """ACBQ-R of V6: gpu.quant_acbq without the checkpoints on disk."""
    opt=C['acbq'];layers=m.model.layers;count=opt['grid_samples']//C['cal_batch'];used=0
    require(0<count<=len(streams) and opt['max_blocks']==2,'Bad ACBQ-R settings')
    plan=acbq.analyze(layers,streams[:count],opt);fp=list(streams)
    for group in plan['groups']:
        log('ACBQ-R group',group,'/',len(layers));blocks=[layers[i] for i in group]
        params=acbq.begin(blocks,fp[:count],bits,size,opt)
        acbq.fit_group(blocks,params,fp,streams,bits,opt)
        with torch.no_grad():
            for j,block in enumerate(blocks):
                for k,b in enumerate(fp):fp[k]=run_layer(block,b)      # the reference moves on before the layer is compressed
                used+=codec.payload(acbq.materialize(block,params[j],bits,size))
                for k,b in enumerate(streams):streams[k]=run_layer(block,b)
        del params
    return used

def quantize(m,meta,cal,method,damping,graphs,bits=2):
    """Same steps as W2B-W2G."""
    m.eval().requires_grad_(False)
    parity(m,cal,meta['pad'])
    t=clock(m)
    with torch.no_grad():streams=hidden_batches(m,cal,meta['pad'],C['cal_batch'])
    used=acbq_r(m,streams,bits,C['group_size']) if method['solver']=='ACBQ' else arms.quantize(m,streams,bits,C['group_size'],method,damping,graphs)
    del streams
    gc.collect()
    if m.device.type=='cuda':torch.cuda.empty_cache()
    parity(m,cal,meta['pad'])
    return dict(quant_s=clock(m)-t,effective_bpw=8*used/quantizable(m),tokens=sum(len(x) for r in cal for x in r['ids']),damping=damping,bits=bits)

def begin(f):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)
    return load_model(weights(f),'cuda'),load(DATA/family(f)/'meta.json'),load(w2g_input('formats.json'))[family(f)]

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_job(folder,key,uid):
    f,s,a,k=key
    cal,ask=calibration(folder,f,s,k),questions(f,views())
    m,meta,spec=begin(f)
    t=clock(m)
    before=changes(m,meta,ask)
    info=quantize(m,meta,cal,arm(f,a),KINDS[k].get('damping',C['damping']),True,KINDS[k].get('bits',2))
    out=answers(m,meta,spec,ask)
    if repeats(key):info.update(compare(key,out,reference(old_name(f,s,k))))
    out.update(survival(before,changes(m,meta,ask)))
    finish(folder,job(*key),uid,out,dict(seconds=clock(m)-t,**info))

def compare(key,out,old):
    """A W2G run must come back. Otherwise the new numbers do not belong to the same system."""
    r=dict(exact=all(bool(np.array_equal(out[k],old[k])) for k in out),agreement=min(float((out[k]==old[k]).mean()) for k in out if k.endswith('-top')),
        max_abs=max(float(np.abs(out[k]-old[k]).max()) for k in out if not k.endswith('-top')))
    log('Repeat of',key,r)
    require(r['agreement']>=C['repeat_agreement'],f"The W2G run does not come back ({r['agreement']:.4f}). Stop and report this.")
    return r

def symbol_spots(a,b,letters):
    """Positions where two prompts that differ only in their letters differ, with the spelling of the letter in the first one."""
    require(len(a)==len(b),'Different lengths')
    spelling={x:k for pair in letters for k,x in enumerate(pair)};at=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    require(len(at)==6,f'Expected six symbol tokens, found {len(at)}')
    return at,[spelling[a[i]] for i in at]

def probe(m,meta,spec,ask,cal):
    """BF16 only. ask: letter questions with A/B/C and X/Y/Z. cal: calibration sets with the same text. Blurred symbols tell the model that letters are offered, not which."""
    letters=spec['letters'];out={}
    def read(rows,labels,blur=None):return read_answers(m,rows,labels,letters,meta['pad'],C['eval_batch'],blur)
    for code in CODES:
        a,x=ask[f'nli-ABC-{code}'],ask[f'nli-XYZ-{code}'];blur=[[symbol_spots(p,q,letters) for p,q in zip(r['ids'],s['ids'],strict=True)] for r,s in zip(a,x,strict=True)]
        for k,rows in (('ABC',a),('XYZ',x)):
            z,top=read(rows,[spec[k]['labels']]*len(rows),blur);z[...,:3]=z[...,order(code)].copy();out[f'blur|nli-{k}-{code}'],out[f'blur|nli-{k}-{code}-top']=z,top
    first,other=cal['CYC'],cal['KPR'];blur=[[symbol_spots(p,q,letters) for p,q in zip(r['ids'],s['ids'],strict=True)] for r,s in zip(first,other,strict=True)]
    for k,rows in cal.items():
        for tag,b in (('clear',None),('blur',blur)):out[f'{tag}|{k}'],out[f'{tag}|{k}-top']=read(rows,[spec['ABC']['labels']]*len(rows),b)
    return out

def run_probe(folder,f,uid):
    ask=questions(f,[f'nli-{k}-{v}' for k in ('ABC','XYZ') for v in CODES]);cal={k:calibration(folder,f,SEEDS[0],k) for k in C['probe_kinds']}
    m,meta,spec=begin(f)
    t=clock(m)
    out=probe(m,meta,spec,ask,cal)
    finish(folder,'probe-'+f,uid,out,dict(seconds=clock(m)-t))
