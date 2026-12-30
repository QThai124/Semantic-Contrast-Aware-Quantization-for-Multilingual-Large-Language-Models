"""One GPU job. The released tool compresses in a process of its own, our own code asks the questions in another one that never imports the tool. Test questions never reach the tool."""
import subprocess,sys,time
import numpy as np
import torch
from common import BASE,sha,save,load,log,require,records,atomic
from design import C,MIXED,BASIC,weights,write_npz,job,cal_name,check_answers,fresh,nli_views,four_views,asked,rows_of,outside,old_answers
from net import load_model,seed_all,inputs,batches,pad_batch

LAYERS=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """The three digits give the class of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return np.argsort([int(x) for x in code]).tolist()

def calibration(folder,k,s):
    """768 prompts without answers. K012 and WIDE: the files of V4 and W2L, pinned in protocol.json. MIXFIX and MIX: written by prepare.py."""
    n=cal_name(k,s);p=folder/f'inputs/cal/{n}.jsonl'
    if k in MIXED:require(sha(p)==load(folder/'inputs/receipt.json')[f'cal/{n}.jsonl'],'Changed calibration set '+n)
    else:p=outside(C['calibration'][n])
    rows=[x for r in records(p) for x in r['ids']]
    require(len(rows)==6*C['cal_premises'],'Unexpected calibration size')
    return rows

def prompts(p,names,size):
    out={v:[] for v in names}
    for r in records(p):
        if r['view'] in out:out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==size(v) for v,x in out.items()),'Missing evaluation prompts')
    return out

def nli_questions():
    """W2G's own test questions."""
    return prompts(outside(C['questions']),nli_views(),rows_of)

def four_questions():
    """The four-option questions of W2N."""
    return prompts(outside(C['four']),four_views(),lambda v:len(asked(v,len(fresh()))))

@torch.inference_mode()
def read_answers(m,rows,labels,letters,pad,bs):
    """Same as W2G and W2H. labels: the n offered answer tokens of each row, n is the same in all rows. letters: both tokens of each letter A-W.
    2n+2 numbers per prompt: logits of the offered symbols, of the first n letters (larger spelling), of the best letter A-W, and log-sum-exp. Then the token that wins over the whole vocabulary."""
    m.eval()
    full=m.lm_head.weight.float();require(m.lm_head.bias is None,'Expected a bias-free LM head')
    k=len(labels[0]);labels,letters=torch.tensor(labels,device=full.device),torch.tensor(letters,device=full.device)
    out,top=np.zeros((len(rows),2,2*k+2),np.float32),np.zeros((len(rows),2),np.int32)
    for batch in batches(sorted(inputs(rows),key=lambda item:(len(item[2]),item[0],item[1])),bs):
        ids,n=pad_batch(batch,pad,full.device)
        h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        z=torch.nn.functional.linear(h[torch.arange(len(n),device=n.device),n-1].float(),full)
        said=z[:,letters].amax(-1)
        v=torch.cat((z.gather(1,labels[[i for i,_,_ in batch]]),said[:,:k],said.amax(1,keepdim=True),z.logsumexp(1,keepdim=True)),1).cpu().numpy()
        w=z.argmax(1).cpu().numpy()
        for (i,l,_),a,b in zip(batch,v,w,strict=True):out[i,l],top[i,l]=a,b
    require(np.isfinite(out).all(),'Non-finite scores')
    return out,top

def answers(m,meta,ask,spec):
    """All given views in one pass, sorted by length, so every model sees exactly the same batches. NLI in E,N,C order, four options in symbol order."""
    rows=[r for x in ask.values() for r in x];labels=[spec[v.split('-')[1]]['labels'] for v,x in ask.items() for _ in x]
    z,top=read_answers(m,rows,labels,meta['spec']['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy()
        if v.startswith('nli'):y[...,:3]=z[a:b][...,order(v.split('-')[2])]
        out[v],out[v+'-top']=y,top[a:b];a=b
    return out

def every(m,meta,nli):
    """The NLI questions first, then the four-option questions, in the batches of W2N."""
    return {**answers(m,meta,nli,meta['spec']),**answers(m,meta,four_questions(),meta['four'])}

def compare(name,out):
    """Do the answers of W2N come back?"""
    old=old_answers(name)
    r=dict(exact=all(bool(np.array_equal(out[k],old[k])) for k in old),agreement=min(float((out[k]==old[k]).mean()) for k in old if k.endswith('-top')))
    log('Repeat of W2N',name,r);return r

def pairs(ask):
    """Test questions that differ in one thing only: the letters, letters against digits, the label code, or the hypothesis (entailed against contradicted). As in W2I."""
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

def levels(w,size):
    """Largest number of different values inside one group of weights."""
    x=w.float().reshape(-1,size).sort(1).values
    return int((x[:,1:]!=x[:,:-1]).sum(1).max())+1

def compress(path,tokenizer,rows,pad,device,bits):
    """The released AutoRound with its preset for this number of bits, always with the recipe its documentation recommends for 2 bits. Only the prompts are ours.
    They are padded on the right to one length and come with a mask, so padding is hidden from attention and from the loss.
    One extra column of padding: the tool always hides the last position of a sample."""
    from auto_round import AutoRound
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).eval()
    n=max(map(len,rows))+1;r=C['tool']
    data=torch.utils.data.DataLoader([dict(input_ids=torch.tensor(x+[pad]*(n-len(x))),attention_mask=torch.tensor([1]*len(x)+[0]*(n-len(x)))) for x in rows],batch_size=8,shuffle=False)
    tool=AutoRound(m,tokenizer,scheme=r['scheme'].format(bits),dataset=data,nsamples=len(rows),seqlen=n,device_map=device,enable_torch_compile=False,**r['give'])
    q=tool.quantize()[0];c,k=tool.quantize_config,tool.calibration_context
    used=dict(bits=bits,algorithm=type(c).__name__,iters=c.iters,batch=k.batch_size,samples=k.nsamples,padded=n,seed=tool.seed,lr=c.lr,minmax_lr=c.minmax_lr)
    lr=r['lr'][str(bits)];want=dict(r['want'],batch=r['batch'],samples=len(rows),seed=r['seed'],lr=lr,minmax_lr=lr);require({k:used[k] for k in want}==want,f'Not the recommended recipe at {bits} bits {used}')
    return q.cpu(),used

def put(m,new,bits):
    """Copies the compressed weights (name -> tensor) into the model we ask. Everything else must be untouched. No group may have more than 2^bits finite values, and at least one must have more than half of that."""
    old=dict(m.named_parameters());want={f'model.layers.{i}.{k}.weight' for i in range(len(m.model.layers)) for k in LAYERS};most=0
    require(set(old)==set(new) and want<=set(old),'Different parameters')
    with torch.no_grad():
        for k,p in old.items():
            w=new[k].to(p.device,p.dtype)
            if k not in want:require(torch.equal(w,p),'The tool changed '+k);continue
            require(torch.isfinite(w).all(),'Non-finite weight '+k)
            most=max(most,levels(w,C['group_size']));require(not torch.equal(w,p),'Not compressed '+k);p.copy_(w)
    require(2**(bits-1)<most<=2**bits,f'{most} values in one group')
    return most

def settings():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)

def begin(folder):
    settings()
    spec,four=(load(folder/'inputs'/n)['qwen'] for n in ('formats.json','four-formats.json'))
    return load_model(weights(),'cuda'),dict(pad=C['pad'],spec=spec,four=four)

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_bf16(folder,uid):
    """This environment must still give back the answers of W2N."""
    m,meta=begin(folder);t=clock(m);out=every(m,meta,nli_questions());r=compare(BASIC,out)
    require(r['agreement']>=C['repeat_agreement'],'The uncompressed model does not come back in this environment. Stop and report this.')
    finish(folder,BASIC,uid,out,dict(seconds=clock(m)-t,**r))

def part(folder,key):return folder/'tam'/(job(*key)+'.pt')

def own(x):
    """A tensor that owns exactly its memory, so the file holds nothing else."""
    x=x.detach();return x if x.untyped_storage().nbytes()==x.numel()*x.element_size() else x.clone()

def run_tool(folder,key):
    """The only process that imports the tool. It gets the calibration prompts and writes the weights to a file."""
    from tokenizer import open_tokenizer
    b,k,s=key;rows=calibration(folder,k,s);settings();t=time.monotonic()
    q,used=compress(weights(),open_tokenizer('qwen'),rows,C['pad'],0,b)
    info=dict(quant_s=time.monotonic()-t,tool_peak_mib=torch.cuda.max_memory_allocated()/2**20,tokens=sum(map(len,rows)),**used)
    atomic(part(folder,key),lambda tmp:torch.save(dict(info=info,weights={n:own(x) for n,x in q.named_parameters()}),tmp))

def run_job(folder,key,uid):
    t=time.monotonic()
    subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'tool','--name',job(*key)],cwd=BASE,check=True)
    x=torch.load(part(folder,key),map_location='cpu',weights_only=True,mmap=True)
    require('auto_round' not in sys.modules,'The tool must not be loaded in the process that asks')
    nli=nli_questions();m,meta=begin(folder);whole=changes(m,meta,nli);most=put(m,x['weights'],key[0])
    out=every(m,meta,nli);out.update(survival(whole,changes(m,meta,nli)));check_answers(out,job(*key))
    finish(folder,job(*key),uid,out,dict(seconds=time.monotonic()-t,levels=most,**x['info']))
    del x;part(folder,key).unlink()
