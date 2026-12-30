"""One GPU job. The released tool compresses in a process of its own, our own code asks the questions in another one that never imports the tool. Test questions and plain text never reach the tool."""
import subprocess,sys,time
import numpy as np
import torch
from common import BASE,sha,save,load,log,require,records,atomic
from design import C,LANGS,BASIC,weights,write_npz,job,cal_name,check_answers,fresh,nli_views,four_views,asked,rows_of
from net import load_model,seed_all,inputs,batches,pad_batch

LAYERS=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')

def clock(m):
    if m.device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()

def order(code):
    """The three digits give the class of the three symbols. This index list puts symbol logits in E,N,C order, as in V6."""
    return np.argsort([int(x) for x in code]).tolist()

def written(folder,name):
    """A file of prepare.py, checked."""
    p=folder/'inputs'/name;require(sha(p)==load(folder/'inputs/receipt.json')[name],'Changed input '+name);return p

def calibration(folder,k,s):
    """768 prompts without answers, written by prepare.py."""
    rows=[x for r in records(written(folder,f'cal/{cal_name(k,s)}.jsonl')) for x in r['ids']]
    require(len(rows)==6*C['cal_premises'],'Unexpected calibration size')
    return rows

def prompts(p,names,size):
    out={v:[] for v in names}
    for r in records(p):
        if r['view'] in out:out[r['view']].append(dict(ids=r['ids']))
    require(all(len(x)==size(v) for v,x in out.items()),'Missing evaluation prompts')
    return out

def nli_questions(folder):
    """The test questions of W2G, written for this model."""
    return prompts(written(folder,'nli.jsonl'),nli_views(),rows_of)

def four_questions(folder):
    """The four-option questions of W2N, written for this model."""
    return prompts(written(folder,'four.jsonl'),four_views(),lambda v:len(asked(v,len(fresh()))))

def plain_text(folder):
    """language -> blocks of plain web text."""
    out={l:[] for l in LANGS}
    for r in records(written(folder,'text.jsonl')):out[r['lang']].append(r['ids'])
    require(all(len(x)==C['text']['blocks'] and all(len(y)==C['text']['tokens'] for y in x) for x in out.values()),'Missing plain text');return out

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

@torch.inference_mode()
def read_text(m,blocks,bs):
    """Mean loss per block of plain text, over every token after the first. exp of the mean over blocks is the perplexity."""
    m.eval();full=m.lm_head.weight.float();out=[]
    for part in batches(blocks,bs):
        ids=torch.tensor(part,device=full.device);h=m.model(input_ids=ids,use_cache=False).last_hidden_state
        for x,y in zip(h,ids):out.append(torch.nn.functional.cross_entropy(torch.nn.functional.linear(x[:-1].float(),full),y[1:]).item())
    return np.array(out,np.float32)

def answers(m,meta,ask,spec):
    """All given views in one pass, sorted by length, so every model sees exactly the same batches. NLI in E,N,C order, four options in symbol order."""
    rows=[r for x in ask.values() for r in x];labels=[spec[v.split('-')[1]]['labels'] for v,x in ask.items() for _ in x]
    z,top=read_answers(m,rows,labels,meta['spec']['letters'],meta['pad'],C['eval_batch']);out={};a=0
    for v,x in ask.items():
        b=a+len(x);y=z[a:b].copy()
        if v.startswith('nli'):y[...,:3]=z[a:b][...,order(v.split('-')[2])]
        out[v],out[v+'-top']=y,top[a:b];a=b
    return out

def every(m,meta,folder,nli):
    """The NLI questions first, then the four-option questions. Then the plain text."""
    return {**answers(m,meta,nli,meta['spec']),**answers(m,meta,four_questions(folder),meta['spec']),**{'text|'+l:read_text(m,x,C['text']['batch']) for l,x in plain_text(folder).items()}}

def compare(out,again):
    """Do the same questions give the same answers? out may hold more views."""
    r=dict(exact=all(bool(np.array_equal(out[k],again[k])) for k in again),agreement=min(float((out[k]==again[k]).mean()) for k in again if k.endswith('-top')))
    log('Asked twice',r);return r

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

def pack(w,size):
    """A compressed weight as it would be stored: the four values of every group and two bits per weight. Must give the weight back."""
    x=w.float().reshape(-1,size)+0.
    v=[x.amin(1)]
    for _ in range(3):
        y=torch.where(x>v[-1][:,None],x,torch.inf).amin(1);v.append(torch.where(y.isinf(),v[-1],y))
    v=torch.stack(v,1);c=(x[:,:,None]>v[:,None,:3]).sum(-1).to(torch.uint8).reshape(-1,4)
    out=dict(values=v.to(w.dtype),codes=c[:,0]|c[:,1]<<2|c[:,2]<<4|c[:,3]<<6,shape=list(w.shape))
    require(torch.equal(unpack(out),w),'The packed weight differs');return dict(out,values=out['values'].cpu(),codes=out['codes'].cpu())

def unpack(x):
    v,b=x['values'],x['codes'];c=torch.stack([b>>i&3 for i in (0,2,4,6)],1).reshape(len(v),-1)
    return v.gather(1,c.long()).reshape(x['shape'])

def compress(path,tokenizer,rows,pad,device):
    """The released AutoRound with its 2-bit preset and the recipe its documentation recommends for 2 bits. Only the prompts are ours.
    They are padded on the right to one length and come with a mask, so padding is hidden from attention and from the loss.
    One extra column of padding: the tool always hides the last position of a sample."""
    from auto_round import AutoRound
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).eval()
    n=max(map(len,rows))+1;r=C['tool']
    data=torch.utils.data.DataLoader([dict(input_ids=torch.tensor(x+[pad]*(n-len(x))),attention_mask=torch.tensor([1]*len(x)+[0]*(n-len(x)))) for x in rows],batch_size=8,shuffle=False)
    tool=AutoRound(m,tokenizer,scheme=r['scheme'],dataset=data,nsamples=len(rows),seqlen=n,device_map=device,enable_torch_compile=False,**r['give'])
    q=tool.quantize()[0];c,k=tool.quantize_config,tool.calibration_context
    used=dict(algorithm=type(c).__name__,iters=c.iters,batch=k.batch_size,samples=k.nsamples,padded=n,seed=tool.seed,lr=c.lr,minmax_lr=c.minmax_lr)
    want=dict(r['want'],batch=r['batch'],samples=len(rows),seed=r['seed'],minmax_lr=r['want']['lr']);require({k:used[k] for k in want}==want,f'Not the recommended recipe {used}')
    return q.cpu(),used

def put(m,new):
    """Copies the compressed weights (name -> tensor) into the model we ask. Everything else must be untouched, and no group may have more than four finite values. Returns the most values in one group and the packed weights."""
    old=dict(m.named_parameters());want={f'model.layers.{i}.{k}.weight' for i in range(len(m.model.layers)) for k in LAYERS};most=0;packed={}
    require(set(old)==set(new) and want<=set(old),'Different parameters')
    with torch.no_grad():
        for k,p in old.items():
            w=new[k].to(p.device,p.dtype)
            if k not in want:require(torch.equal(w,p),'The tool changed '+k);continue
            require(torch.isfinite(w).all(),'Non-finite weight '+k)
            n=levels(w,C['group_size']);most=max(most,n);require(n<=4,f'{n} values in one group');require(not torch.equal(w,p),'Not compressed '+k)
            packed[k]=pack(w,C['group_size']);p.copy_(w)
    require(most>2,f'{most} values in one group')
    return most,packed

def settings():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    seed_all(23005)

def begin(folder):
    settings()
    return load_model(weights(),'cuda'),dict(pad=C['pad'],spec=load(written(folder,'formats.json')))

def finish(folder,name,uid,scores,info):
    p=folder/'jobs'/(name+'.npz')
    write_npz(p,scores)
    save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20,**info))
    log('Saved',name,round(info['seconds'],1),'s')

def run_bf16(folder,uid):
    """The uncompressed model. The NLI questions are asked twice: there is no earlier run of this model to compare with."""
    m,meta=begin(folder);t=clock(m);nli=nli_questions(folder);out=every(m,meta,folder,nli);r=compare(out,answers(m,meta,nli,meta['spec']))
    require(r['agreement']>=C['repeat_agreement'],'The same questions give other answers the second time. Stop and report this.')
    check_answers(out,BASIC);finish(folder,BASIC,uid,out,dict(seconds=clock(m)-t,**r))

def part(folder,key):return folder/'tam'/(job(*key)+'.pt')
def kept(folder,key):return folder/'nen'/(job(*key)+'.pt')

def own(x):
    """A tensor that owns exactly its memory, so the file holds nothing else."""
    x=x.detach();return x if x.untyped_storage().nbytes()==x.numel()*x.element_size() else x.clone()

def run_tool(folder,key):
    """The only process that imports the tool. It gets the calibration prompts and writes the weights to a file."""
    from tokenizer import open_tokenizer
    rows=calibration(folder,*key);settings();t=time.monotonic()
    q,used=compress(weights(),open_tokenizer('llama'),rows,C['pad'],0)
    info=dict(quant_s=time.monotonic()-t,tool_peak_mib=torch.cuda.max_memory_allocated()/2**20,tokens=sum(map(len,rows)),**used)
    atomic(part(folder,key),lambda tmp:torch.save(dict(info=info,weights={n:own(x) for n,x in q.named_parameters()}),tmp))

def run_job(folder,key,uid):
    """The compressed weights stay on this machine in packed form (about 2.3 GB), so the model can be asked something else later without compressing it again."""
    t=time.monotonic()
    subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'tool','--name',job(*key)],cwd=BASE,check=True)
    x=torch.load(part(folder,key),map_location='cpu',weights_only=True,mmap=True)
    require('auto_round' not in sys.modules,'The tool must not be loaded in the process that asks')
    nli=nli_questions(folder);m,meta=begin(folder);whole=changes(m,meta,nli);most,packed=put(m,x['weights'])
    atomic(kept(folder,key),lambda tmp:torch.save(packed,tmp));del packed
    out=every(m,meta,folder,nli);out.update(survival(whole,changes(m,meta,nli)));check_answers(out,job(*key))
    finish(folder,job(*key),uid,out,dict(seconds=time.monotonic()-t,levels=most,packed_sha=sha(kept(folder,key)),**x['info']))
    del x;part(folder,key).unlink()
