"""CPU only. Writes every prompt of the test with the two frozen tokenizers. Nothing is downloaded here.

Outside this package it reads, after checking SHA-256, nine calibration sets of V4 that were never used at 2 bits."""
import random
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,log
from design import C,DATA,FAMILIES,NLI,MC,CODES,REPEAT_VIEWS,family,arrays,premises,hashed,scored,views,places,plan

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')

def nli(fmt,code,p,h):
    """English instruction of V1-V6. Digit i of the code is the meaning of symbol i (0=E, 1=N, 2=C)."""
    a,b,c=fmt['symbols']
    rows=''.join(f'{x} = {MEANING[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one {fmt['word']} only, {a}, {b} or {c}."

def mc(fmt,code,p,hyps):
    """Second task from the same sentences: the three hypotheses are the options and the entailed one is right. Digit i of the code is the option at symbol i."""
    a,b,c=fmt['symbols']
    rows=''.join(f'{x}. {hyps[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the passage, choose the statement that must be true.\nPassage: {p}\n{rows}Answer with one {fmt['word']} only, {a}, {b} or {c}."

def find_tokenizer(f):
    want=C['tokenizers'][f]
    for root in sorted(Path.home().glob('NLP-Quantization-*')):
        p=root/'work/cache'/want['snapshot']
        if all((p/k).is_file() and sha(p/k)==want[k] for k in ('tokenizer.json','tokenizer_config.json')):return p
    raise ValueError(f'No {f} tokenizer with the frozen hashes under ~/NLP-Quantization-*/work/cache')

def open_tokenizer(f,path):
    """Same construction as V3-V6."""
    from transformers import AutoTokenizer,PreTrainedTokenizerFast
    if f=='qwen':return AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    cfg=load(Path(path)/'tokenizer_config.json')
    return PreTrainedTokenizerFast(tokenizer_file=str(Path(path)/'tokenizer.json'),**{k:cfg[k] for k in ('bos_token','eos_token','unk_token','chat_template')})

def tokens(t,text,answer=None):
    chat=[dict(role='user',content=text)]
    if answer is None:return t.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
    return t.apply_chat_template(chat+[dict(role='assistant',content=answer)],tokenize=True)

def symbols(t,fmt):
    """Token of each symbol as an answer, and the tokens that always come before it (Mistral writes a separate space before a digit)."""
    text=nli(fmt,'012','Apple','the cat');base=tokens(t,text);said=[]
    for s in fmt['symbols']:
        full=tokens(t,text,s)
        require(full[:len(base)]==base,'Chat prefix changes with the answer')
        said.append(full[len(base):full.index(t.eos_token_id,len(base))])
    n=0
    while n<min(map(len,said)) and len({x[n] for x in said})==1:n+=1
    require({len(x) for x in said}=={n+1} and len({x[-1] for x in said})==3,f'Answers are not single tokens: {said}')
    return dict(lead=said[0][:n],labels=[x[-1] for x in said])

def spellings(t,f):
    """Both tokens of every calibration letter A-W: bare, and after a space."""
    out=[]
    for x in C['letters']:
        ids=[t.convert_tokens_to_ids(y) for y in (x,('Ġ' if f=='qwen' else '▁')+x)]
        require(None not in ids and t.unk_token_id not in ids and len(set(ids))==2 and all(t.decode([i]).strip()==x for i in ids),'Letter tokens '+x)
        out.append(ids)
    return out

def texts(t,rows):
    """Premise and hypotheses as text, per premise and language. Every stored prompt must come back token for token."""
    out=[]
    for i in range(0,len(rows),3):
        pair=[]
        for j in (0,1):
            p,h=set(),[]
            for r in rows[i:i+3]:
                s=t.decode(r['ids'][j],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                q=s[s.index('Premise: ')+9:s.rindex('\nAnswer with one letter only')].split('\nHypothesis: ')
                require(len(q)==2 and tokens(t,nli(C['formats']['ABC'],'012',*q))==r['ids'][j],'The text does not give back the stored tokens '+r['id'])
                p.add(q[0]);h.append(q[1])
            require(len(p)==1,'Different premises in one block')
            pair.append((p.pop(),h))
        out.append(pair)
    return out

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def older(f):
    """Code-012 prompts of the nine V4 calibration seeds: E, N, C rows of 128 premises in EN and VI. No premise is shared with any other set or with dev."""
    seen=set().union(*(v for k,v in premises().items() if k in ('dev','cal2609','cal2621')));out={}
    for s in (*NLI,*MC):
        rows=records(outside(C['older_sets'][f][str(s)]));pids={r['pid'] for r in rows}
        require(len(rows)==3*C['cal_premises'] and [r['y'] for r in rows]==[0,1,2]*C['cal_premises'] and len(pids)==C['cal_premises'] and
            all(len({r['pid'] for r in rows[i:i+3]})==1 for i in range(0,len(rows),3)),f'Premise blocks {f} {s}')
        require(not pids&seen,f'Premise overlap {f} {s}')
        seen|=pids;out[s]=rows
    return out

def triple(task,seed,row,j):
    """Three different letters from A-W for language j of one row."""
    return random.Random(digest(f'w2g-{task}-{seed}-{row}-{j}')).sample(C['letters'],3)

def calibration(t,blocks,task,kind,seed):
    """Questions only, never an answer. CYC: codes 012, 120, 201 in turn, one per premise in NLI and all three per premise in MC.
    KPR: the same prompts with K, P, R in place of A, B, C. MULTI: with three random letters, new ones in every prompt."""
    out=[]
    for i,pair in enumerate(blocks):
        for k in range(3):
            code=C['rotation'][i%3 if task=='nli' else k];ids=[]
            for j,(p,h) in enumerate(pair):
                fmt=dict(symbols=dict(CYC='ABC',KPR=C['control_letters']).get(kind) or triple(task,seed,3*i+k,j),word='letter')
                ids.append(tokens(t,nli(fmt,code,p,h[k]) if task=='nli' else mc(fmt,code,p,h)))
            out.append(dict(id=f'{task}-{i}-{k}',code=code,ids=ids))
    return out

def same_lengths(a,b):
    require([[len(x) for x in r['ids']] for r in a]==[[len(x) for x in r['ids']] for r in b],'Token counts differ')

def questions(t,blocks,view,where,spec):
    """Rows of one view: (premise, hypothesis) in NLI, premise in MC, each in EN and VI."""
    task,k,code=view.split('-');fmt=C['formats'][k];out=[]
    for i in where:
        for n in range(3 if task=='nli' else 1):
            out.append(dict(view=view,ids=[tokens(t,nli(fmt,code,p,h[n]) if task=='nli' else mc(fmt,code,p,h))+spec[k]['lead'] for p,h in blocks[i]]))
    return out

def set_name(f,s,c):return f'{f}-{c}-{s}.jsonl'

def set_names():return sorted({set_name(family(f),s,c) for f,s,_,_,c in plan()})

def build(f,t):
    """Everything for one tokenizer."""
    spec={k:symbols(t,v) for k,v in C['formats'].items()}
    require(spec['ABC']==dict(lead=[],labels=load(DATA/f/'meta.json')['labels']),f+' label tokens differ from V6')
    dev=texts(t,arrays(f,'dev'))
    for code in CODES:      # the writer must give back every stored dev prompt and the W2C-W2F calibration set
        got=questions(t,dev,f'nli-ABC-{code}',range(len(dev)),spec)
        require([r['ids'] for r in got]==[r['ids'] for r in arrays(f,'dev',code)],f'{f}: rewritten prompts differ at code {code}')
    first=texts(t,arrays(f,'cal2609'))
    require([r['ids'] for r in calibration(t,first,'nli','CYC',2609)]==[r['ids'] for r in arrays(f,'cal2609','CYC')],f+': rotation differs from W2C-W2F')
    order=scored();out={f'eval/{f}.jsonl':[r for v in views() for r in questions(t,dev,v,[order[i] for i in places(v)],spec)]}
    if f=='qwen':out['eval/repeat.jsonl']=[r for v in REPEAT_VIEWS for r in questions(t,dev,'nli-'+v,hashed()[:C['scored_premises']],spec)]
    rows=older(f);names=set_names();total={}
    for s in (*NLI,*MC):
        task='nli' if s in NLI else 'mc';need=[c for c in ('CYC','KPR','MULTI') if set_name(f,s,f'{task}-{c}') in names]
        if not need:continue
        blocks=texts(t,rows[s]);sets={c:calibration(t,blocks,task,c,s) for c in need}
        for c,x in sets.items():same_lengths(sets['CYC'],x);out['cal/'+set_name(f,s,f'{task}-{c}')]=x
        total[s]=sum(len(x) for r in sets['CYC'] for x in r['ids'])
    spec['letters']=spellings(t,f)
    require(all(x in y for x,y in zip(spec['ABC']['labels'],spec['letters'])),'Label tokens are not among the letter tokens')
    log('Prepared',f,{k:v['labels'] for k,v in spec.items() if k!='letters'},'calibration tokens',total)
    return spec,out

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        spec={};files={}
        for f in FAMILIES:
            spec[f],new=build(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)))
            for k,rows in new.items():lines(dst/k,rows);files[k]=sha(dst/k)
        save(dst/'formats.json',spec)
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json'),**files})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json','eval/repeat.jsonl',*(f'eval/{f}.jsonl' for f in FAMILIES)}|{'cal/'+k for k in set_names()} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    return r
