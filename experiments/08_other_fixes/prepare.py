"""CPU only. Writes every calibration set with the two frozen tokenizers. Nothing is downloaded here.

Outside this package it reads, after checking SHA-256: nine calibration sets of V4, the test questions of W2G and the two C4 files of W2E.
Sets that W2G also used must come out byte for byte the same."""
import gzip,json,random
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,atomic,log
from design import C,KINDS,W2G,FAMILIES,SEEDS,family,premises,set_names,outside,w2g_input

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')

def nli(symbols,code,p,h):
    """English instruction of V1-V6. Digit i of the code is the meaning of symbol i (0=E, 1=N, 2=C)."""
    a,b,c=symbols
    rows=''.join(f'{x} = {MEANING[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one letter only, {a}, {b} or {c}."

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

def tokens(t,text):return t.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True)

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
                require(len(q)==2 and tokens(t,nli('ABC','012',*q))==r['ids'][j],'The text does not give back the stored tokens '+r['id'])
                p.add(q[0]);h.append(q[1])
            require(len(p)==1,'Different premises in one block')
            pair.append((p.pop(),h))
        out.append(pair)
    return out

def older(f):
    """Code-012 prompts of the V4 calibration seeds: E, N, C rows of 128 premises in EN and VI. No premise is shared with any other set or with dev."""
    seen=set().union(*(v for k,v in premises().items() if k in ('dev','cal2609','cal2621')));out={}
    for s,x in C['older_sets'][f].items():
        rows=records(outside(x));pids={r['pid'] for r in rows}
        require(len(rows)==3*C['cal_premises'] and [r['y'] for r in rows]==[0,1,2]*C['cal_premises'] and len(pids)==C['cal_premises'] and
            all(len({r['pid'] for r in rows[i:i+3]})==1 for i in range(0,len(rows),3)),f'Premise blocks {f} {s}')
        require(not pids&seen,f'Premise overlap {f} {s}')
        seen|=pids;out[int(s)]=rows
    return out

def triple(seed,row,j):
    """Three different letters from A-W for language j of one row. The same letters as in W2G."""
    return random.Random(digest(f'w2g-nli-{seed}-{row}-{j}')).sample(C['letters'],3)

def picked(i,k,n):
    """k of n premises, evenly spread."""
    return (i+1)*k//n>i*k//n

def documents(path):
    out=[]
    with gzip.open(path,'rt',encoding='utf8') as h:
        for line in h:
            x=' '.join(json.loads(line)['text'].split())
            if len(x)>=C['text']['min_chars']:out.append(x)
    return out

def windows(f,t,docs,seed,row,like):
    """One C4 window per language with the token counts of the prompt it replaces. W2E used the first 768 documents of each language, here the next ones."""
    out=[];bos=[t.bos_token_id] if f=='mistral' else []
    at=(2+SEEDS.index(seed))*3*C['cal_premises']+row
    for lang,x in zip(('en','vi'),like,strict=True):
        order=docs[lang+'-order'];require(at<len(order),f'Too few long {lang} documents')
        n=len(x)-len(bos);seq=t.encode(docs[lang][order[at]],add_special_tokens=False);require(len(seq)>=n,'Document too short')
        start=random.Random(digest(f'w2i-window-{f}-{seed}-{lang}-{row}')).randint(0,len(seq)-n);out.append(bos+seq[start:start+n])
    return out

def calibration(f,t,blocks,kind,seed,docs=None):
    """Questions only, never an answer. blocks: seed -> premises as text. The codes take turns, one per premise."""
    x=KINDS[kind];out=[]
    for i,pair in enumerate(blocks[seed]):
        many=x['letters']=='random' or picked(i,x.get('random_premises',0),len(blocks[seed]))
        fixed=x.get('other_letters',x['letters']) if i%2 else x['letters']      # TWO: two letter sets take turns
        code=x['codes'][i%len(x['codes'])];plain=picked(i,x.get('text_premises',0),len(blocks[seed]))
        for k in range(3):
            row=3*i+k;ids=[tokens(t,nli(triple(seed,row,j) if many else fixed,code,p,h[k])) for j,(p,h) in enumerate(pair)]
            out.append(dict(id=f'c4-{i}-{k}',ids=windows(f,t,docs,seed,row,ids)) if plain else dict(id=f'nli-{i}-{k}',code=code,ids=ids))
    for s in x.get('extra',{}).get(str(seed),[]):out+=[dict(r,id=f"{s}-{r['id']}") for r in calibration(f,t,blocks,'CYC',s)]
    return out

def same_lengths(a,b):
    require([[len(x) for x in r['ids']] for r in a]==[[len(x) for x in r['ids']] for r in b],'Token counts differ')

def build(f,t,docs):
    """Every calibration set of one tokenizer."""
    names=[n for n in set_names() if n.startswith(f+'-')];need={}
    for n in names:need.setdefault(int(n.rsplit('-',1)[1][:-6]),[]).append(n.split('-')[1])
    rows=older(f);seeds={*need,*(e for s,kk in need.items() for k in kk for e in KINDS[k].get('extra',{}).get(str(s),[]))}
    blocks={s:texts(t,rows[s]) for s in sorted(seeds)};out={}
    for s,kk in need.items():
        base=calibration(f,t,blocks,'CYC',s)
        for k in kk:
            got=calibration(f,t,blocks,k,s,docs);same_lengths(base,got[:len(base)]);out[f'{f}-{k}-{s}.jsonl']=got
    return out

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        docs=None
        if any(n.split('-')[1]=='TEXT' for n in set_names()):
            docs={k:documents(outside(dict(path=C['text']['folder']+'/'+Path(x['path']).name,sha256=x['sha256']))) for k,x in C['text']['files'].items()}
            docs.update({k+'-order':sorted(range(len(docs[k])),key=lambda i:digest(f'w2e-{k}-{i}')) for k in ('en','vi')})
        for f in FAMILIES:
            sets=build(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)),docs)
            for n,rows in sets.items():lines(dst/'cal'/n,rows)
            log('Prepared',f,{n:sum(len(x) for r in rows for x in r['ids']) for n,rows in sets.items()})
        atomic(dst/'formats.json',lambda p:p.write_bytes(w2g_input('formats.json').read_bytes()))      # answer tokens of W2G
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json'),**{'cal/'+n:sha(dst/'cal'/n) for n in set_names()}})
    return check_inputs(folder)

def same_as_w2g(name,value):
    f,k,s=name[:-6].split('-');old=W2G['inputs'].get(f'cal/{f}-nli-{k}-{s}.jsonl')
    return old in (None,value)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json'}|{'cal/'+n for n in set_names()} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    require(r['formats.json']==W2G['inputs']['formats.json'],'Changed answer tokens')
    for k,v in r.items():require(k=='formats.json' or same_as_w2g(k[4:],v),'Not the set that W2G used '+k)
    return r

def check_w2g():
    """The test questions and answer tokens are read from W2G's own folder."""
    for f in FAMILIES:w2g_input(f'eval/{f}.jsonl')
    w2g_input('formats.json')
