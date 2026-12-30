"""CPU only. Writes every calibration set with the two frozen tokenizers. Nothing is downloaded here.

Outside this package it reads, after checking SHA-256: calibration sets of V4 and the test questions of W2G.
The shuffled sets that W2G also used must come out byte for byte the same."""
import random,tempfile
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,atomic,log
from design import C,KINDS,W2G,FAMILIES,premises,set_names,outside,w2g_input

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

def one_set(t,blocks,letters,codes,seed):
    """Questions only, never an answer. blocks: premises as text. The codes take turns, one per premise."""
    return [dict(id=f'nli-{i}-{k}',code=codes[i%len(codes)],ids=[tokens(t,nli(triple(seed,3*i+k,j) if letters=='random' else letters,codes[i%len(codes)],p,h[k])) for j,(p,h) in enumerate(pair)])
        for i,pair in enumerate(blocks) for k in range(3)]

def calibration(t,blocks,kind,seed):
    """blocks: seed -> premises as text. MULTI3 is the shuffled set of the seed followed by two more shuffled sets with other premises."""
    x=KINDS[kind];out=one_set(t,blocks[seed],x['letters'],x['codes'],seed)
    for s in x.get('extra',{}).get(str(seed),[]):out+=[dict(r,id=f"{s}-{r['id']}") for r in one_set(t,blocks[s],x['letters'],x['codes'],s)]
    return out

def same_lengths(a,b):
    require([[len(x) for x in r['ids']] for r in a]==[[len(x) for x in r['ids']] for r in b],'Token counts differ')

def build(f,t):
    """Every calibration set of one tokenizer. Every shuffled set, also inside MULTI3, must be the one that W2G used."""
    names=[(n.split('-')[1],int(n[:-6].rsplit('-',1)[1])) for n in set_names() if n.startswith(f+'-')];rows=older(f)
    blocks={s:texts(t,rows[s]) for s in sorted({e for k,s in names for e in (s,*KINDS[k].get('extra',{}).get(str(s),[]))})}
    for s in blocks:
        got=one_set(t,blocks[s],'random',C['rotation'],s);same_lengths(one_set(t,blocks[s],'ABC',C['rotation'],s),got)
        require(as_bytes(got)==W2G['inputs'][f'cal/{f}-nli-MULTI-{s}.jsonl'],f'Not the shuffled set of W2G {f} {s}')
    return {f'{f}-{k}-{s}.jsonl':calibration(t,blocks,k,s) for k,s in names}

def as_bytes(rows):
    """SHA-256 of the file that common.lines would write."""
    with tempfile.TemporaryDirectory() as d:lines(Path(d)/'x.jsonl',rows);return sha(Path(d)/'x.jsonl')

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        for f in FAMILIES:
            sets=build(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)))
            for n,rows in sets.items():lines(dst/'cal'/n,rows)
            log('Prepared',f,{n:sum(len(x) for r in rows for x in r['ids']) for n,rows in sets.items()})
        atomic(dst/'formats.json',lambda p:p.write_bytes(w2g_input('formats.json').read_bytes()))      # answer tokens of W2G
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json'),**{'cal/'+n:sha(dst/'cal'/n) for n in set_names()}})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json'}|{'cal/'+n for n in set_names()} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    require(r['formats.json']==W2G['inputs']['formats.json'],'Changed answer tokens')
    for k,v in r.items():require('-MULTI-' not in k or v==W2G['inputs']['cal/'+k[4:].replace('-MULTI-','-nli-MULTI-')],'Not the shuffled set of W2G '+k)
    return r

def check_w2g():
    """The test questions and answer tokens are read from W2G's own folder."""
    for f in FAMILIES:w2g_input(f'eval/{f}.jsonl')
    w2g_input('formats.json')
