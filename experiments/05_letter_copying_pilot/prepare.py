"""CPU only. Build the label formats and every calibration set with the two frozen tokenizers. Nothing is downloaded here.

Outside this package it reads, after checking SHA-256: two calibration sets of V5.1, the C4 windows of W2E and the two C4 files of W2E."""
import gzip,json,random
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,log
from design import C,DATA,TEAM,SEEDS,FROZEN,CODES,arrays,premises

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')

def template(fmt,code,p,h):
    """English instruction of V1-V6. Digit i of the code is the meaning of symbol i (0=E, 1=N, 2=C)."""
    a,b,c=fmt['symbols']
    rows=''.join(f'{x} = {MEANING[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one {fmt['word']} only, {a}, {b} or {c}."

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

def common_prefix(seqs):
    n=0
    while n<min(map(len,seqs)) and len({x[n] for x in seqs})==1:n+=1
    return n

def tokens(t,fmt,code,p,h,answer=None):
    chat=[dict(role='user',content=template(fmt,code,p,h))]
    if answer is None:return t.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
    return t.apply_chat_template(chat+[dict(role='assistant',content=answer)],tokenize=True)

def edges(t,fmt,code):
    """Tokens before the premise and after the hypothesis. The probes differ right after 'Premise:' and before the last newline."""
    x=[tokens(t,fmt,code,'Apple','the cat'),tokens(t,fmt,code,'House','a dog ?')]
    return x[0][:common_prefix(x)],x[0][-common_prefix([y[::-1] for y in x]):]

def parts(t,fmt):
    """Token prefix per code, shared suffix, and the answer tokens."""
    prefix,suffix={},None
    for code in CODES:
        prefix[code],last=edges(t,fmt,code)
        require(suffix in (None,last),'Suffix depends on the code')
        suffix=last
    require(len({len(v) for v in prefix.values()})==1 and len({tuple(v) for v in prefix.values()})==6,'Prefixes')
    base=tokens(t,fmt,'012','Apple','the cat');said=[]
    for s in fmt['symbols']:
        full=tokens(t,fmt,'012','Apple','the cat',s)
        require(full[:len(base)]==base,'Chat prefix changes with the answer')
        said.append(full[len(base):full.index(t.eos_token_id,len(base))])
    n=common_prefix(said)
    require({len(x) for x in said}=={n+1} and len({x[-1] for x in said})==3,f'Answers are not single tokens: {said}')
    return dict(prefix=prefix,suffix=suffix+said[0][:n],lead=said[0][:n],labels=[x[-1] for x in said])

def body(row_ids,abc):
    """Tokens between the code table and the final instruction: premise and hypothesis."""
    a,b=len(abc['prefix']['012']),len(abc['suffix'])
    return row_ids[a:-b]

def rebuild(rows,abc,part,code):
    """Rewrite code-012 ABC prompts in another format and code. Premise and hypothesis tokens stay the same."""
    out=[]
    for r in rows:
        for x in r['ids']:
            require(x[:len(abc['prefix']['012'])]==abc['prefix']['012'] and x[-len(abc['suffix']):]==abc['suffix'],'Unexpected prompt')
        out.append(dict(id=r['id'],ids=[part['prefix'][code]+body(x,abc)+part['suffix'] for x in r['ids']]))
    return out

def formats(f,t):
    out={k:parts(t,v) for k,v in C['formats'].items()}
    require(out['ABC']['labels']==load(DATA/f/'meta.json')['labels'],f+' label tokens differ from V6')
    base=arrays(f,'dev')
    for code in CODES:      # the builder must give back every stored prompt, token for token
        want=[x['ids'] for x in arrays(f,'dev',code)]
        require([x['ids'] for x in rebuild(base,out['ABC'],out['ABC'],code)]==want,f'{f}: rebuilt prompts differ at code {code}')
    return out

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(('bytes' not in x or p.stat().st_size==x['bytes']) and sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def one_code(f):
    """Code-012 prompts of the four calibration seeds: E, N, C rows of 128 premises in EN and VI."""
    out={s:arrays(f,f'cal{s}') for s in FROZEN};used=premises()
    seen=used['dev']|set().union(*(used[f'cal{s}'] for s in FROZEN))
    for s in SEEDS[len(FROZEN):]:
        rows=records(outside(C['older_sets'][f][str(s)]));pids={r['pid'] for r in rows}
        require(len(rows)==3*C['cal_premises'] and [r['y'] for r in rows]==[0,1,2]*C['cal_premises'] and len(pids)==C['cal_premises'] and
            all(len({r['pid'] for r in rows[i:i+3]})==1 for i in range(0,len(rows),3)),f'Premise blocks {f} {s}')
        require(not pids&seen,f'Premise overlap {f} {s}')
        seen|=pids;out[s]=rows
    return {s:[dict(id=r['id'],ids=r['ids']) for r in rows] for s,rows in out.items()}

def rotate(rows,abc):
    """CYC: codes 012, 120, 201 in turn, one code per premise."""
    out=[]
    for i in range(0,len(rows),3):
        code=C['rotation'][i//3%3]
        out+=[dict(r,code=code) for r in rebuild(rows[i:i+3],abc,abc,code)]
    return out

def letters(seed,i,j):
    """Three different letters from A-W for language j of row i."""
    return random.Random(digest(f'w2f-multi-{seed}-{i}-{j}')).sample(C['letters'],3)

def many(rows,t,spec,seed):
    """MULTI: the CYC prompts with three random letters in place of A, B, C. Text, code and length stay the same."""
    abc,xyz=spec['ABC'],spec['XYZ'];out=[]
    whole=lambda p,c:p['prefix'][c]+p['suffix']
    spots={c:[a!=b for a,b in zip(whole(abc,c),whole(xyz,c),strict=True)] for c in C['rotation']}
    require(all(sum(v)==6 for v in spots.values()),'Expected six symbol tokens per prompt')
    for i,r in enumerate(rows):
        code=C['rotation'][i//3%3];ids=[]
        for j,x in enumerate(r['ids']):
            a,b=edges(t,dict(symbols=letters(seed,i,j),word='letter'),code);b=b+abc['lead']
            require(len(a)==len(abc['prefix'][code]) and all(p==q or s for p,q,s in zip(a+b,whole(abc,code),spots[code],strict=True)),'Only the six symbol tokens may differ')
            ids.append(a+body(x,abc)+b)
        out.append(dict(id=r['id'],code=code,ids=ids))
    return out

def same_lengths(a,b):
    require([[len(x) for x in r['ids']] for r in a]==[[len(x) for x in r['ids']] for r in b],'Token counts differ')

def mix(task,text):
    """FragCal-DC uses 128 generic and 80 task documents. Same share here, counted in premises and spread evenly."""
    k,n=C['mix_task_premises'],C['cal_premises']
    same_lengths(task,text)
    return [dict(id=r['id'],ids=r['ids']) for i,(a,b) in enumerate(zip(task,text,strict=True)) for r in [a if (i//3+1)*k//n>i//3*k//n else b]]

def documents(path,least):
    out=[]
    with gzip.open(path,'rt',encoding='utf8') as h:
        for line in h:
            x=' '.join(json.loads(line)['text'].split())
            if len(x)>=least:out.append(x)
    return out

def long_windows(f,t,docs):
    """64 English and 64 Vietnamese C4 windows of 2,048 tokens, one per document."""
    n,k=C['long']['tokens'],C['long']['windows'];bos=[t.bos_token_id] if f=='mistral' else [];cols=[]
    for lang in ('en','vi'):
        got=[]
        for i in sorted(range(len(docs[lang])),key=lambda i:digest(f'w2f-long-{lang}-{i}')):
            seq=t.encode(docs[lang][i],add_special_tokens=False);m=n-len(bos)
            if len(seq)<m:continue
            start=random.Random(digest(f'w2f-window-{f}-{lang}-{i}')).randint(0,len(seq)-m)
            got.append(bos+seq[start:start+m])
            if len(got)==k:break
        require(len(got)==k,f'Too few long {lang} documents')
        cols.append(got)
    return [dict(id=f'c4-long-{i}',ids=[a,b]) for i,(a,b) in enumerate(zip(*cols,strict=True))]

def set_name(f,s,c):return f'{f}-{c}-{s}.jsonl'

def set_names():
    return [set_name(f,s,c) for f in TEAM for s,c in [(s,c) for s in SEEDS for c in ('K012','CYC','MULTI')]+[(s,'MIX') for s in FROZEN]+[(SEEDS[0],'LONG')]]

def build(f,t,docs):
    """Label formats and all calibration sets of one tokenizer."""
    spec=formats(f,t);base=one_code(f);out={}
    for s in SEEDS:
        cyc,multi=rotate(base[s],spec['ABC']),many(base[s],t,spec,s)
        same_lengths(cyc,base[s]);same_lengths(multi,base[s])
        if s in FROZEN:
            require([r['ids'] for r in cyc]==[r['ids'] for r in arrays(f,f'cal{s}','CYC')],f'{f} {s}: rotation differs from W2C-W2E')
            out[set_name(f,s,'MIX')]=mix(base[s],records(outside(C['text_sets'][f][str(s)])))
        out.update({set_name(f,s,'K012'):base[s],set_name(f,s,'CYC'):cyc,set_name(f,s,'MULTI'):multi})
    out[set_name(f,SEEDS[0],'LONG')]=long_windows(f,t,docs)
    return spec,out

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        docs={k:documents(outside(x),C['long']['min_chars']) for k,x in C['text']['files'].items()};spec={}
        log('Long documents',{k:len(v) for k,v in docs.items()})
        for f in TEAM:
            spec[f],sets=build(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)),docs)
            for name,rows in sets.items():lines(dst/'cal'/name,rows)
            log('Prepared',f,{k:v['labels'] for k,v in spec[f].items()},{k:sum(len(x) for r in v for x in r['ids']) for k,v in sets.items()})
        save(dst/'formats.json',spec)
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json'),**{'cal/'+k:sha(dst/'cal'/k) for k in set_names()}})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json'}|{'cal/'+k for k in set_names()} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    return r
