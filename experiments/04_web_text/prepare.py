"""CPU only. Build the new-label prompt parts and the plain-text calibration sets with the two frozen tokenizers.

prepare_labels needs only the tokenizers. prepare_text needs the two C4 files named in protocol.json inside text/. Nothing is downloaded here."""
import gzip,json,random
from pathlib import Path
from common import BASE,sha,digest,require,load,lines,save,log
from design import C,DATA,FAMS,SEEDS,TEXT,arrays

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')
ABC=dict(symbols=['A','B','C'],word='letter')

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

def parts(t,fmt):
    """Token prefix per code, shared suffix, and the answer tokens. The probes differ right after 'Premise:' and before the last newline."""
    def ids(code,p,h,answer=None):
        chat=[dict(role='user',content=template(fmt,code,p,h))]
        if answer is None:return t.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
        return t.apply_chat_template(chat+[dict(role='assistant',content=answer)],tokenize=True)
    prefix,suffix={},None
    for code in C['codes']:
        x=[ids(code,'Apple','the cat'),ids(code,'House','a dog ?')]
        n=common_prefix(x);m=common_prefix([y[::-1] for y in x])
        require(suffix in (None,x[0][-m:]),'Suffix depends on the code')
        prefix[code],suffix=x[0][:n],x[0][-m:]
    require(len({len(v) for v in prefix.values()})==1 and len({tuple(v) for v in prefix.values()})==6,'Prefixes')
    base=ids('012','Apple','the cat');said=[]
    for s in fmt['symbols']:
        full=ids('012','Apple','the cat',s)
        require(full[:len(base)]==base,'Chat prefix changes with the answer')
        said.append(full[len(base):full.index(t.eos_token_id,len(base))])
    lead=common_prefix(said)
    require({len(x) for x in said}=={lead+1} and len({x[-1] for x in said})==3,f'Answers are not single tokens: {said}')
    return dict(prefix=prefix,suffix=suffix+said[0][:lead],labels=[x[-1] for x in said])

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
    out={'ABC':parts(t,ABC),**{k:parts(t,v) for k,v in C['formats'].items()}}
    meta=load(DATA/f/'meta.json')
    require(out['ABC']['labels']==meta['labels'],f+' label tokens differ from V6')
    base=arrays(f,'dev')
    for code in C['codes']:      # the builder must give back every stored prompt, token for token
        want=[x['ids'] for x in arrays(f,'dev',code)]
        require([x['ids'] for x in rebuild(base,out['ABC'],out['ABC'],code)]==want,f'{f}: rebuilt prompts differ at code {code}')
    return out

def documents(path,least):
    out=[]
    with gzip.open(path,'rt',encoding='utf8') as h:
        for line in h:
            x=' '.join(json.loads(line)['text'].split())
            if len(x)>=least:out.append(x)
    return out

def text_sets(f,t,docs):
    """One window of C4 per calibration prompt, with the same language, order and token count as the code-012 prompts.
    Documents are shared by both models and never by both seeds."""
    out={}
    bos=[t.bos_token_id] if f=='mistral' else []
    order={lang:sorted(range(len(x)),key=lambda i:digest(f'w2e-{lang}-{i}')) for lang,x in docs.items()}
    need=3*C['cal_premises']
    for k,s in enumerate(SEEDS):
        rows=[]
        for i,r in enumerate(arrays(f,f'cal{s}')):
            ids=[]
            for lang,x in zip(('en','vi'),r['ids'],strict=True):
                require(len(order[lang])>=need*len(SEEDS),f'Too few long {lang} documents')
                n=len(x)-len(bos)
                seq=t.encode(docs[lang][order[lang][k*need+i]],add_special_tokens=False)
                require(len(seq)>=n,'Document too short')
                start=random.Random(digest(f'w2e-window-{f}-{s}-{lang}-{i}')).randint(0,len(seq)-n)
                ids.append(bos+seq[start:start+n])
            rows.append(dict(id=f'c4-{s}-{i}',ids=ids))
        require([[len(x) for x in r['ids']] for r in rows]==[[len(x) for x in r['ids']] for r in arrays(f,f'cal{s}')],'Lengths')
        out[s]=rows
    return out

def source_files():
    out={}
    for lang,x in C['text']['files'].items():
        p=TEXT/Path(x['path']).name
        require(p.is_file(),f"Missing {p}. Get {C['text']['repo']}/{x['path']} at revision {C['text']['revision']} first.")
        require(p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],'Changed text file '+p.name)
        out[lang]=p
    return out

def prepare_labels(folder,paths=None):
    """New answer symbols. Needs only the tokenizers. Written once, then verified."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        spec={}
        for f in FAMS:
            spec[f]=formats(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)))
            log('Prepared labels',f,{k:v['labels'] for k,v in spec[f].items()})
        save(dst/'formats.json',spec)
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json')})
    return check_labels(folder)

def prepare_text(folder,paths=None,files=None):
    """C4 windows. Can run while the label-code jobs are on the GPU. The receipt is written last."""
    dst=folder/'inputs/text'
    if not (dst/'receipt.json').is_file():
        files=files or source_files()
        docs={lang:documents(p,C['text']['min_chars']) for lang,p in files.items()}
        log('Long documents',{k:len(v) for k,v in docs.items()})
        for f in FAMS:
            for s,rows in text_sets(f,open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f)),docs).items():lines(dst/text_name(f,s),rows)
            log('Prepared text',f)
        save(dst/'receipt.json',{text_name(f,s):sha(dst/text_name(f,s)) for f in FAMS for s in SEEDS})
    return check_text(folder)

def text_name(f,s):return f'{f}-text{s}.jsonl'

def check_labels(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json'} and sha(dst/'formats.json')==r['formats.json'],'Changed label inputs')
    return r

def check_text(folder):
    dst=folder/'inputs/text';r=load(dst/'receipt.json')
    require(set(r)=={text_name(f,s) for f in FAMS for s in SEEDS} and all(sha(dst/k)==v for k,v in r.items()),'Changed text inputs')
    return r
