"""CPU only. Writes the calibration sets with the two frozen tokenizers. Nothing is downloaded here.

Every question, its order and its random draws are those of W2G and W2H. Only the pool of letters grows to A-Z.
Proof: with the old pool the same code gives back their files byte for byte. The test questions are read from their folders."""
import random,tempfile
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,log
from design import C,FAMILIES,TASKS,AZ,family,plan,questions,split,formats,outside,pinned

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')

def stored(p,h):
    """The question of V1-V6 with code 012. Used only to read the sentences back from the stored tokens."""
    rows=''.join(f'{x} = {m}\n' for x,m in zip('ABC',MEANING,strict=True))
    return f'Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one letter only, A, B or C.'

def mc(symbols,code,p,hyps):
    """W2G: the three hypotheses are the options and the entailed one is right. Digit i of the code is the option at symbol i."""
    a,b,c=symbols
    rows=''.join(f'{x}. {hyps[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f'Based only on the passage, choose the statement that must be true.\nPassage: {p}\n{rows}Answer with one letter only, {a}, {b} or {c}.'

def bele(symbols,x,order):
    """W2H: a passage, a question and four options. order: the option at each symbol."""
    a=symbols
    rows=''.join(f'{s}. {x["options"][k]}\n' for s,k in zip(a,order,strict=True))
    return f"Based only on the passage, choose the correct answer to the question.\nPassage: {x['passage']}\nQuestion: {x['question']}\n{rows}Answer with one letter only, {a[0]}, {a[1]}, {a[2]} or {a[3]}."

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

def spellings(t,f):
    """Both tokens of every letter A-Z: bare, and after a space."""
    out=[]
    for x in C['pool']:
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
                require(len(q)==2 and tokens(t,stored(*q))==r['ids'][j],'The text does not give back the stored tokens '+r['id'])
                p.add(q[0]);h.append(q[1])
            require(len(p)==1,'Different premises in one block')
            pair.append((p.pop(),h))
        out.append(pair)
    return out

def draw(task,s,i,j,pool):
    """The letters of row i, language j, of set s: the random stream of W2G and W2H."""
    n=len(C['tasks'][task]['usual'])
    return random.Random(digest(f'w2g-mc-{s}-{i}-{j}' if task=='mc' else f'w2h-{s}-{i}-{j}')).sample(pool,n)

def rows_mc(t,blocks,s,pool):
    """Questions only, never an answer. Every premise with the three orders of its statements."""
    return [dict(id=f'mc-{i}-{k}',code=C['rotation'][k],ids=[tokens(t,mc(draw('mc',s,3*i+k,j,pool),C['rotation'][k],p,h)) for j,(p,h) in enumerate(pair)]) for i,pair in enumerate(blocks) for k in range(3)]

def rows_bele(t,s,pool):
    """Questions only, never an answer. The right option takes the four places in turn."""
    out=[]
    for i,key in enumerate(split()[str(s)]):
        q=questions()[key];order=[(q['right']+k-i%4)%4 for k in range(4)]
        out.append(dict(id=f'{s}-{i}',ids=[tokens(t,bele(draw('bele',s,i,j,pool),x,order)) for j,x in enumerate(q['pair'])]))
    return out

def as_bytes(rows):
    """SHA-256 of the file that common.lines would write."""
    with tempfile.TemporaryDirectory() as d:lines(Path(d)/'x.jsonl',rows);return sha(Path(d)/'x.jsonl')

def set_name(f,s,t,c):return f'{f}-{t}-{c}-{s}.jsonl'

def set_names():return sorted({set_name(family(f),s,t,c) for f,s,t,c in plan()})

def build(f,t):
    """Every calibration set of one tokenizer. The set with the old pool must be the file of W2G or W2H."""
    out={};seen={}
    for task in TASKS:
        x=C['tasks'][task]
        for s in x['sets']:
            write=(lambda pool,b=texts(t,records(outside(C['older_sets'][f][str(s)]))):rows_mc(t,b,s,pool)) if task=='mc' else (lambda pool:rows_bele(t,s,pool))
            old,new=write(x['old_pool']),write(C['pool'])
            require(as_bytes(old)==C[x['package']]['inputs'][f'cal/{f}-{task}-MULTI-{s}.jsonl'],f'Not the shuffled set of {x["package"]} {f} {s}')
            require([[len(y) for y in r['ids']] for r in old]==[[len(y) for y in r['ids']] for r in new],'Token counts differ')
            for c,rows in (('MULTI',old),(AZ,new)):
                if set_name(f,s,task,c) in set_names():out[set_name(f,s,task,c)]=rows
            seen[f'{task}-{s}']=sum(set(draw(task,s,i,j,C['pool']))==set(x['outside']) for i in range(len(new)) for j in (0,1))
    log('Prepared',f,{k:sum(len(y) for r in rows for y in r['ids']) for k,rows in out.items()},'questions that offer exactly the letters of the test, in any order:',seen)
    return out

def answer_tokens():
    """Tokens of the offered symbols, as W2G and W2H wrote them."""
    return {f:{t:formats(t)[f] for t in TASKS} for f in FAMILIES}

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        spec=answer_tokens();names=[]
        for f in FAMILIES:
            t=open_tokenizer(f,(paths or {}).get(f) or find_tokenizer(f));az=spellings(t,f)
            for task in TASKS:
                x=C['tasks'][task];require(spec[f][task]['letters']==az[:len(x['old_pool'])],'Letter tokens differ from '+x['package'])
                require(all(a in az[C['pool'].index(s)] for k in (x['usual'],x['outside']) for s,a in zip(k,spec[f][task][k]['labels'],strict=True)),'Answer tokens are not letter tokens')
            spec[f]['pool']=az
            for n,rows in build(f,t).items():lines(dst/'cal'/n,rows);names.append(n)
        save(dst/'formats.json',spec)
        save(dst/'receipt.json',{'formats.json':sha(dst/'formats.json'),**{'cal/'+n:sha(dst/'cal'/n) for n in names}})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json'}|{'cal/'+n for n in set_names()} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    for t in TASKS:
        for f in FAMILIES:pinned(C['tasks'][t]['package'],f'eval/{f}.jsonl')
    return r
