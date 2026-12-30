"""CPU only. Writes the new calibration sets with the two frozen tokenizers. Nothing is downloaded here.
WIDE: the questions of W2G and W2J, and the kind of answer symbol changes from prompt to prompt. TEXT: plain passages, the kind of data the tool uses when you give it none.
K012: the prompts of W2G as they are.
The same writer must first give back W2G's CYC and MULTI prompts token for token."""
import gzip,json,random
from pathlib import Path
from common import sha,digest,require,load,lines,records,save,log,atomic
from design import C,MODELS,SEEDS,cal_name,cal_names,family,outside,plan
from tokenizer import open_tokenizer

MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')
ABC=dict(symbols='ABC',word='letter')

def nli(fmt,code,p,h):
    """English instruction of V1-V6. Digit i of the code is the meaning of symbol i (0=E, 1=N, 2=C)."""
    a,b,c=fmt['symbols']
    rows=''.join(f'{x} = {MEANING[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one {fmt['word']} only, {a}, {b} or {c}."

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
                require(len(q)==2 and tokens(t,nli(ABC,'012',*q))==r['ids'][j],'The text does not give back the stored tokens '+r['id'])
                p.add(q[0]);h.append(q[1])
            require(len(p)==1,'Different premises in one block')
            pair.append((p.pop(),h))
        out.append(pair)
    return out

def triple(s,row,j):
    """MULTI: three different letters from A-W for language j of one row. The draw of W2G."""
    return dict(symbols=random.Random(digest(f'w2g-nli-{s}-{row}-{j}')).sample(C['letters'],3),word='letter')

def wide(s,row,j):
    """WIDE: first a kind of symbol, then three different symbols of that kind. A new draw in every prompt."""
    r=random.Random(digest(f'w2l-{s}-{row}-{j}'));k=C['wide'][r.choice(list(C['wide']))]
    return dict(symbols=r.sample(list(k['symbols']),3),word=k['word'])

def calibration(t,blocks,s,k):
    """Questions only, never an answer. Codes 012, 120, 201 take turns, one per premise. The kinds differ in the symbols and in the word that names them."""
    draw=dict(CYC=lambda *_:ABC,MULTI=triple,WIDE=wide)[k]
    return [dict(id=f'nli-{i}-{n}',ids=[tokens(t,nli(draw(s,3*i+n,j),C['rotation'][i%3],p,h[n])) for j,(p,h) in enumerate(pair)]) for i,pair in enumerate(blocks) for n in range(3)]

def documents():
    """Long C4 documents per language, in the fixed hash order of W2E and W2I."""
    out={}
    for lang,x in C['text']['files'].items():
        got=[]
        with gzip.open(outside(x),'rt',encoding='utf8') as h:
            for line in h:
                y=' '.join(json.loads(line)['text'].split())
                if len(y)>=C['text']['min_chars']:got.append(y)
        out[lang]=[got[i] for i in sorted(range(len(got)),key=lambda i:digest(f'w2e-{lang}-{i}'))]
    return out

def passages(t,docs,s):
    """The first 2048 tokens of plain documents, no question and no chat format. Half English, half Vietnamese, as in the test. Skips every document that W2E and W2I used, and the sets share none."""
    n=C['text']['samples']//2;size=C['text']['tokens'];out=[]
    for lang in C['text']['files']:
        got=[];skip=SEEDS.index(s)*n
        for y in docs[lang][C['text']['used_before']:]:
            x=t.encode(y)[:size]
            if len(x)<size:continue
            if skip:skip-=1;continue
            got.append(x)
            if len(got)==n:break
        require(len(got)==n,f'Too few long {lang} documents');out.append(got)
    return [dict(id=f'c4-{i}',ids=[a,b]) for i,(a,b) in enumerate(zip(*out,strict=True))]

def words(t,f):
    """Every one-token spelling of the three answer words, and of the letters A-W. Only to say what was written instead of an offered word."""
    mark='Ġ' if f=='qwen' else '▁'
    def ids(x):
        got=[t.convert_tokens_to_ids(m+x) for m in ('',mark)];return sorted({i for i in got if i is not None and i!=t.unk_token_id})
    return dict(exact=[ids(x) for x in C['words']],capital=[ids(x.capitalize()) for x in C['words']],first=[ids(x[0].upper()) for x in C['words']],the=ids('The'))

def build(f,t,docs=None):
    """Every calibration set of one tokenizer."""
    out={}
    for s in SEEDS:
        need=sorted({k.split('@')[0] for g,z,k in plan() if family(g)==f and z==s})
        rows=records(outside(C['calibration'][f'{f}-K012-{s}']));require(len(rows)==3*C['cal_premises'],'Unexpected calibration size');blocks=texts(t,rows)
        for k in ('CYC','MULTI'):
            old=[r['ids'] for r in records(outside(C['calibration'][f'{f}-{k}-{s}']))]
            require([r['ids'] for r in calibration(t,blocks,s,k)]==old,f'{f} {k} {s}: the prompts of W2G do not come back')
        for k in need:out[cal_name(f,s,k)]=passages(t,docs,s) if k=='TEXT' else [dict(id=r['id'],ids=r['ids']) for r in rows] if k=='K012' else calibration(t,blocks,s,k)
    return out

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        docs=documents();say={}
        for f in sorted({family(m) for m in MODELS}):
            t=open_tokenizer(f,(paths or {}).get(f));say[f]=words(t,f)
            for n,rows in build(f,t,docs).items():
                lines(dst/'cal'/n,rows);log('Prepared',n,len(rows),'x 2 prompts',sum(len(x) for r in rows for x in r['ids']),'tokens')
        save(dst/'words.json',say)
        atomic(dst/'formats.json',lambda p:p.write_bytes(outside(C['formats']).read_bytes()))      # answer tokens of W2G
        save(dst/'receipt.json',{n:sha(dst/n) for n in ('formats.json','words.json',*('cal/'+n for n in cal_names()))})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)=={'formats.json','words.json',*('cal/'+n for n in cal_names())} and all(sha(dst/k)==v for k,v in r.items()) and r['formats.json']==C['formats']['sha256'],'Changed inputs')
    for x in C['questions'].values():outside(x)
    return r
