"""CPU only. Writes the mixed calibration sets with the frozen Qwen tokenizer. Nothing is downloaded here.
MIXFIX: the first premises of K012 and reading questions with A, B, C, D. MIX: the same premises as W2L wrote them for WIDE and the same reading questions, with four symbols of a random kind in every prompt.
The reading questions are those that W2H asked, so no calibration prompt shares a passage with a question that is asked here.
The writer must first give back the prompts that W2H asked, token for token."""
import random
from common import sha,digest,require,load,lines,records,save,log,atomic
from design import C,B,SEEDS,MIXED,cal_name,questions,opened,fresh,four_views,asked,outside
from tokenizer import open_tokenizer

M=C['mixture']

def write(fmt,x,order):
    """English instruction in both languages, as in every earlier package. order: the option at each symbol."""
    a=fmt['symbols']
    rows=''.join(f'{s}. {x["options"][k]}\n' for s,k in zip(a,order,strict=True))
    return f"Based only on the passage, choose the correct answer to the question.\nPassage: {x['passage']}\nQuestion: {x['question']}\n{rows}Answer with one {fmt['word']} only, {a[0]}, {a[1]}, {a[2]} or {a[3]}."

def turn(right,place):
    """The four options in their cyclic order, turned so that the right one stands at this place."""
    return [(right+i-place)%4 for i in range(4)]

def tokens(t,text):return t.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True)

def ask(t,view,spec,keys):
    """Prompts of one view, EN and VI, up to the answer token."""
    _,k,place=view.split('-');out=[]
    for i in asked(view,len(keys)):
        q=questions()[keys[i]];order=turn(q['right'],int(place))
        out.append(dict(view=view,ids=[tokens(t,write(B['formats'][k],x,order))+spec[k]['lead'] for x in q['pair']]))
    return out

ABCD=dict(symbols='ABCD',word='letter')

def short(t):
    """The opened questions whose English and Vietnamese prompts both fit. The tool pads every prompt to the longest one, so long ones cost time everywhere."""
    out=[]
    for i,k in enumerate(opened()):
        q=questions()[k]
        if all(len(tokens(t,write(ABCD,x,turn(q['right'],i%4))))<=M['longest'] for x in q['pair']):out.append(k)
    return out

def shares(keys):
    """One share of the short questions per calibration set. Whole passages in hash order, so no passage is in two sets."""
    at={};out={s:[] for s in SEEDS};n=M['questions']
    for k in keys:at.setdefault(k[0],[]).append(k)
    left=sorted(at,key=lambda s:digest('w2p-passage-'+s))
    for s in SEEDS:
        while len(out[s])<n:
            require(left,'Too few short questions');out[s]+=at[left.pop(0)]
        out[s]=out[s][:n]
    return out

def wide(s,i,j):
    """Four different symbols of one random kind, a new draw in every prompt. The kinds of W2L."""
    r=random.Random(digest(f'w2p-{s}-{i}-{j}'));k=M['wide'][r.choice(list(M['wide']))]
    return dict(symbols=r.sample(list(k['symbols']),4),word=k['word'])

def reading(t,s,keys,kind):
    """Questions only, never an answer. Every place holds the right option equally often."""
    out=[]
    for i,k in enumerate(keys):
        q=questions()[k];order=turn(q['right'],i%4)
        out.append(dict(id=f'read-{s}-{i}',ids=[tokens(t,write(ABCD if kind=='MIXFIX' else wide(s,i,j),x,order)) for j,x in enumerate(q['pair'])]))
    return out

def mixed(t,s,keys,kind):
    """384 rows of an English and a Vietnamese prompt: 92 premises with 3 hypotheses, and 108 reading questions. One fixed order for both sets, the two tasks well mixed."""
    rows=records(outside(C['calibration'][cal_name('K012' if kind=='MIXFIX' else 'WIDE',s)]));require(len(rows)==3*C['cal_premises'],'Unexpected calibration size')
    out=[dict(id=f'nli-{s}-{i}',ids=r['ids']) for i,r in enumerate(rows[:3*M['premises']])]+reading(t,s,keys,kind)
    require(len(out)==len(rows),'The mixed set must have as many prompts as the others')
    return sorted(out,key=lambda r:digest('w2p-order-'+r['id']))

def build(t):
    spec=load(outside(B['tokens']))['qwen']
    require([r for v in four_views() for r in ask(t,v,spec,opened())]==records(outside(B['eval'])),'The prompts of W2H do not come back')
    require([r for v in four_views() for r in ask(t,v,spec,fresh())]==records(outside(C['four'])),'The prompts of W2N do not come back')
    part=shares(short(t));return {cal_name(k,s):mixed(t,s,part[s],k) for s in SEEDS for k in MIXED}

def files():return ['formats.json','four-formats.json',*(f'cal/{cal_name(k,s)}.jsonl' for s in SEEDS for k in MIXED)]

def prepare(folder,path=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        for n,rows in build(open_tokenizer('qwen',path)).items():
            size=[len(x) for r in rows for x in r['ids']];lines(dst/f'cal/{n}.jsonl',rows);log('Prepared',n,len(size),'prompts',sum(size),'tokens, longest',max(size))
        for n,x in (('formats.json',C['formats']),('four-formats.json',B['tokens'])):atomic(dst/n,lambda p,x=x:p.write_bytes(outside(x).read_bytes()))      # answer tokens of W2G and W2H
        save(dst/'receipt.json',{n:sha(dst/n) for n in files()})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)==set(files()) and all(sha(dst/k)==v for k,v in r.items()) and r['formats.json']==C['formats']['sha256'] and r['four-formats.json']==B['tokens']['sha256'],'Changed inputs')
    for x in (C['questions'],C['four'],*C['calibration'].values()):outside(x)
    return r
