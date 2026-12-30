"""CPU only. Writes the four-option prompts with the two frozen tokenizers. Nothing is downloaded here.
The calibration sets are not written again: they are the files of V4 (K012) and W2L (WIDE), read after checking SHA-256.
The writer must first give back the prompts that W2H asked, token for token."""
from common import sha,require,load,lines,records,save,log,atomic
from design import C,B,MODELS,questions,opened,fresh,four_views,asked,family,outside
from tokenizer import open_tokenizer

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
    """Prompts of one view, EN and VI, up to the answer token (Mistral writes a separate space before a digit)."""
    _,k,place=view.split('-');out=[]
    for i in asked(view,len(keys)):
        q=questions()[keys[i]];order=turn(q['right'],int(place))
        out.append(dict(view=view,ids=[tokens(t,write(B['formats'][k],x,order))+spec[k]['lead'] for x in q['pair']]))
    return out

def build(f,t):
    spec=load(outside(B['tokens']))[f];every=lambda keys:[r for v in four_views() for r in ask(t,v,spec,keys)]
    require(every(opened())==records(outside(B['eval'][f])),f+': the prompts of W2H do not come back')
    return every(fresh())

def prepare(folder,paths=None):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        for f in sorted({family(m) for m in MODELS}):
            rows=build(f,open_tokenizer(f,(paths or {}).get(f)));lines(dst/f'four-{f}.jsonl',rows);log('Prepared',f,len(rows),'x 2 four-option prompts',sum(len(x) for r in rows for x in r['ids']),'tokens')
        for n,x in (('formats.json',C['formats']),('four-formats.json',B['tokens'])):atomic(dst/n,lambda p,x=x:p.write_bytes(outside(x).read_bytes()))      # answer tokens of W2G and W2H
        save(dst/'receipt.json',{n:sha(dst/n) for n in files()})
    return check_inputs(folder)

def files():return ['formats.json','four-formats.json',*(f'four-{f}.jsonl' for f in sorted({family(m) for m in MODELS}))]

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)==set(files()) and all(sha(dst/k)==v for k,v in r.items()) and r['formats.json']==C['formats']['sha256'] and r['four-formats.json']==B['tokens']['sha256'],'Changed inputs')
    for x in (*C['questions'].values(),*C['calibration'].values()):outside(x)
    return r
