"""CPU only. Writes every Belebele prompt with the two frozen tokenizers. Nothing is downloaded here.

The NLI prompts of W2G are not written again. They are read from that package after checking SHA-256."""
import random
from pathlib import Path
from common import sha,digest,require,load,lines,save,log
from design import C,W2G,DATA,FAMILIES,SETS,questions,split,views,asked,w2g_input

def write(fmt,x,order):
    """English instruction in both languages, as in every earlier package. order: the option at each symbol."""
    a=fmt['symbols']
    rows=''.join(f'{s}. {x["options"][k]}\n' for s,k in zip(a,order,strict=True))
    return f"Based only on the passage, choose the correct answer to the question.\nPassage: {x['passage']}\nQuestion: {x['question']}\n{rows}Answer with one {fmt['word']} only, {a[0]}, {a[1]}, {a[2]} or {a[3]}."

def turn(right,place):
    """The four options in their cyclic order, turned so that the right one stands at this place."""
    return [(right+i-place)%4 for i in range(4)]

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
    text=write(fmt,dict(passage='Apple',question='What?',options=['one cat','two cats','a dog','no pets']),range(4));base=tokens(t,text);said=[]
    for s in fmt['symbols']:
        full=tokens(t,text,s)
        require(full[:len(base)]==base,'Chat prefix changes with the answer')
        said.append(full[len(base):full.index(t.eos_token_id,len(base))])
    n=0
    while n<min(map(len,said)) and len({x[n] for x in said})==1:n+=1
    require({len(x) for x in said}=={n+1} and len({x[-1] for x in said})==len(said),f'Answers are not single tokens: {said}')
    return dict(lead=said[0][:n],labels=[x[-1] for x in said])

def spellings(t,f):
    """Both tokens of every calibration letter A-V: bare, and after a space."""
    out=[]
    for x in C['letters']:
        ids=[t.convert_tokens_to_ids(y) for y in (x,('Ġ' if f=='qwen' else '▁')+x)]
        require(None not in ids and t.unk_token_id not in ids and len(set(ids))==2 and all(t.decode([i]).strip()==x for i in ids),'Letter tokens '+x)
        out.append(ids)
    return out

def four(s,i,j):
    """Four different letters from A-V for language j of question i in set s."""
    return random.Random(digest(f'w2h-{s}-{i}-{j}')).sample(C['letters'],4)

def calibration(t,s,kind):
    """Questions only, never an answer. CYC: A, B, C, D. MULTI: the same prompts with four random letters, new ones in every prompt."""
    out=[]
    for i,key in enumerate(split()[str(s)]):
        q=questions()[key];order=turn(q['right'],i%4)
        out.append(dict(id=f'{s}-{i}',ids=[tokens(t,write(dict(symbols='ABCD' if kind=='CYC' else four(s,i,j),word='letter'),x,order)) for j,x in enumerate(q['pair'])]))
    return out

def ask(t,view,spec):
    """Prompts of one view, EN and VI, up to the answer token."""
    _,k,place=view.split('-');test=split()['test'];out=[]
    for i in asked(view):
        q=questions()[test[i]];order=turn(q['right'],int(place))
        out.append(dict(view=view,ids=[tokens(t,write(C['formats'][k],x,order))+spec[k]['lead'] for x in q['pair']]))
    return out

def set_name(f,s,c):return f'{f}-{c}-{s}.jsonl'

def set_names():return [set_name(f,s,'bele-'+c) for f in FAMILIES for s in SETS for c in ('CYC','MULTI')]

def build(f,t):
    """Everything for one tokenizer."""
    spec={k:symbols(t,v) for k,v in C['formats'].items()};old=load(DATA/'w2g-formats.json')[f]
    require(spec['ABCD']['labels'][:3]==load(DATA/'meta.json')[f]['labels']==old['ABC']['labels'],f+' label tokens differ from V6')
    require(spec['WXYZ']==dict(lead=old['XYZ']['lead'],labels=spec['WXYZ']['labels'][:1]+old['XYZ']['labels']) and spec['1234']==dict(lead=old['123']['lead'],labels=old['123']['labels']+spec['1234']['labels'][3:]),f+' answer tokens differ from W2G')
    spec['letters']=spellings(t,f)
    require(spec['letters']==old['letters'][:len(C['letters'])] and all(x in y for x,y in zip(spec['ABCD']['labels'],spec['letters'])),f+' letter tokens differ from W2G')
    out={f'eval/{f}.jsonl':[r for v in views() for r in ask(t,v,spec)]};total={}
    for s in SETS:
        one,many=(calibration(t,s,c) for c in ('CYC','MULTI'))
        require([[len(x) for x in r['ids']] for r in one]==[[len(x) for x in r['ids']] for r in many],f'Token counts differ {f} {s}')
        out['cal/'+set_name(f,s,'bele-CYC')],out['cal/'+set_name(f,s,'bele-MULTI')]=one,many;total[s]=sum(len(x) for r in one for x in r['ids'])
    log('Prepared',f,{k:v for k,v in spec.items() if k!='letters'},'calibration tokens',total,'test tokens',sum(len(x) for r in out[f'eval/{f}.jsonl'] for x in r['ids']))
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
    require(set(r)=={'formats.json',*(f'eval/{f}.jsonl' for f in FAMILIES),*('cal/'+k for k in set_names())} and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    for k in W2G['inputs']:w2g_input(k)
    return r
