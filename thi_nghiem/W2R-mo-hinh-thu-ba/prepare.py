"""CPU only. Writes every prompt of the package with the tokenizer of the new model. Nothing is downloaded here.
The texts are those of the earlier packages: the same test questions, the same calibration questions in the same order, the same symbols in every prompt.
The texts are read back from the files of Qwen3-4B, and the files of Mistral-7B must hold the same texts. Then the same writer must give back every file of both models, token for token. Only after that it writes for the new model.
K012: NLI, always A, B, C. WIDE: the same questions, a new kind of symbol in every prompt. MIX: the first 92 premises of WIDE and 108 reading questions, also with new symbols."""
import gzip,json,random
from common import sha,digest,require,load,lines,records,save,log
from design import C,B,SEEDS,KINDS,LANGS,FOUR,cal_name,questions,opened,fresh,four_views,asked,nli_views,places,outside
from tokenizer import open_tokenizer

M=C['mixture'];F=C['nli_formats'];OLD=('qwen','mistral')
MEANING=('entailed by the premise','neither entailed nor contradicted','contradicted by the premise')

def nli(fmt,code,p,h):
    """English instruction of V1-V6. Digit i of the code is the meaning of symbol i (0=E, 1=N, 2=C)."""
    a,b,c=fmt['symbols']
    rows=''.join(f'{x} = {MEANING[int(k)]}\n' for x,k in zip((a,b,c),code,strict=True))
    return f"Based only on the premise, assess the hypothesis.\n{rows}Premise: {p}\nHypothesis: {h}\nAnswer with one {fmt['word']} only, {a}, {b} or {c}."

def read(fmt,x,order):
    """A reading question. order: the option at each symbol."""
    a=fmt['symbols']
    rows=''.join(f'{s}. {x["options"][k]}\n' for s,k in zip(a,order,strict=True))
    return f"Based only on the passage, choose the correct answer to the question.\nPassage: {x['passage']}\nQuestion: {x['question']}\n{rows}Answer with one {fmt['word']} only, {a[0]}, {a[1]}, {a[2]} or {a[3]}."

def turn(right,place):
    """The four options in their cyclic order, turned so that the right one stands at this place."""
    return [(right+i-place)%4 for i in range(4)]

def tokens(t,text,answer=None):
    chat=[dict(role='user',content=text)]
    if answer is None:return t.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
    return t.apply_chat_template(chat+[dict(role='assistant',content=answer)],tokenize=True)

# ---- answer tokens of a tokenizer

def symbols(t,text,names):
    """Token of each symbol as an answer, and the tokens that always come before it (Mistral writes a separate space before a digit)."""
    base=tokens(t,text);said=[]
    for s in names:
        full=tokens(t,text,s);require(full[:len(base)]==base,'Chat prefix changes with the answer')
        said.append(full[len(base):full.index(t.eos_token_id,len(base))])
    n=0
    while n<min(map(len,said)) and len({x[n] for x in said})==1:n+=1
    require({len(x) for x in said}=={n+1} and len({x[-1] for x in said})==len(names),f'Answers are not single tokens: {said}')
    return dict(lead=said[0][:n],labels=[x[-1] for x in said])

def spellings(t,mark='Ġ'):
    """Both tokens of every calibration letter A-W: bare, and after a space."""
    out=[]
    for x in C['letters']:
        ids=[t.convert_tokens_to_ids(y) for y in (x,mark+x)]
        require(None not in ids and t.unk_token_id not in ids and len(set(ids))==2 and all(t.decode([i]).strip()==x for i in ids),'Letter tokens '+x)
        out.append(ids)
    return out

def answer_tokens(t,mark='Ġ'):
    """In the form of W2G and W2H, both in one file."""
    x=dict(options=['one','two','three','four'],passage='Apple',question='What?')
    out={**{k:symbols(t,nli(v,'012','Apple','the cat'),v['symbols']) for k,v in F.items()},**{k:symbols(t,read(v,x,range(4)),v['symbols']) for k,v in B['formats'].items()},'letters':spellings(t,mark)}
    require(all(x in y for x,y in zip(out['ABCD']['labels'],out['letters'])),'Label tokens are not among the letter tokens');return out

# ---- the texts of the earlier packages

def texts(t,rows,fmt,lead):
    """(premise, hypotheses) per premise, in EN and VI, from three rows each. Every stored prompt must come back token for token."""
    out=[]
    for i in range(0,len(rows),3):
        pair=[]
        for j in (0,1):
            p,h=set(),[]
            for r in rows[i:i+3]:
                s=t.decode(r['ids'][j],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                q=s[s.index('Premise: ')+9:s.rindex('\nAnswer with one ')].split('\nHypothesis: ')
                require(len(q)==2 and tokens(t,nli(fmt,'012',*q))+lead==r['ids'][j],'The text does not give back the stored tokens')
                p.add(q[0]);h.append(q[1])
            require(len(p)==1,'Different premises in one block');pair.append((p.pop(),h))
        out.append(pair)
    return out

def same(name,read_one):
    """The text must be the same in the files of both models."""
    a,b=(read_one(f) for f in OLD);require(a==b,'The two models were given different texts: '+name);return a

# ---- test questions

def ask_nli(t,blocks,spec):
    return [dict(view=v,ids=[tokens(t,nli(F[v.split('-')[1]],v.split('-')[2],p,h[n]))+spec[v.split('-')[1]]['lead'] for p,h in blocks[i]]) for v in nli_views() for i in places(v) for n in range(3)]

def ask_four(t,spec,keys):
    out=[]
    for v in four_views():
        _,k,place=v.split('-')
        for i in asked(v,len(keys)):
            q=questions()[keys[i]];order=turn(q['right'],int(place))
            out.append(dict(view=v,ids=[tokens(t,read(B['formats'][k],x,order))+spec[k]['lead'] for x in q['pair']]))
    return out

# ---- calibration, questions only, never an answer

def wide(s,row,j):
    """WIDE of W2L: first a kind of symbol, then three different symbols of that kind. A new draw in every prompt."""
    r=random.Random(digest(f'w2l-{s}-{row}-{j}'));k=M['wide'][r.choice(list(M['wide']))]
    return dict(symbols=r.sample(list(k['symbols']),3),word=k['word'])

def wide_four(s,i,j):
    """The same for four options, the draw of W2P."""
    r=random.Random(digest(f'w2p-{s}-{i}-{j}'));k=M['wide'][r.choice(list(M['wide']))]
    return dict(symbols=r.sample(list(k['symbols']),4),word=k['word'])

def calibration(t,blocks,s,kind):
    """K012: always A, B, C with one meaning order. WIDE: codes 012, 120, 201 take turns, one per premise."""
    draw,code=((lambda *_:F['ABC']),lambda i:'012') if kind=='K012' else (wide,lambda i:C['rotation'][i%3])
    return [dict(id=f'nli-{i}-{n}',ids=[tokens(t,nli(draw(s,3*i+n,j),code(i),p,h[n])) for j,(p,h) in enumerate(pair)]) for i,pair in enumerate(blocks) for n in range(3)]

def short(q):
    """The opened reading questions whose English and Vietnamese prompts both fit, counted in Qwen tokens as in W2P and W2Q."""
    out=[]
    for i,k in enumerate(opened()):
        x=questions()[k]
        if all(len(tokens(q,read(B['formats']['ABCD'],y,turn(x['right'],i%4))))<=M['longest'] for y in x['pair']):out.append(k)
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

def mixed(t,s,pairs,keys):
    """384 rows of an English and a Vietnamese prompt: 92 premises with 3 hypotheses, and 108 reading questions with the right option at every place equally often. The order of W2P and W2Q."""
    out=[dict(id=f'nli-{s}-{i}',ids=r['ids']) for i,r in enumerate(pairs[:3*M['premises']])]
    for i,k in enumerate(keys):
        q=questions()[k];out.append(dict(id=f'read-{s}-{i}',ids=[tokens(t,read(wide_four(s,i,j),x,turn(q['right'],i%4))) for j,x in enumerate(q['pair'])]))
    require(len(out)==len(pairs)==3*C['cal_premises'],'The mixed set must have as many prompts as the others')
    return sorted(out,key=lambda r:digest('w2p-order-'+r['id']))

def sets(t,blocks,part):
    """name -> rows, for one tokenizer. blocks: the texts per seed."""
    out={}
    for s in SEEDS:
        out['K012',s],out['WIDE',s]=(calibration(t,blocks[s],s,k) for k in KINDS[:2]);out['MIX',s]=mixed(t,s,out['WIDE',s],part[s])
    return out

# ---- everything

def build(old,new):
    """old: the tokenizers of Qwen and Mistral, new: that of the new model. Checks the writer on everything that both older models were given."""
    a,b=load(outside(C['formats'])),load(outside(B['tokens']));mark=dict(qwen='Ġ',mistral='▁')
    spec={f:{**{k:a[f][k] for k in F},**{k:b[f][k] for k in FOUR},'letters':a[f]['letters']} for f in OLD}
    for f in OLD:require(answer_tokens(old[f],mark[f])==spec[f],'The answer tokens do not come back '+f)
    stored={f:[r for r in records(outside(C['questions'][f])) if r['view'] in nli_views()] for f in OLD}
    test=same('test',lambda f:texts(old[f],[r for r in stored[f] if r['view']=='nli-YNM-012'],F['YNM'],spec[f]['YNM']['lead']))
    blocks={s:same(f'calibration {s}',lambda f:texts(old[f],records(outside(C['calibration'][cal_name('K012',s,f)])),F['ABC'],[])) for s in SEEDS};part=shares(short(old['qwen']))
    require(len(test)==C['scored_premises'] and all(len(x)==C['cal_premises'] for x in blocks.values()),'Unexpected number of premises')
    seen={p for x in test for p,_ in x};require(not any(p in seen for x in blocks.values() for y in x for p,_ in y),'A test premise is in a calibration set')
    for f in OLD:
        require(ask_nli(old[f],test,spec[f])==stored[f],'The NLI questions do not come back '+f)
        for keys,x in ((opened(),B['eval'][f]),(fresh(),C['four'][f])):require(ask_four(old[f],spec[f],keys)==records(outside(x)),'The reading questions do not come back '+f)
        for (k,s),rows in sets(old[f],blocks,part).items():
            x=records(outside((C['mixed_before'] if k=='MIX' else C['calibration'])[cal_name(k,s,f)]))
            require([r['ids'] for r in rows]==[r['ids'] for r in x] and (k=='K012' or [r['id'] for r in rows]==[r['id'] for r in x]),f'The calibration set {k} {s} does not come back '+f)
        log('The writer gives back every file of',f)
    mine=answer_tokens(new)
    return mine,ask_nli(new,test,mine),ask_four(new,mine,fresh()),{cal_name(k,s):rows for (k,s),rows in sets(new,blocks,part).items()}

def plain_text(t):
    """The first 2048 tokens of long C4 documents, per language, from the same end of the same hash order as W2Q. Never used for calibration."""
    n,size=C['text']['blocks'],C['text']['tokens'];out=[]
    for lang in LANGS:
        docs=[];got=[]
        with gzip.open(outside(C['text']['files'][lang]),'rt',encoding='utf8') as h:
            for line in h:
                y=' '.join(json.loads(line)['text'].split())
                if len(y)>=C['text']['min_chars']:docs.append(y)
        for i in sorted(range(len(docs)),key=lambda i:digest(f'w2e-{lang}-{i}'),reverse=True):
            x=t.encode(docs[i])[:size]
            if len(x)==size:got.append(dict(lang=lang,ids=x))
            if len(got)==n:break
        require(len(got)==n,'Too few long documents '+lang);out+=got
    return out

def files():return ['formats.json','nli.jsonl','four.jsonl','text.jsonl',*(f'cal/{cal_name(k,s)}.jsonl' for s in SEEDS for k in KINDS)]

def prepare(folder):
    """Written once, then verified. The receipt is written last."""
    dst=folder/'inputs'
    if not (dst/'receipt.json').is_file():
        t=open_tokenizer('llama');spec,pairs,four,cal=build({f:open_tokenizer(f) for f in OLD},t);size=lambda rows:[len(x) for r in rows for x in r['ids']]
        for n,rows in {'nli':pairs,'four':four,**{'cal/'+k:v for k,v in cal.items()}}.items():
            x=size(rows);lines(dst/f'{n}.jsonl',rows);log('Prepared',n,len(x),'prompts',sum(x),'tokens, longest',max(x))
        lines(dst/'text.jsonl',plain_text(t));log('Prepared plain text');save(dst/'formats.json',spec)
        save(dst/'receipt.json',{n:sha(dst/n) for n in files()})
    return check_inputs(folder)

def check_inputs(folder):
    dst=folder/'inputs';r=load(dst/'receipt.json')
    require(set(r)==set(files()) and all(sha(dst/k)==v for k,v in r.items()),'Changed inputs')
    return r
