"""Inputs, job order, run lock and receipts for the wrong-letter test. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
PUBLIC=('pubqwen','pubmistral')      # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
TEAM=('mistral','qwen')              # the team's models, trained with code 012 only
MODELS=PUBLIC+TEAM
FAMILIES=('mistral','qwen')          # one tokenizer and one chat format each
NLI,MC=tuple(C['seeds']['nli']),tuple(C['seeds']['mc'])
CODES=tuple(C['codes'])
OLD_SYMBOLS='ABC'
NEW=tuple(C['new_formats'])
DATA=BASE/'data'
OLD=BASE/'old'
WORK=BASE/'work'
REPEAT='public-2609-w2-CYC'          # one W2F run, repeated before anything new is quantized
REPEAT_VIEWS=('ABC-012','XYZ-120','123-201')
# Same frozen inputs as V6 and W2B-W2F.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'

def family(f):return 'qwen' if f.endswith('qwen') else 'mistral'

def arm(f,name):
    """GPTQ keeps the grid that worked for each family in W2B: V6 grid on Mistral, clipped grid on Qwen."""
    x=C['arms'][name]
    return x if 'solver' in x else x[family(f)]

def weights(f):
    if f in PUBLIC:return Path.home()/C['public'][f]
    return Path.home()/('NLP-Quantization-5090' if f=='qwen' else 'NLP-Quantization-V3')/'work/teacher/merged'

def check_weights():
    for f in MODELS:
        p=weights(f);want=T[f]['files']
        if f in TEAM:require(sha(p.parent/'report.json')==T[f]['sha'],f+' teacher metadata changed')
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

def arrays(f,k,v='012'):
    return records(DATA/f/(k+'-'+v+'.jsonl'))

def premises():
    """Premise ids of each frozen split."""
    out={}
    for r in records(DATA/'split.jsonl'):out.setdefault(r['split'],set()).add(r['pid'])
    return out

def hashed():
    """W2F scored the first 200 dev premises in this order."""
    return sorted(range(C['dev_premises']),key=lambda i:digest(f'w2f-dev-{i}'))

def scored():
    """The other 200."""
    n=C['scored_premises'];return hashed()[n:2*n]

def views():
    """task-format-code. In NLI the code gives the meaning of the three symbols, in MC the statement next to each symbol (0=E, 1=N, 2=C)."""
    return [f'{t}-{k}-{v}' for t in ('nli','mc') for k in (OLD_SYMBOLS,*NEW) for v in CODES]+['nli-YNM-012']

def places(view):
    """Positions in scored(). Each premise is asked with three codes, the rotation or its mirror, so every symbol stands for every class once."""
    _,k,v=view.split('-');n=range(C['scored_premises'])
    return list(n) if k=='YNM' else [i for i in n if (v in C['rotation'])==(i%2==0)]

def truth(view):
    """Right class per row. An NLI premise has its E, N, C hypotheses in this order. In MC the entailed statement is the answer."""
    n=len(places(view))
    return np.tile([0,1,2],n) if view.startswith('nli') else np.zeros(n,int)

def validate():
    require(sha(DATA/'manifest.json')==MANIFEST and sha(DATA/'split.jsonl')==SPLIT,'Changed split')
    manifest=load(DATA/'manifest.json');new=load(DATA/'cal-codes.json')
    part={k:[r for r in records(DATA/'split.jsonl') if r['split']==k] for k in ('cal2609','dev')}
    for f in FAMILIES:
        here={p.relative_to(DATA).as_posix() for p in (DATA/f).iterdir()}
        require(here=={f'{f}/dev-{v}.jsonl' for v in CODES}|{f'{f}/cal2609-{c}.jsonl' for c in ('012','CYC')}|{f+'/meta.json'},'Data files '+f)
        for k in here:require(sha(DATA/k)==(new[k]['sha'] if k in new else manifest[k]),'Data mismatch '+k)
        for k,rows in part.items():
            require([(x['id'],x['y'],len(x['ids'])) for x in arrays(f,k)]==[(r['id'],r['y'],2) for r in rows],'Alignment '+f+k)
    for k,rows in part.items():
        require([r['y'] for r in rows]==[0,1,2]*(len(rows)//3) and all(len({r['pid'] for r in rows[i:i+3]})==1 for i in range(0,len(rows),3)),'Premise blocks '+k)
    require(sha(OLD/(REPEAT+'.npz'))==load(OLD/'receipts.json')[REPEAT]['sha'],'Reference logits changed')
    print('Inputs and reference logits verified',flush=True)

def plan(use=lambda f,task:True):
    """(model, seed, bits, method, calibration). CYC = A/B/C, KPR = the same with K/P/R, MULTI = random letters. The two public models come first. use() drops cells whose BF16 fails the gate."""
    both=lambda f,seeds,a,task:[(f,s,2,a,f'{task}-{c}') for s in seeds for c in ('CYC','MULTI')]
    main=both('pubqwen',NLI,'LoaQ-R','nli')+both('pubmistral',NLI[:4],'LoaQ-R','nli')
    control=[(f,s,2,'LoaQ-R','nli-KPR') for s in NLI[:3] for f in PUBLIC]
    second=[k for f in PUBLIC for k in both(f,MC,'LoaQ-R','mc')]
    methods=[k for f in ('pubqwen','mistral') for a in ('GPTQ','GPTAQ-R') for k in both(f,NLI[:2],a,'nli')]
    three=[(f,s,3,'LoaQ-R','nli-CYC') for s in NLI[:2] for f in PUBLIC]
    team=[k for f in TEAM for k in both(f,NLI[:2],'LoaQ-R','nli')]
    return [k for k in main+control+second+methods+three+team if use(k[0],k[4].split('-')[0])]

def layer_plan(use=lambda f,task:True):
    """(model, seed) of the layer study. It quantizes the CYC run of the same seed again."""
    return [(f,s) for s in NLI[:2] for f in PUBLIC if use(f,'nli')]

def job(f,s,bits,a,c):return f'{f}-{s}-w{bits}-{a}-{c}'

def layer_job(f,s):return f'layers-{f}-{s}'

def layer_views():return [v for v in views() if v.startswith('nli') and v.split('-')[1] in NEW]

def layer_sets(n):
    """Which layers get their BF16 weights back. Six groups: each alone, then growing from the input side and from the output side."""
    g=[[int(i) for i in x] for x in np.array_split(np.arange(n),C['layer_groups'])];k=len(g)
    return dict(none=[],**{f'only{i+1}':g[i] for i in range(k)},**{f'first{i}':sum(g[:i],[]) for i in range(2,k)},
        **{f'last{i}':sum(g[-i:],[]) for i in range(2,k)},all=list(range(n)))

def identity():
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),DATA/'manifest.json',DATA/'cal-codes.json',OLD/'receipts.json'])}

def check_lock(folder):
    p=load(folder/'lock.json')
    uid=p.pop('id')
    require(uid==digest(encode(p)) and p['files']==identity() and p['protocol']==C and p['teachers']==T,'Stale run lock')
    require(p['inputs']==load(folder/'inputs/receipt.json'),'Changed inputs')
    return uid

def write_npz(p,values):
    def writer(tmp):
        with tmp.open('wb') as h:np.savez_compressed(h,**values)
    atomic(p,writer)

def read_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def read_job(folder,name,uid,rows):
    """rows maps each view to its row count. Every view has eight numbers per prompt (see worker.read_answers) and the winning token."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p)
    require(set(x)=={k for v in rows for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,8) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,n in rows.items()),'Invalid answers '+name)
    return meta,x

def sizes():return {v:len(truth(v)) for v in views()}

def layer_sizes():
    """Rows of the layer study: the first 16 premises of each view."""
    return {f'{k}|{v}':3*C['layer_premises']//2 for k in ('before',*layer_sets(6)) for v in layer_views()}
