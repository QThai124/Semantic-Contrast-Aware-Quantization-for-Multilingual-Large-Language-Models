"""Questions, split, job order, run lock and receipts for the Belebele test. No torch import here."""
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
B=C['belebele']
W2G=C['w2g']
MODELS=('pubqwen','pubmistral')      # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
FAMILIES=('mistral','qwen')          # one tokenizer and one chat format each
SETS=tuple(B['sets'])                # three calibration sets
SEED=W2G['seed']                     # the W2G calibration seed that is run again here
OLD_SYMBOLS='ABCD'
NEW=tuple(C['new_formats'])
DATA=BASE/'data'
WORK=BASE/'work'

def family(f):return 'qwen' if f.endswith('qwen') else 'mistral'

def weights(f):return Path.home()/C['public'][f]

def check_weights():
    for f in MODELS:
        p=weights(f);want=T[f]['files']
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

@lru_cache(1)
def questions():
    """Usable questions in a fixed order: key -> right option (0-3) and, for EN and VI, passage, question and four options.
    Left out: a question with two equal options, and one with an option that is a single digit or letter, because it could be read as a symbol."""
    raw=[]
    for k in ('eng_Latn','vie_Latn'):
        p=DATA/'belebele'/(k+'.jsonl')
        require(sha(p)==B['files'][p.name],'Changed file '+p.name)
        raw.append({(r['link'],r['question_number']):r for r in records(p)})
    require(raw[0].keys()==raw[1].keys() and len(raw[0])==900,'EN and VI questions differ')
    clean=lambda s:' '.join(s.split());out={}
    for key in sorted(raw[0]):
        pair=[dict(passage=clean(q[key]['flores_passage']),question=clean(q[key]['question']),options=[clean(q[key][f'mc_answer{i}']) for i in range(1,5)]) for q in raw]
        right={int(q[key]['correct_answer_num'])-1 for q in raw}
        require(len(right)==1,'EN and VI disagree on the right option')
        if all(len({o.lower() for o in x['options']})==4 and not any(re.fullmatch(r'[^\W_]',o) for o in x['options']) for x in pair):out[key]=dict(right=right.pop(),pair=pair)
    return out

@lru_cache(1)
def split():
    """Passages in a fixed hash order: three calibration sets, and the rest is the test. No passage is in two parts."""
    q=questions();n=B['passages_per_set'];at={s:i for i,s in enumerate(sorted({k[0] for k in q},key=lambda s:digest('w2h-passage-'+s)))};out={}
    for k in sorted(q,key=lambda k:(at[k[0]],k[1])):out.setdefault(str(SETS[at[k[0]]//n]) if at[k[0]]<n*len(SETS) else 'test',[]).append(k)
    return out

def validate():
    require({k:len(v) for k,v in split().items()}==B['questions'],'Unexpected split '+str({k:len(v) for k,v in split().items()}))
    parts=[{k[0] for k in v} for v in split().values()]
    require(len(set().union(*parts))==sum(map(len,parts)),'A passage is in two parts')
    require(sha(DATA/'w2g-formats.json')==W2G['inputs']['formats.json'],'Changed W2G answer tokens')
    print('Belebele files and split verified',flush=True)

def views():
    """bele-symbols-place. The right option stands at this place (0-3). The options keep their cyclic order."""
    return [f'bele-{k}-{p}' for k in (OLD_SYMBOLS,*NEW) for p in range(4)]

def asked(view):
    """Test questions of one view. Question i is asked with its right option at i%2 and at i%2+2, so every symbol is right equally often."""
    return [i for i in range(len(split()['test'])) if i%2==int(view[-1])%2]

def w2g_views():
    """Every view of W2G in its own order, because the order decides the batches."""
    return [f'{t}-{k}-{v}' for t in ('nli','mc') for k in ('ABC','XYZ','123') for v in W2G['codes']]+['nli-YNM-012']

def nli_views():
    """The NLI questions of W2G with symbols that no calibration set has."""
    return [v for v in w2g_views() if v.startswith(('nli-XYZ','nli-123'))]

def w2g_rows(v):return W2G['words_rows'] if v=='nli-YNM-012' else W2G['rows'] if v.startswith('nli') else W2G['rows']//3

def shapes():
    """What every job stores: view -> rows and numbers per prompt (see worker.read_answers)."""
    return {**{v:(len(asked(v)),10) for v in views()},**{v:(w2g_rows(v),8) for v in nli_views()}}

def plan(use=lambda f:True):
    """(model, set or seed, calibration), all LoaQ-R at 2 bits. CYC = fixed letters, MULTI = random letters in every prompt.
    First one W2G run again, then the twelve Belebele runs behind the rule, then the other three W2G runs. use() drops a model whose BF16 fails the gate."""
    again=[(f,SEED,c) for f in MODELS for c in ('nli-CYC','nli-MULTI')]
    main=[(f,s,c) for s in SETS for f in MODELS for c in ('bele-CYC','bele-MULTI')]
    return [k for k in again[:1]+main+again[1:] if use(k[0])]

def job(f,s,c):
    """W2G used the same name for the same run."""
    return f'{f}-{s}-w2-LoaQ-R-{c}'

def w2g_input(name):
    """A prompt file written by W2G on this machine. Read only."""
    p=Path.home()/W2G['folder']/'inputs'/name
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==W2G['inputs'][name],'Changed W2G file '+name)
    return p

def identity():
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),*DATA.glob('*.json'),*DATA.glob('belebele/*.jsonl')])}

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

def read_job(folder,name,uid):
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'));want=shapes()
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p)
    require(set(x)=={k for v in want for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,m) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,(n,m) in want.items()),'Invalid answers '+name)
    return meta,x
