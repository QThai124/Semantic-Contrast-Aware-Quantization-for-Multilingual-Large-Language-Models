"""What is run, where every input comes from, and the run lock. No torch import here."""
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
B=C['belebele']
MODELS=tuple(C['models'])            # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
SEEDS=tuple(C['seeds'])
KINDS=tuple(C['kinds'])              # three-option calibration questions, always A, B, C (K012) or new symbols in every prompt (WIDE); both with the recipe the tool recommends for 2 bits
CODES=tuple(C['codes'])
NEW=tuple(C['new_formats'])          # NLI symbols that no calibration set has
FOUR=tuple(B['formats'])             # symbols of the four-option questions, the ordinary A, B, C, D first
FACTORS=('letters','digits','code','content')
OLD=BASE/'old'                       # answers of W2L: the uncompressed models and the runs of the same recipe
DATA=BASE/'data'
WORK=BASE/'work'

def family(f):return 'qwen' if f.endswith('qwen') else 'mistral'

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def weights(f):return Path.home()/C['models'][f]['path']

def check_weights():
    for f in MODELS:
        p=weights(f);want=C['models'][f]['files']
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

# ---- four-option reading questions (Belebele), the same cleaning and the same split as W2H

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
    """The four parts of W2H, no passage in two of them."""
    q=questions();n=B['passages_per_set'];at={s:i for i,s in enumerate(sorted({k[0] for k in q},key=lambda s:digest('w2h-passage-'+s)))};out={}
    for k in sorted(q,key=lambda k:(at[k[0]],k[1])):out.setdefault(str(1+at[k[0]]//n) if at[k[0]]<n*len(B['fresh']) else B['opened'],[]).append(k)
    return out

def opened():
    """The questions that W2H asked. Used here only to check the prompt writer."""
    return split()[B['opened']]

def fresh():
    """The other questions. W2H used them to calibrate, without answers. No model of this project was ever scored on them."""
    return [k for s in B['fresh'] for k in split()[s]]

def four_views():
    """bele-symbols-place. The right option stands at this place (0-3). The options keep their cyclic order."""
    return [f'bele-{k}-{p}' for k in FOUR for p in range(4)]

def asked(view,n):
    """Which of n questions one view holds. Question i is asked with its right option at i%2 and at i%2+2, so every symbol is right equally often."""
    return [i for i in range(n) if i%2==int(view[-1])%2]

# ---- the NLI questions of W2G, W2J and W2L

def nli_views():
    """Symbols x code (digit i = meaning of symbol i, 0=E, 1=N, 2=C), and the word answers, in the order of W2L."""
    return [f'nli-{k}-{v}' for k in ('ABC',*NEW) for v in CODES]+['nli-YNM-012']

def rows_of(view):return 3*C['scored_premises']//(1 if 'YNM' in view else 2)

def truth(view):
    """Right class per row. A premise has its E, N, C hypotheses in this order."""
    return np.tile([0,1,2],rows_of(view)//3)

def shapes():
    """What every job stores: view -> rows and numbers per prompt (see worker.read_answers)."""
    return {**{v:(rows_of(v),8) for v in nli_views()},**{v:(len(asked(v,len(fresh()))),10) for v in four_views()}}

# ---- plan

def plan():
    """(model, seed, calibration). Both calibrations of one set follow each other, Qwen first."""
    return [(f,s,k) for f in MODELS for s in SEEDS for k in KINDS]

def first_stage():
    """The stop rule is applied after these two runs."""
    return plan()[:len(KINDS)]

def after_stop():
    """What the stop rule can cancel: the other two sets of the first model. The second model always runs, because it also closes a gap of W2L."""
    f=MODELS[0];return [k for k in plan() if k[0]==f and k not in first_stage()]

def runs(go):return [k for k in plan() if go or k not in after_stop()]

def job(f,s,k):return f'{f}-{s}-AutoRound-{k}'

def names(go=True):return ['bf16-'+f for f in MODELS]+[job(*k) for k in runs(go)]

def cal_key(f,s,k):return f"{family(f)}-{k.split('@')[0]}-{s}"

def validate():
    r=load(OLD/'receipts.json')
    require(set(r)=={p.stem for p in OLD.glob('*.npz')} and {'bf16-'+f for f in MODELS}<=set(r)<=set(names()),'The answers of W2L do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Answers of W2L changed '+k)
    require({k:len(v) for k,v in split().items()}==B['counts'],'Unexpected split')
    parts=[{k[0] for k in v} for v in split().values()];require(len(set().union(*parts))==sum(map(len,parts)),'A passage is in two parts')
    require(set(C['calibration'])=={cal_key(*k) for k in plan()},'The calibration files do not fit the plan')
    print('Plan, questions and W2L answers verified',flush=True)

def old_answers(name):
    """NLI answers of the same job in W2L, or None if W2L did not run it."""
    p=OLD/(name+'.npz')
    if not p.is_file():return None
    x=read_npz(p);return {k:x[k] for v in nli_views() for k in (v,v+'-top')}

def identity():return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),OLD/'receipts.json',*DATA.glob('belebele/*.jsonl')])}

def check_lock(folder):
    p=load(folder/'lock.json')
    uid=p.pop('id')
    require(uid==digest(encode(p)) and p['files']==identity() and p['protocol']==C and p['inputs']==load(folder/'inputs/receipt.json'),'Stale run lock')
    return uid

def write_npz(p,values):
    def writer(tmp):
        with tmp.open('wb') as h:np.savez_compressed(h,**values)
    atomic(p,writer)

def read_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def read_job(folder,name,uid):
    """The numbers per prompt, the winning token, and for compressed runs the survival table per layer."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'));want=shapes()
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p);w={k:x.pop(k) for k in [k for k in x if k.startswith('why|')]}
    require(set(w)==(set() if name.startswith('bf16') else {'why|'+k for k in FACTORS}) and all(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() for v in w.values()),'Invalid survival tables '+name)
    require(set(x)=={k for v in want for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,m) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,(n,m) in want.items()),'Invalid answers '+name)
    return meta,{**x,**w}
