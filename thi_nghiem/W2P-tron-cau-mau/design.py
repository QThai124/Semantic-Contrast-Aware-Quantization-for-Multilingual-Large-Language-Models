"""What is run, where every input comes from, and the run lock. No torch import here."""
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
B=C['belebele']
MODEL=C['model']                     # Qwen3-4B-Instruct-2507 as released
SEEDS=tuple(C['seeds'])
GROUPS=tuple(C['groups'])            # runs are (bits, calibration, seed), in this order; 'when' names the condition of a group
FLAGS=('mix','three','four')
KINDS=('K012','WIDE','MIXFIX','MIX') # NLI with A, B, C; NLI with new symbols in every prompt; NLI and reading questions with A, B, C (D); the same with new symbols in every prompt
MIXED=KINDS[2:]
CODES=tuple(C['codes'])
NEW=tuple(C['new_formats'])          # NLI symbols that no calibration set has
FOUR=tuple(B['formats'])             # symbols of the four-option questions, the ordinary A, B, C, D first
FACTORS=('letters','digits','code','content')
OLD=BASE/'old'                       # answers of W2N: the uncompressed model and the 2-bit runs on NLI questions only
DATA=BASE/'data'
WORK=BASE/'work'

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def weights():return Path.home()/C['models'][MODEL]['path']

def check_weights():
    p=weights();want=C['models'][MODEL]['files']
    require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files')
    require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch')
    print('Verified weights',MODEL,flush=True)

# ---- four-option reading questions (Belebele), the same cleaning and the same split as W2H and W2N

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
    """The questions that W2H asked. Here they are the source of the reading prompts for calibration."""
    return split()[B['opened']]

def fresh():
    """The questions that W2N asked. They are asked again here and never calibrated on."""
    return [k for s in B['fresh'] for k in split()[s]]

def four_views():
    """bele-symbols-place. The right option stands at this place (0-3). The options keep their cyclic order."""
    return [f'bele-{k}-{p}' for k in FOUR for p in range(4)]

def asked(view,n):
    """Which of n questions one view holds. Question i is asked with its right option at i%2 and at i%2+2, so every symbol is right equally often."""
    return [i for i in range(n) if i%2==int(view[-1])%2]

# ---- the NLI questions of W2G, W2J, W2L and W2N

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

def group_runs(g):return [tuple(k) for k in g['runs']]

def plan(flags=None):
    """Runs of all groups whose condition holds. flags: condition -> True or False. None: every run that is possible."""
    return [k for g in GROUPS if g['when']=='always' or flags is None or flags[g['when']] for k in group_runs(g)]

def job(b,k,s):return f'{MODEL}-{s}-AutoRound-W{b}-{k}@best'

BASIC='bf16-'+MODEL

def names(flags=None):return [BASIC]+[job(*k) for k in plan(flags)]

def before(k,s):
    """The 2-bit run of W2N with the same recipe, on NLI questions only."""
    return f'{MODEL}-{s}-AutoRound-{k}@best'

def cal_name(k,s):return f'qwen-{k}-{s}'

def validate():
    r=load(OLD/'receipts.json')
    require(set(r)=={p.stem for p in OLD.glob('*.npz')}=={BASIC}|{before(k,s) for k in KINDS[:2] for s in SEEDS},'The answers of W2N do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Answers of W2N changed '+k)
    require({k:len(v) for k,v in split().items()}==B['counts'],'Unexpected split')
    parts=[{k[0] for k in v} for v in split().values()];require(len(set().union(*parts))==sum(map(len,parts)),'A passage is in two parts')
    every=plan();require(len(set(every))==len(every) and {g['when'] for g in GROUPS}=={'always',*FLAGS} and {k for _,k,_ in every}==set(KINDS),'Unexpected plan')
    require(set(C['calibration'])=={cal_name(k,s) for k in KINDS[:2] for s in SEEDS},'The calibration files do not fit the plan')
    print('Plan, questions and W2N answers verified',flush=True)

def old_answers(name):
    """The answers and survival tables of a run of W2N."""
    return read_npz(OLD/(name+'.npz'))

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

def check_answers(x,name):
    """The numbers per prompt, the winning token, and for compressed runs the survival table per layer."""
    want=shapes();w={k:v for k,v in x.items() if k.startswith('why|')};a={k:v for k,v in x.items() if k not in w}
    require(set(w)==(set() if name==BASIC else {'why|'+k for k in FACTORS}) and all(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() for v in w.values()),'Invalid survival tables '+name)
    require(set(a)=={k for v in want for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(a[v].shape==(n,2,m) and a[v].dtype==np.float32 and np.isfinite(a[v]).all() and a[v+'-top'].shape==(n,2) and a[v+'-top'].dtype==np.int32 for v,(n,m) in want.items()),'Invalid answers '+name)
    return x

def read_job(folder,name,uid):
    p=folder/'jobs'/(name+'.npz');meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    return meta,check_answers(read_npz(p),name)
