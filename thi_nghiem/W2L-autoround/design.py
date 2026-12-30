"""What is run, where every input comes from, and the run lock. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,atomic,digest,encode

C=load(BASE/'protocol.json')
MODELS=tuple(C['models'])            # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
SEEDS=tuple(C['seeds'])
KINDS=tuple(C['kinds'])              # new here: WIDE and TEXT with the tool's default recipe, and K012 and WIDE with the recipe it recommends for 2 bits (@best)
BEFORE=tuple(C['before'])            # answers of W2J, read from old/: K012, CYC, MULTI
CODES=tuple(C['codes'])
NEW=tuple(C['new_formats'])
FACTORS=('letters','digits','code','content')
OLD=BASE/'old'                       # answers of W2J: the uncompressed models and its 18 runs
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

def views():
    """The NLI views of W2G and W2J in the same order: symbols x code (digit i = meaning of symbol i, 0=E, 1=N, 2=C), and the word answers."""
    return [f'nli-{k}-{v}' for k in ('ABC',*NEW) for v in CODES]+['nli-YNM-012']

def rows_of(view):return 3*C['scored_premises']//(1 if 'YNM' in view else 2)

def truth(view):
    """Right class per row. A premise has its E, N, C hypotheses in this order."""
    return np.tile([0,1,2],rows_of(view)//3)

def sizes():return {v:rows_of(v) for v in views()}

def plan():
    """(model, seed, calibration), stage after stage. The stop rule is applied after the first stage."""
    return [k for x in C['stages'] for k in stage(x)]

def stage(x):return [(f,s,r['kind']) for r in x for f in r['models'] for s in r['seeds']]

def first_stage():return stage(C['stages'][0])

def seeds_of(f,k):
    """The calibration sets that one kind has on one model."""
    return SEEDS if k in BEFORE else tuple(s for g,s,q in plan() if (g,q)==(f,k))

def recipe(k):return 'best' if k.endswith('@best') else 'default'

def before():return [(f,s,k) for f in MODELS for s in SEEDS for k in BEFORE]

def job(f,s,k):return f'{f}-{s}-AutoRound-{k}'

def names():return ['bf16-'+f for f in MODELS]+[job(*k) for k in plan()]

def cal_name(f,s,k):return f"{family(f)}-{k.split('@')[0]}-{s}.jsonl"

def cal_names():return sorted({cal_name(*k) for k in plan()})

def validate():
    r=load(OLD/'receipts.json')
    require(set(r)=={'bf16-'+f for f in MODELS}|{job(*k) for k in before()}=={p.stem for p in OLD.glob('*.npz')},'The answers of W2J do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Answers of W2J changed '+k)
    require(len(set(plan()))==len(plan()) and {k for _,_,k in plan()}==set(KINDS) and not set(KINDS)&set(BEFORE),'The plan does not fit the kinds')
    print('Plan and W2J answers verified',flush=True)

def old_answers(name):
    x=read_npz(OLD/(name+'.npz'));return {k:x[k] for v in views() for k in (v,v+'-top')}

def reference(f):
    """NLI answers of the uncompressed model in W2J, in the same environment."""
    return old_answers('bf16-'+f)

def identity():return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),OLD/'receipts.json'])}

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
    """Eight numbers per prompt (see worker.read_answers), the winning token, and for compressed runs the survival table per layer."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p);w={k:x.pop(k) for k in [k for k in x if k.startswith('why|')]}
    require(set(w)==(set() if name.startswith('bf16') else {'why|'+k for k in FACTORS}) and all(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() for v in w.values()),'Invalid survival tables '+name)
    require(set(x)=={k for v in sizes() for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,8) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,n in sizes().items()),'Invalid answers '+name)
    return meta,{**x,**w}
