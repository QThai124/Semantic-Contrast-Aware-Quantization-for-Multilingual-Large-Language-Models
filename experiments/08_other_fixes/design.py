"""Inputs, job order, run lock and receipts for the proof runs. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
PUBLIC=('pubqwen','pubmistral')      # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
TEAM=('mistral','qwen')              # the team's models, trained with code 012 only
MODELS=PUBLIC+TEAM
FAMILIES=('mistral','qwen')          # one tokenizer and one chat format each
SEEDS=tuple(C['seeds'])              # the first two W2G seeds
KINDS=C['kinds']
CODES=tuple(C['codes'])
OLD_SYMBOLS='ABC'
NEW=tuple(C['new_formats'])
FACTORS=('letters','digits','code','content')
W2G=C['w2g']
DATA=BASE/'data'
OLD=BASE/'old'                       # answers of W2G, used as the reference
WORK=BASE/'work'
# Same frozen inputs as V6 and W2B-W2G.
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
    for f in used_models():
        p=weights(f);want=T[f]['files']
        if f in TEAM:require(sha(p.parent/'report.json')==T[f]['sha'],f+' teacher metadata changed')
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

def arrays(f,k,v='012'):return records(DATA/f/(k+'-'+v+'.jsonl'))

def premises():
    """Premise ids of each frozen split."""
    out={}
    for r in records(DATA/'split.jsonl'):out.setdefault(r['split'],set()).add(r['pid'])
    return out

def views():
    """The NLI views of W2G in the same order: symbols x code (digit i = meaning of symbol i, 0=E, 1=N, 2=C), and the word answers."""
    return [f'nli-{k}-{v}' for k in (OLD_SYMBOLS,*NEW) for v in CODES]+['nli-YNM-012']

def rows_of(view):return 3*C['scored_premises']//(1 if 'YNM' in view else 2)

def truth(view):
    """Right class per row. A premise has its E, N, C hypotheses in this order."""
    return np.tile([0,1,2],rows_of(view)//3)

def sizes():return {v:rows_of(v) for v in views()}

def plan():
    """(model, seed, method, calibration) in run order, at 2 bits unless the calibration kind says otherwise. Each part is one question of PROTOCOL.md. A run that two parts need is done once."""
    return list(dict.fromkeys((f,s,a,k) for p in C['parts'].values() for s in p['seeds'] for a in p['methods'] for k in p['kinds'] for f in p['models']))

def part_of(key):return next(n for n,p in C['parts'].items() if key[0] in p['models'] and key[1] in p['seeds'] and key[2] in p['methods'] and key[3] in p['kinds'])

def used_models():return [f for f in MODELS if any(k[0]==f for k in plan())]

def job(f,s,a,k):return f'{f}-{s}-{a}-{k}'

def references():
    """W2G answers that are compared with the new runs: BF16, and LoaQ-R after CYC, KPR and MULTI."""
    return ['bf16-'+f for f in used_models()]+[old_name(f,s,k) for f in used_models() for s in SEEDS for k in ('CYC','KPR','MULTI') if k!='KPR' or f in PUBLIC]

def old_name(f,s,k,a='LoaQ-R'):return f'{f}-{s}-w2-{a}-nli-{k}'

def repeats(key):
    """Runs that W2G also did. They must come back."""
    return key[2]=='LoaQ-R' and old_name(key[0],key[1],key[3]) in references()

def set_name(f,s,k):return f'{f}-{k}-{s}.jsonl'

def data_kind(k):
    """Kinds that differ only in damping or bit width share one calibration set."""
    x={n:v for n,v in KINDS[k].items() if n not in ('damping','bits')}
    return next(n for n,v in KINDS.items() if v==x)

def set_names():
    """Calibration files of all runs and of the probe."""
    keys=plan()+[(f,SEEDS[0],None,k) for f in used_models() for k in C['probe_kinds']]
    return sorted({set_name(family(f),s,data_kind(k)) for f,s,_,k in keys})

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def w2g_input(name):return outside(dict(path=f"{W2G['folder']}/work/inputs/{name}",sha256=W2G['inputs'][name]))

def validate():
    require(sha(DATA/'manifest.json')==MANIFEST and sha(DATA/'split.jsonl')==SPLIT,'Changed split')
    manifest=load(DATA/'manifest.json');new=load(DATA/'cal-codes.json')
    for f in FAMILIES:
        here={p.relative_to(DATA).as_posix() for p in (DATA/f).iterdir()}
        for k in here:require(sha(DATA/k)==(new[k]['sha'] if k in new else manifest[k]),'Data mismatch '+k)
    r=load(OLD/'receipts.json')
    require(set(r)==set(references())=={p.stem for p in OLD.glob('*.npz')},'Reference answers do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Reference answers changed '+k)
    print('Inputs and W2G answers verified',flush=True)

def reference(name):
    """NLI answers of one W2G run."""
    x=read_npz(OLD/(name+'.npz'))
    return {k:x[k] for v in views() for k in (v,v+'-top')}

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

def read_job(folder,name,uid,rows,why=False):
    """rows maps each view to its row count. Every view has eight numbers per prompt (see worker.read_answers) and the winning token. why: also the survival table per layer."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p);w={k:x.pop(k) for k in [k for k in x if k.startswith('why|')]}
    require(set(w)==({'why|'+k for k in FACTORS} if why else set()) and all(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() for v in w.values()),'Invalid survival tables '+name)
    require(set(x)=={k for v in rows for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,8) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,n in rows.items()),'Invalid answers '+name)
    return meta,{**x,**w}

def probe_sizes():
    """BF16 with blurred symbols: the letter questions, and the calibration questions of every probed kind with and without the blur."""
    n=C['cal_premises']*3
    return {**{f'blur|nli-{k}-{v}':rows_of('nli-XYZ-012') for k in ('ABC','XYZ') for v in CODES},**{f'{b}|{k}':n for k in C['probe_kinds'] for b in ('clear','blur')}}
