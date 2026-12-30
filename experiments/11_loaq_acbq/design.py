"""What is run, where every input comes from, and the run lock. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
PUBLIC=('pubqwen','pubmistral')      # Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3 as released
MODELS=PUBLIC+('mistral',)           # and the team's Mistral, where ACBQ-R failed most
FAMILIES=('mistral','qwen')          # one tokenizer and one chat format each
SEEDS=tuple(C['seeds'])              # calibration sets
KINDS=C['kinds']                     # CYC: A/B/C as usual. MULTI: letters shuffled. X3 and MULTI3: the same with three times as many questions
CODES=tuple(C['codes'])
NEW=tuple(C['new_formats'])
FACTORS=('letters','digits','code','content')
W2G=C['w2g']
DATA=BASE/'data'
OLD=BASE/'old'                       # answers of W2G (LoaQ-R, uncompressed) and W2I (ACBQ-R, X3), used as the reference
WORK=BASE/'work'
# Same frozen inputs as V6 and W2B-W2I.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'

def family(f):return 'qwen' if f.endswith('qwen') else 'mistral'

def weights(f):return Path.home()/(C['public'][f] if f in PUBLIC else 'NLP-Quantization-V3/work/teacher/merged')

def check_weights():
    for f in MODELS:
        p=weights(f);want=T[f]['files']
        if f not in PUBLIC:require(sha(p.parent/'report.json')==T[f]['sha'],f+' teacher metadata changed')
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

def premises():
    """Premise ids of each frozen split."""
    out={}
    for r in records(DATA/'split.jsonl'):out.setdefault(r['split'],set()).add(r['pid'])
    return out

def views():
    """The NLI views of W2G in the same order: symbols x code (digit i = meaning of symbol i, 0=E, 1=N, 2=C), and the word answers."""
    return [f'nli-{k}-{v}' for k in ('ABC',*NEW) for v in CODES]+['nli-YNM-012']

def rows_of(view):return 3*C['scored_premises']//(1 if 'YNM' in view else 2)

def truth(view):
    """Right class per row. A premise has its E, N, C hypotheses in this order."""
    return np.tile([0,1,2],rows_of(view)//3)

def sizes():return {v:rows_of(v) for v in views()}

def stage(x):return [(f,s,r['method'],r['kind']) for r in x for s in r['seeds'] for f in r['models']]

def plan():
    """(model, seed, method, calibration), stage after stage, all at 2 bits. The stop rule is applied after the first stage."""
    return [k for x in C['stages'] for k in stage(x)]

def first_stage():return stage(C['stages'][0])

def job(f,s,a,k):return f'{f}-{s}-{a}-{k}'

def names():return [job(*k) for k in plan()]

def before():
    """Runs of W2G and W2I that the new ones are compared with."""
    return [(f,s,a,k) for f in MODELS for s in SEEDS for a,k in (('LoaQ-R','CYC'),('LoaQ-R','MULTI'),*((('ACBQ-R','CYC'),('ACBQ-R','MULTI')) if f!='pubmistral' else ()),*((('LoaQ-R','X3'),) if f=='pubqwen' else ()))]

def repeats(key):
    """The one run that W2G also did. It must come back."""
    return key in before()

def set_name(f,s,k):return f'{family(f)}-{k}-{s}.jsonl'

def set_names():return sorted({set_name(f,s,k) for f,s,_,k in plan()})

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
        for k in {p.relative_to(DATA).as_posix() for p in (DATA/f).iterdir()}:require(sha(DATA/k)==(new[k]['sha'] if k in new else manifest[k]),'Data mismatch '+k)
    r=load(OLD/'receipts.json')
    require(set(r)=={'bf16-'+f for f in MODELS}|{job(*k) for k in before()}=={p.stem for p in OLD.glob('*.npz')},'Reference answers do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Reference answers changed '+k)
    require(len(set(plan()))==len(plan()) and [k for k in plan() if repeats(k)]==plan()[:1],'The plan must start with its only repeat')
    print('Inputs and earlier answers verified',flush=True)

def reference(name):
    """NLI answers of one earlier run, or of an uncompressed model."""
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

def read_job(folder,name,uid):
    """Per view eight numbers per prompt (see worker.read_answers) and the winning token, and the survival table per layer."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p);w={k:x.pop(k) for k in [k for k in x if k.startswith('why|')]}
    require(set(w)=={'why|'+k for k in FACTORS} and all(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() for v in w.values()),'Invalid survival tables '+name)
    require(set(x)=={k for v in sizes() for k in (v,v+'-top')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,8) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and x[v+'-top'].shape==(n,2) and x[v+'-top'].dtype==np.int32 for v,n in sizes().items()),'Invalid answers '+name)
    return meta,{**x,**w}
