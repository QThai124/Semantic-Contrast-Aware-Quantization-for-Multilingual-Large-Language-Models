"""Inputs, job order, run lock and receipts for the many-symbols test. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
TEAM=('mistral','qwen')
MODELS=(*TEAM,'public')      # public = Qwen3-4B-Instruct-2507 as released, same tokenizer and prompts as qwen
SEEDS=tuple(C['seeds'])
FROZEN=SEEDS[:2]             # calibration premises inside this package. The other two seeds are read from V5.1
CODES=tuple(C['codes'])
FORMATS=tuple(C['formats'])
NEW=tuple(C['new_formats'])
DATA=BASE/'data'
OLD=BASE/'old'
WORK=BASE/'work'
# Same frozen inputs as V6 and W2B-W2E.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'

def family(f):return 'qwen' if f=='public' else f

def weights(f):
    if f=='public':return Path.home()/C['public']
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

def labels(k='dev'):
    return np.array([r['y'] for r in records(DATA/'split.jsonl') if r['split']==k])

def premises():
    """Premise ids of each frozen split."""
    out={}
    for r in records(DATA/'split.jsonl'):out.setdefault(r['split'],set()).add(r['pid'])
    return out

def scored():
    """200 of the 400 dev premises in hash order. The first 32 are the unlabeled set of the three-number shift."""
    return sorted(range(C['dev_premises']),key=lambda i:digest(f'w2f-dev-{i}'))[:C['scored_premises']]

def rows_of(order):return [3*i+k for i in order for k in range(3)]

def validate():
    require(sha(DATA/'manifest.json')==MANIFEST and sha(DATA/'split.jsonl')==SPLIT,'Changed split')
    manifest=load(DATA/'manifest.json');new=load(DATA/'cal-codes.json')
    part={k:[r for r in records(DATA/'split.jsonl') if r['split']==k] for k in (*(f'cal{s}' for s in FROZEN),'dev')}
    for f in TEAM:
        here={p.relative_to(DATA).as_posix() for p in (DATA/f).iterdir()}
        require({f'{f}/dev-{v}.jsonl' for v in C['views']}|{f'{f}/cal{s}-{c}.jsonl' for s in FROZEN for c in ('012','CYC')}|{f+'/meta.json'}<=here,'Missing data')
        for k in here:require(sha(DATA/k)==(new[k]['sha'] if k in new else manifest[k]),'Data mismatch '+k)
        for k,rows in part.items():
            got=arrays(f,k)
            require([(x['id'],x['y'],len(x['ids'])) for x in got]==[(r['id'],r['y'],2) for r in rows],'Alignment '+f+k)
    for k,rows in part.items():
        require([r['y'] for r in rows]==[0,1,2]*(len(rows)//3) and all(len({r['pid'] for r in rows[i:i+3]})==1 for i in range(0,len(rows),3)),'Premise blocks '+k)
    p=premises();require(not p['cal2609']&p['cal2621'] and not (p['cal2609']|p['cal2621'])&p['dev'],'Premise leakage')
    for k,r in load(OLD/'receipts.json').items():require(sha(OLD/(k+'.npz'))==r['sha'],'Reference logits changed '+k)
    print('Inputs and reference logits verified',flush=True)

def plan(public=True):
    """Seeds 2609 and 2621 for every model first, then the other two seeds, then the three scope checks. All runs use LoaQ-R."""
    main=[(f,s,2,c) for s in SEEDS for f in MODELS for c in ('K012','CYC','MULTI') if c!='K012' or f=='public']
    scope=[(f,s,2,'MIX') for s in FROZEN for f in TEAM]+[(f,s,3,'K012') for s in FROZEN for f in TEAM]+[(f,SEEDS[0],2,'LONG') for f in TEAM]
    return [k for k in main+scope if public or k[0]!='public']

def job(f,s,bits,c):return f'{f}-{s}-w{bits}-{c}'

def views(c=''):
    """Label format and code. The long C4 windows are judged on A/B/C only."""
    return [f'{k}-{v}' for k in (('ABC',) if c=='LONG' else FORMATS) for v in CODES]

def stored(f,s,bits,c):
    """Runs whose A/B/C logits already exist from W2C-W2E, used as a repeat check."""
    return f in TEAM and s in FROZEN and bits==2 and c=='CYC'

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

def read_npz(p,names,rows):
    with np.load(p,allow_pickle=False) as z:out={k:z[k] for k in z.files}
    require(set(names)<=set(out),'Missing views '+p.name)
    require(all(out[k].shape==(rows,2,3) and out[k].dtype==np.float32 and np.isfinite(out[k]).all() for k in names),'Invalid logits '+p.name)
    return out

def read_old(f,s=None,cal=''):
    return read_npz(OLD/(f'{f}-BF16.npz' if s is None else f'{f}-{s}-LoaQ-R-{cal}.npz'),C['views'],3*C['dev_premises'])

def read_job(folder,name,uid,names):
    """names are the views. Each view also has the winning token over the whole vocabulary."""
    p=folder/'jobs'/(name+'.npz');n=3*C['scored_premises']
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p,names,n)
    require(all(x[k+'-top'].shape==(n,2) and x[k+'-top'].dtype==np.int32 for k in names),'Invalid top tokens '+name)
    return meta,x
