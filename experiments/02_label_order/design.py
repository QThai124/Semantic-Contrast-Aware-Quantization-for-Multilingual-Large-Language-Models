"""Inputs, job order, run lock and receipts for the 4-run calibration-code test. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
F=C['family']
SEEDS=tuple(C['seeds'])
ARMS=tuple(C['arms'])
DATA=BASE/'data'
OLD=BASE/'old'
WORK=BASE/'work'
# Same frozen inputs as V6 and W2B.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'
CAL=tuple(f'cal{s}-{a}' for s in SEEDS for a in ARMS)

def teacher():
    return Path.home()/'NLP-Quantization-V3/work/teacher'

def check_teachers():
    p=teacher()
    require(sha(p/'report.json')==T[F]['sha'],'Teacher metadata changed')
    files={x.name:sha(x) for x in (p/'merged').iterdir() if x.suffix in ('.safetensors','.json')}
    require(files==T[F]['files'],'Checkpoint mismatch')
    print('Verified teacher',F,T[F]['step'],flush=True)

def arrays(k,v='012'):
    return records(DATA/F/(k+'-'+v+'.jsonl'))

def labels(k='dev'):
    return np.array([r['y'] for r in records(DATA/'split.jsonl') if r['split']==k])

def validate():
    require(sha(DATA/'manifest.json')==MANIFEST and sha(DATA/'split.jsonl')==SPLIT,'Changed split')
    manifest=load(DATA/'manifest.json')
    here=[p.relative_to(DATA).as_posix() for p in (DATA/F).iterdir() if p.name[:-6] not in CAL]
    require({f'{F}/dev-{v}.jsonl' for v in C['views']}|{f'{F}/cal{s}-012.jsonl' for s in SEEDS}|{F+'/meta.json'}<=set(here),'Missing data')
    for k in here:require(sha(DATA/k)==manifest[k],'Data mismatch '+k)
    new=load(DATA/'cal-codes.json')
    require(set(new)=={k+'.jsonl' for k in CAL},'Calibration receipt')
    for k,v in new.items():require(sha(DATA/F/k)==v['sha'],'Data mismatch '+k)
    rows=records(DATA/'split.jsonl')
    part={k:[r for r in rows if r['split']==k] for k in ('cal2609','cal2621','dev')}
    pids={k:{r['pid'] for r in v} for k,v in part.items()}
    require(all(not pids[a]&pids[b] for a,b in (('cal2609','cal2621'),('cal2609','dev'),('cal2621','dev'))),'Premise leakage')
    require([len(pids[k]) for k in ('cal2609','cal2621','dev')]==[C['cal_premises']]*2+[C['dev_premises']],'Premise counts')
    for v in C['views']:
        got=arrays('dev',v)
        require(len(got)==len(part['dev']) and all(r['id']==x['id'] and r['y']==x['y'] and len(x['ids'])==2 for r,x in zip(part['dev'],got)),'Alignment '+v)
    for s in SEEDS:
        for a in ARMS:
            got=arrays(f'cal{s}',a);ref=part[f'cal{s}']
            require([x['id'] for x in got]==[r['id'] for r in ref],'Alignment '+a)
            for i in range(0,len(ref),3):   # one premise = E,N,C rows with one code
                require(len({r['pid'] for r in ref[i:i+3]})==1 and [r['y'] for r in ref[i:i+3]]==[0,1,2] and len({x['code'] for x in got[i:i+3]})==1,'Premise block')
            require({x['code'] for x in got}==set(C['arms'][a]),'Codes '+a)
    require(np.array_equal(labels(),np.tile([0,1,2],C['dev_premises'])),'Label order')
    for k,r in load(OLD/'receipts.json').items():require(sha(OLD/(k+'.npz'))==r['sha'],'Reference logits changed '+k)
    print('Inputs and reference logits verified',flush=True)

def plan():
    """K210 first: test 1 decides whether the idea survives."""
    return [(s,a) for a in ARMS for s in SEEDS]

def job(s,a):return f'{F}-{s}-LoaQ-R-{a}'

def identity():
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),DATA/'manifest.json',DATA/'cal-codes.json',OLD/'receipts.json'])}

def check_lock(folder):
    p=load(folder/'lock.json')
    uid=p.pop('id')
    require(uid==digest(encode(p)) and p['files']==identity() and p['protocol']==C and p['teachers']==T,'Stale run lock')
    return uid

def write_npz(p,values):
    def writer(tmp):
        with tmp.open('wb') as h:np.savez_compressed(h,**values)
    atomic(p,writer)

def read_npz(p,names,rows):
    with np.load(p,allow_pickle=False) as z:out={k:z[k] for k in z.files}
    require(set(names)<=set(out),'Missing views '+p.name)
    require(all(out[k].shape==(rows[k],2,3) and out[k].dtype==np.float32 and np.isfinite(out[k]).all() for k in names),'Invalid logits '+p.name)
    return out

def sizes():
    return {**{v:3*C['dev_premises'] for v in C['views']},**{k:3*C['cal_premises'] for k in ('cal',*CAL)}}

def read_old(s,a):
    return read_npz(OLD/('BF16.npz' if a=='BF16' else f'{a}-{s}.npz'),C['views'],sizes())

def read_job(folder,name,uid,views):
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    return meta,read_npz(p,views,sizes())
