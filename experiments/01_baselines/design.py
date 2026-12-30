"""Inputs, job order, run lock and receipts for the 12-run W2 baseline study. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
FAMS=('qwen','mistral')
SEEDS=tuple(C['seeds'])
ARMS=tuple(C['arms'])
DATA=BASE/'data'
OLD=BASE/'v6'
WORK=BASE/'work'
# Same frozen inputs as V6.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'

def teacher(f):
    return Path.home()/('NLP-Quantization-5090' if f=='qwen' else 'NLP-Quantization-V3')/'work/teacher'

def check_teachers():
    for f in FAMS:
        p=teacher(f)
        require(sha(p/'report.json')==T[f]['sha'],f+' teacher metadata changed')
        files={x.name:sha(x) for x in (p/'merged').iterdir() if x.suffix in ('.safetensors','.json')}
        require(files==T[f]['files'],'Checkpoint mismatch '+f)
        print('Verified teacher',f,T[f]['step'],flush=True)

def arrays(f,k,v='012'):
    return records(DATA/f/(k+'-'+v+'.jsonl'))

def labels(k='dev'):
    return np.array([r['y'] for r in records(DATA/'split.jsonl') if r['split']==k])

def validate():
    require(sha(DATA/'manifest.json')==MANIFEST and sha(DATA/'split.jsonl')==SPLIT,'Changed split')
    for k,v in load(DATA/'manifest.json').items():require(sha(DATA/k)==v,'Data mismatch '+k)
    rows=records(DATA/'split.jsonl')
    pids={k:{r['pid'] for r in rows if r['split']==k} for k in ('cal2609','cal2621','dev')}
    require(all(not pids[a]&pids[b] for a,b in (('cal2609','cal2621'),('cal2609','dev'),('cal2621','dev'))),'Premise leakage')
    require([len(pids[k]) for k in ('cal2609','cal2621','dev')]==[C['cal_premises']]*2+[C['dev_premises']],'Premise counts')
    for f in FAMS:
        part=[r for r in rows if r['split']=='dev']
        for v in C['views']:
            got=arrays(f,'dev',v)
            require(len(got)==len(part) and all(r['id']==x['id'] and r['y']==x['y'] and len(x['ids'])==2 for r,x in zip(part,got)),'Alignment '+f+v)
    require(np.array_equal(labels(),np.tile([0,1,2],C['dev_premises'])),'Label order')
    for k,r in load(OLD/'receipts.json').items():require(sha(OLD/(k+'.npz'))==r['sha'] and r['bits']==2,'V6 logits changed '+k)
    print('Inputs and V6 logits verified',flush=True)

def plan():
    """Heaviest job first so that a memory problem shows immediately. Seed 2609 finishes before 2621."""
    return [(f,s,a) for s in SEEDS for f in FAMS[::-1] for a in ARMS[::-1]]

def job(f,s,a):return f'{f}-{s}-{a}'

def identity():
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),DATA/'manifest.json',OLD/'receipts.json'])}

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
    return {**{v:3*C['dev_premises'] for v in C['views']},**{k:3*C['cal_premises'] for k in ('cal','cal2609','cal2621')}}

def read_old(f,s,a):
    return read_npz(OLD/(job(f,SEEDS[0] if a=='BF16' else s,a)+'.npz'),C['views'],sizes())

def read_job(folder,name,uid,views):
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    return meta,read_npz(p,views,sizes())
