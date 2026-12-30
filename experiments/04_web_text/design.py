"""Inputs, job order, run lock and receipts for the 16-run plain-text and new-label test. No torch import here."""
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
FAMS=('mistral','qwen')
SEEDS=tuple(C['seeds'])
ARMS=tuple(C['arms'])
DATA=BASE/'data'
OLD=BASE/'old'
WORK=BASE/'work'
TEXT=BASE/'text'
# Same frozen inputs as V6 and W2B-W2D.
MANIFEST='bb9befd761ed834a954e486a8e8d77a967478a07f79c464a7fe99c411bb36dcf'
SPLIT='2fcff497254a4b772b21c15bc02e0581e8d34653b461d36269d2d95770cb089b'
CAL=tuple(f'cal{s}-CYC' for s in SEEDS)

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
    manifest=load(DATA/'manifest.json');new=load(DATA/'cal-codes.json')
    require(set(new)=={f'{f}/{k}.jsonl' for f in FAMS for k in CAL},'Calibration receipt')
    rows=records(DATA/'split.jsonl')
    part={k:[r for r in rows if r['split']==k] for k in ('cal2609','cal2621','dev')}
    pids={k:{r['pid'] for r in v} for k,v in part.items()}
    require(all(not pids[a]&pids[b] for a,b in (('cal2609','cal2621'),('cal2609','dev'),('cal2621','dev'))),'Premise leakage')
    require([len(pids[k]) for k in ('cal2609','cal2621','dev')]==[C['cal_premises']]*2+[C['dev_premises']],'Premise counts')
    for f in FAMS:
        here={p.relative_to(DATA).as_posix() for p in (DATA/f).iterdir()}
        require({f'{f}/dev-{v}.jsonl' for v in C['views']}|{f'{f}/cal{s}-012.jsonl' for s in SEEDS}|{f+'/meta.json'}|{k for k in new if k.startswith(f)}<=here,'Missing data')
        for k in here:require(sha(DATA/k)==(new[k]['sha'] if k in new else manifest[k]),'Data mismatch '+k)
        for v in C['views']:
            got=arrays(f,'dev',v)
            require(len(got)==len(part['dev']) and all(r['id']==x['id'] and r['y']==x['y'] and len(x['ids'])==2 for r,x in zip(part['dev'],got)),'Alignment '+f+v)
        for s in SEEDS:
            got=arrays(f,f'cal{s}','CYC');ref=part[f'cal{s}']
            require([x['id'] for x in got]==[r['id'] for r in ref],'Alignment '+f)
            for i in range(0,len(ref),3):   # one premise = E,N,C rows with one code
                require(len({r['pid'] for r in ref[i:i+3]})==1 and [r['y'] for r in ref[i:i+3]]==[0,1,2] and {x['code'] for x in got[i:i+3]}=={('012','120','201')[i//3%3]},'Premise block')
    require(np.array_equal(labels(),np.tile([0,1,2],C['dev_premises'])),'Label order')
    for k,r in load(OLD/'receipts.json').items():require(sha(OLD/(k+'.npz'))==r['sha'],'Reference logits changed '+k)
    print('Inputs and reference logits verified',flush=True)

def plan():
    """The two label-code sets first, because they need no new text. Then plain text."""
    first=[(f,s,'LoaQ-R',c) for f in FAMS for s in SEEDS for c in ('K012','CYC')]
    return first+[(f,s,a,'TEXT') for f in FAMS for a in ('LoaQ-R','GPTAQ-R') for s in SEEDS]

def job(f,s,a,c):return f'{f}-{s}-{a}-{c}'

def new_views(fmt):return [f'{fmt}-{c}' for c in C['codes']]

def job_views(c,fmt):
    """Old label codes: all for a new calibration set, two as a repeat check for a known one."""
    return (list(C['views']) if c=='TEXT' else ['012','210'])+new_views(fmt)

def identity():
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),DATA/'manifest.json',DATA/'cal-codes.json',OLD/'receipts.json'])}

def check_lock(folder):
    p=load(folder/'lock.json')
    uid=p.pop('id')
    require(uid==digest(encode(p)) and p['files']==identity() and p['protocol']==C and p['teachers']==T,'Stale run lock')
    require(p['inputs']==load(folder/'inputs/receipt.json'),'Changed label inputs')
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
    return {v:3*C['dev_premises'] for v in [*C['views'],*(x for k in C['formats'] for x in new_views(k))]}

def read_old(f,s=None,a=None,cal='K012'):
    return read_npz(OLD/(f'{f}-BF16.npz' if a is None else f'{f}-{s}-{a}-{cal}.npz'),C['views'],sizes())

def read_job(folder,name,uid,views):
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    return meta,read_npz(p,views,sizes())
