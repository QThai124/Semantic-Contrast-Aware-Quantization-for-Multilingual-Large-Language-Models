"""What is run, where every input comes from, and the run lock. No torch import here."""
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,records,atomic,digest,encode

C=load(BASE/'protocol.json')
T=load(BASE/'teachers.json')
B=C['belebele']
MODELS=('pubmistral','pubqwen')      # Mistral-7B-Instruct-v0.3 and Qwen3-4B-Instruct-2507 as released. Mistral first, most stray answers are there
FAMILIES=('mistral','qwen')          # one tokenizer and one chat format each
TASKS=tuple(C['tasks'])              # mc: choose the statement that must be true (W2G). bele: reading questions with four options (W2H)
BEFORE=('CYC','MULTI')               # stored runs: fixed letters as usual, and random letters from the old pool A-W or A-V
AZ='MULTI26'                         # new runs: the same questions, random letters from A-Z
DATA=BASE/'data'
OLD=BASE/'old'                       # answers of W2G and W2H, the reference
WORK=BASE/'work'

def family(f):return 'qwen' if f.endswith('qwen') else 'mistral'

def weights(f):return Path.home()/C['public'][f]

def check_weights():
    for f in MODELS:
        p=weights(f);want=T[f]['files']
        require({x.name for x in p.glob('*.safetensors')}=={k for k in want if k.endswith('.safetensors')},'Unexpected weight files '+f)
        require({k:sha(p/k) for k in want}==want,'Checkpoint mismatch '+f)
        print('Verified weights',f,flush=True)

# ---- questions

@lru_cache(1)
def questions():
    """Belebele exactly as in W2H: key -> right option (0-3) and, for EN and VI, passage, question and four options.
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
    q=questions();n=B['passages_per_set'];sets=C['tasks']['bele']['sets'];at={s:i for i,s in enumerate(sorted({k[0] for k in q},key=lambda s:digest('w2h-passage-'+s)))};out={}
    for k in sorted(q,key=lambda k:(at[k[0]],k[1])):out.setdefault(str(sets[at[k[0]]//n]) if at[k[0]]<n*len(sets) else 'test',[]).append(k)
    return out

def views(task):
    """mc-symbols-code: digit i of the code is the statement at symbol i, and statement 0 is the right one. bele-symbols-place: the right option stands at this place (0-3). The order is that of W2G and W2H."""
    return [f'{task}-{k}-{v}' for k in C['tasks'][task]['formats'] for v in (C['codes'] if task=='mc' else range(4))]

def place(view):
    """Where the right symbol stands among the offered ones."""
    task,_,v=view.split('-')
    return v.index('0') if task=='mc' else int(v)

def rows_of(view):
    """Every premise or question is asked several times, so that every symbol is right equally often."""
    if view.startswith('mc'):return C['tasks']['mc']['rows']
    n=len(split()['test']);return sum(i%2==int(view[-1])%2 for i in range(n))

def shapes(tasks):
    """What a job stores: view -> rows and numbers per prompt (see worker.read_answers)."""
    return {v:(rows_of(v),2*len(C['tasks'][t]['usual'])+2) for t in tasks for v in views(t)}

# ---- plan

def plan():
    """(model, set, task, calibration), all LoaQ-R at 2 bits. First one run of W2G and one of W2H again, then the new runs, both tasks in turn."""
    return [(f,s,t,'MULTI') for f,s,t in C['repeats']]+[(f,C['tasks'][t]['sets'][i],t,AZ) for f in MODELS for i in range(3) for t in TASKS]

def first_stage():
    """The stop rule is applied after these: Mistral, the first set of each task."""
    return [k for k in plan() if k[3]==AZ][:len(TASKS)]

def runs(go):
    """go: task -> whether the stop rule lets it continue."""
    return [k for k in plan() if k[3]!=AZ or k in first_stage() or go[k[2]]]

def job(f,s,t,c):
    """W2G and W2H used the same names for the same runs."""
    return f'{f}-{s}-w2-LoaQ-R-{t}-{c}'

def names(go=None):return ['bf16-'+f for f in MODELS]+[job(*k) for k in runs(go or dict.fromkeys(TASKS,True))]

def tasks_of(name):return TASKS if name.startswith('bf16') else (name.split('-')[-2],)

# ---- stored answers and pinned files

def old_name(f,t,s=None,c=None):return f"{C['tasks'][t]['package']}-bf16-{f}" if c is None else job(f,s,t,c)

def old_names():return [old_name(f,t) for f in MODELS for t in TASKS]+[old_name(f,t,s,c) for f in MODELS for t in TASKS for s in C['tasks'][t]['sets'] for c in BEFORE]

def reference(f,t,s=None,c=None):
    """Answers of an earlier run to the questions of this task. Without a set: the uncompressed model."""
    x=read_npz(OLD/(old_name(f,t,s,c)+'.npz'));want=shapes([t]);out={k:x[k] for v in want for k in (v,v+'-top')}
    require(all(out[v].shape==(n,2,m) and out[v+'-top'].shape==(n,2) for v,(n,m) in want.items()),'Unexpected stored answers')
    return out

def outside(x):
    """A pinned file of an earlier package on this machine. Read only."""
    p=Path.home()/x['path']
    require(p.is_file(),f'Missing {p}')
    require(sha(p)==x['sha256'],'Changed file '+str(p))
    return p

def formats(t):
    """Tokens of the offered symbols and of the letters of the old pool, a copy of the file of W2G or W2H."""
    k=C['tasks'][t]['package'];p=DATA/(k+'-formats.json');require(sha(p)==C[k]['inputs']['formats.json'],'Changed '+p.name);return load(p)

def pinned(package,name):return outside(dict(path=f"{C[package]['folder']}/{name}",sha256=C[package]['inputs'][name]))

def validate():
    r=load(OLD/'receipts.json')
    require(set(r)==set(old_names())=={p.stem for p in OLD.glob('*.npz')},'The stored answers do not fit the plan')
    for k,v in r.items():require(sha(OLD/(k+'.npz'))==v,'Stored answers changed '+k)
    require({k:len(v) for k,v in split().items()}==B['questions'],'Unexpected split')
    parts=[{k[0] for k in v} for v in split().values()];require(len(set().union(*parts))==sum(map(len,parts)),'A passage is in two parts')
    p=plan();require(len(set(p))==len(p)==14 and all(k in {(f,s,t,c) for f in MODELS for t in TASKS for s in C['tasks'][t]['sets'] for c in BEFORE} for k in p[:2]),'Unexpected plan')
    print('Plan, questions and stored answers verified',flush=True)

def identity():return {p.relative_to(BASE).as_posix():sha(p) for p in sorted([*BASE.glob('*.py'),*BASE.glob('*.json'),OLD/'receipts.json',*DATA.glob('*.json'),*DATA.glob('belebele/*.jsonl')])}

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
    """Per view the numbers of W2G and W2H, the winning token, and the token that wins at the very start of the answer."""
    p=folder/'jobs'/(name+'.npz')
    meta=load(p.with_suffix('.json'));want=shapes(tasks_of(name))
    require(meta['uid']==uid and meta['job']==name and meta['sha']==sha(p),'Receipt mismatch '+name)
    x=read_npz(p)
    require(set(x)=={k for v in want for k in (v,v+'-top',v+'-first')},'Unexpected views '+name)
    require(all(x[v].shape==(n,2,m) and x[v].dtype==np.float32 and np.isfinite(x[v]).all() and all(x[v+e].shape==(n,2) and x[v+e].dtype==np.int32 for e in ('-top','-first')) for v,(n,m) in want.items()),'Invalid answers '+name)
    return meta,x
