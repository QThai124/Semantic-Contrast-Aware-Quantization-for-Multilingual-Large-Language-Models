"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Wrong letter: the token that wins over the whole vocabulary is a letter A-W although the question offers only X/Y/Z or 1/2/3.
A. Does the released AutoRound at 2 bits write such letters after calibration with A/B/C questions, and do shuffled letters stop it?
B. Usual practice against the idea: one label code with A/B/C against shuffled codes and letters."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,FACTORS,MODELS,SEEDS,KINDS,NEW,CODES,family,plan,job,names,views,truth,sizes,check_lock,read_job

TABLES=('decision.json','runs.csv','why.csv','cost.csv','summary.txt')
R=C['rules']

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def spots(code):
    """Entry k is the symbol position (0=first) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def spread(x):
    x=np.asarray(x,float);return dict(value=float(x.mean()),each=[round(float(v),4) for v in x])

def measure(z,top,view,spec,ref):
    """Percentages for one view of one run, as in W2G. ref: the uncompressed model on the same questions."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);letters=np.array(spec['letters']);at=spots(code)
    joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    wrong=np.isin(top,letters)&~np.isin(top,lab)
    place=np.full(top.shape,-1)
    for p in range(3):place[np.isin(top,letters[p])&wrong]=p
    mine=place>=0
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),wrong=float(100*wrong.mean()),
        invalid=float(100*(~np.isin(top,lab)).mean()),margin=float((z[...,6]-z[...,:3].max(-1)).mean()),abc=float(100*mine.mean()),n_own=int(mine.sum()),n_kept=int((place==at[ref[...,:3].argmax(-1)])[mine].sum()))

def table(x,spec,ref):
    """symbols -> averages over codes. Counts are summed. On A/B/C also the usual code 012 alone and the other five."""
    got={v:measure(x[v],x[v+'-top'],v,spec,ref[v]) for v in views()};out={}
    for k in ('ABC',*NEW,'YNM'):
        rr=[r for v,r in got.items() if v.split('-')[1]==k]
        out[k]={n:(sum if n.startswith('n_') else lambda q:float(np.mean(q)))([r[n] for r in rr]) for n in rr[0]}
    out['ABC'].update(usual=got['nli-ABC-012']['free'],others=float(np.mean([got[f'nli-ABC-{c}']['free'] for c in CODES if c!='012'])))
    return out

def new(t,name):return float(np.mean([t[k][name] for k in NEW]))

def collect(folder,uid,spec):
    t={};metas={};left={}
    for f in MODELS:
        metas['bf16-'+f],ref=read_job(folder,'bf16-'+f,uid);t[f]=table(ref,spec[family(f)],ref)
        for key in plan():
            if key[0]==f:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,spec[family(f)],ref);left[key]={k:x['why|'+k] for k in FACTORS}
    return t,metas,left

def pick(t,f,k,name):
    """One number per calibration set. ABC-…: on A/B/C questions. Otherwise averaged over X/Y/Z and 1/2/3."""
    g=(lambda r:r['ABC'][name[4:]]) if name.startswith('ABC-') else (lambda r:new(r,name))
    return [g(t[f,s,k]) for s in SEEDS]

def judged(t,f):return new(t[f],'free')>=R['gate_joint_at_least'],t[f]['ABC']['free']>=R['gate_joint_at_least']

def main_rule(t,f):
    """The W2G rule: wrong letters after A/B/C, and whether shuffled letters stop them without harm elsewhere."""
    w,u,free,many,inv,abc0,abc1=(pick(t,f,k,n) for k,n in (('CYC','wrong'),('MULTI','wrong'),('CYC','free'),('MULTI','free'),('MULTI','invalid'),('CYC','ABC-free'),('MULTI','ABC-free')))
    v='NOT_SEEN' if np.mean(w)<R['affected_at_least'] else 'AFFECTED' if all(p>q for p,q in zip(w,u)) else 'UNCLEAR';jn,ja=judged(t,f)
    cured=np.mean(u)<=R['cured_at_most'] and np.mean(inv)<=new(t[f],'invalid')+R['cured_at_most'] and (not jn or min(np.subtract(many,free))>0) and (not ja or np.mean(abc1)>=np.mean(abc0)-R['margin'])
    n_kept,n_own=(sum(t[f,s,'CYC'][q][n] for s in SEEDS for q in NEW) for n in ('n_kept','n_own'))
    return dict(verdict=v,cured=bool(cured),wrong_CYC=spread(w),wrong_MULTI=spread(u),invalid_MULTI=spread(inv),free_CYC=spread(free),free_MULTI=spread(many),forced_CYC=spread(pick(t,f,'CYC','forced')),forced_MULTI=spread(pick(t,f,'MULTI','forced')),
        ABC_CYC=spread(abc0),ABC_MULTI=spread(abc1),wrong_letters_that_are_ABC=100*n_own/max(1,sum(round(w_/100*2*len(truth('nli-XYZ-012'))*len(NEW)*len(CODES)) for w_ in w)),same_place=100*n_kept/n_own if n_own else None)

def usual_rule(t,f):
    """Usual practice against the idea on A/B/C questions, averaged over the six label codes. UNREADABLE if the uncompressed model is below the gate."""
    one,many=pick(t,f,'K012','ABC-free'),pick(t,f,'MULTI','ABC-free');gain=np.subtract(many,one);m=float(np.mean(gain))
    v='UNREADABLE' if not judged(t,f)[1] else 'HURTS' if m>=R['margin'] and min(gain)>0 else 'NO_SIGN' if abs(m)<R['margin'] else 'UNCLEAR'
    return dict(verdict=v,ABC_K012=spread(one),ABC_CYC=spread(pick(t,f,'CYC','ABC-free')),ABC_MULTI=spread(many),gain=spread(gain),usual_code={k:spread(pick(t,f,k,'ABC-usual')) for k in KINDS},other_codes={k:spread(pick(t,f,k,'ABC-others')) for k in KINDS},
        wrong_K012=spread(pick(t,f,'K012','wrong')),free_K012=spread(pick(t,f,'K012','free')))

def verdict(main):
    """One word for the released tool over the two models."""
    seen=[f for f in MODELS if main[f]['verdict']=='AFFECTED'];cured=[f for f in seen if main[f]['cured']]
    if len(cured)==len(MODELS):return 'CONFIRMED'
    if seen and len(cured)==len(seen):return 'PARTLY'
    if seen:return 'NOT_CURED'
    return 'NOT_SEEN' if all(main[f]['verdict']=='NOT_SEEN' for f in MODELS) else 'UNCLEAR'

def analyze(t,left):
    d=dict(main={f:main_rule(t,f) for f in MODELS},usual={f:usual_rule(t,f) for f in MODELS})
    d['tool']=verdict(d['main'])
    d['BF16']={f:{**{n:new(t[f],n) for n in ('wrong','invalid','free','forced')},'ABC':t[f]['ABC']['free']} for f in MODELS}
    d['survival']={job(*k):{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for k,x in left.items()}
    return d

NAME=dict(pubqwen='Qwen công khai',pubmistral='Mistral công khai')
WHAT=dict(K012='một mã 012, chữ A/B/C (như thường làm)',CYC='ba mã, chữ A/B/C',MULTI='xáo cả mã và chữ')
SAY=dict(CONFIRMED='cả hai mô hình viết nhầm chữ và xáo nhãn chữa được cả hai',PARTLY='một mô hình viết nhầm chữ, xáo nhãn chữa được',NOT_CURED='có mô hình viết nhầm chữ mà xáo nhãn chưa chữa được theo luật',
    NOT_SEEN='công cụ chính thức không viết nhầm chữ',UNCLEAR='không rõ theo luật')

def text(d,metas):
    one=lambda r:f"{r['value']:.1f} ("+', '.join(f'{x:.1f}' for x in r['each'])+')'
    out=['Công cụ chính thức AutoRound 0.17.0, 2 bit, công thức mặc định (200 bước, lô 8), chỉ thay dữ liệu hiệu chuẩn. Mỗi số trong ngoặc là một tập hiệu chuẩn, đơn vị %.',
        'Viết nhầm chữ: mô hình tự viết ra một chữ A–W dù câu hỏi chỉ có X/Y/Z hoặc 1/2/3. JointAcc: tự viết đúng ở cả tiếng Anh và tiếng Việt.','','Bản chưa nén (BF16):']
    for f,x in d['BF16'].items():out.append(f"  {NAME[f]:20}viết nhầm {x['wrong']:.1f}, JointAcc X/Y/Z và 1/2/3 {x['free']:.1f}, JointAcc A/B/C {x['ABC']:.1f}")
    out+=['','A. Viết nhầm chữ khi hiệu chuẩn bằng A/B/C, và khi xáo chữ:']
    for f,x in d['main'].items():
        out.append(f"  {NAME[f]:20}{x['verdict']:9}{'CHỮA ĐƯỢC' if x['cured'] else 'CHƯA CHỮA ĐƯỢC'}: viết nhầm {one(x['wrong_CYC'])} → {one(x['wrong_MULTI'])}, JointAcc X/Y/Z và 1/2/3 {one(x['free_CYC'])} → {one(x['free_MULTI'])}, ép chọn {one(x['forced_CYC'])} → {one(x['forced_MULTI'])}, A/B/C {one(x['ABC_CYC'])} → {one(x['ABC_MULTI'])}")
        if x['same_place'] is not None:out.append(f"  {'':20}trong các chữ viết nhầm: {x['wrong_letters_that_are_ABC']:.0f}% là A/B/C, {x['same_place']:.0f}% số đó đúng vị trí mà bản gốc chọn")
    out+=[f"  Theo luật: {d['tool']}: {SAY[d['tool']]}",'','B. Cách thường làm (một mã, chữ A/B/C) so với xáo nhãn, câu hỏi A/B/C, trung bình sáu mã:']
    for f,x in d['usual'].items():out.append(f"  {NAME[f]:20}{x['verdict']:11}"+' | '.join(f"{WHAT[k]} {one(x[n])}" for k,n in (('K012','ABC_K012'),('CYC','ABC_CYC'),('MULTI','ABC_MULTI')))+f" | hơn {one(x['gain'])} | viết nhầm khi một mã {one(x['wrong_K012'])}")
    out+=['','C. Chỉ đổi một thứ trong câu hỏi: phần thay đổi của bản gốc còn lại sau khi nén, ở vị trí trả lời (%), thăm dò:']
    for k in plan():x=d['survival'][job(*k)];out.append(f"  {NAME[k[0]]:20}{k[1]} {k[2]:6}"+' | '.join(f"{w} {100*x[n]:5.0f}" for n,w in (('letters','đổi chữ'),('digits','đổi sang số'),('code','đổi mã nhãn'),('content','đổi nội dung'))))
    b={k:m for k,m in metas.items() if 'exact' in m}
    out+=['',f"BF16 trong môi trường mới so với W2G: "+', '.join(k+(' trùng từng bit' if m['exact'] else f" {100*m['agreement']:.2f}% đáp án trùng") for k,m in b.items())]
    return '\n'.join(out)+'\n'

def report(folder):
    p=folder/'inputs/formats.json';require(sha(p)==C['formats']['sha256'],'Changed answer tokens')      # copied from W2G by run.py
    uid=check_lock(folder);spec=load(p);t,metas,left=collect(folder,uid,spec);d=analyze(t,left);d['scope']='opened V6 dev, the 200 premises of W2G'
    dst=folder/'tables';rows=[]
    for k,x in t.items():
        m=dict(zip(('model','seed','calibration'),k if isinstance(k,tuple) else (k,'','BF16')))
        rows+=[dict(m,symbols=b,**{n:round(r[n],4) if isinstance(r.get(n),float) else r.get(n,'') for n in ('wrong','free','forced','invalid','margin','abc','n_own','n_kept','usual','others')}) for b,r in x.items()]
    write_rows(dst/'runs.csv',rows)
    write_rows(dst/'why.csv',[dict(zip(('model','seed','calibration'),k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
