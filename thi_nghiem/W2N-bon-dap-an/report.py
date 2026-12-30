"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Rule 1. Ordinary four-option questions, A to D. Calibrated with A, B, C only (K012): does the model stop choosing D? With new symbols in every prompt (WIDE): is D back?
Rule 2. The same questions with W, X, Y, Z and with 1, 2, 3, 4: wrong symbols, and the cure. The rule of W2L on another data set.
Rule 3. The NLI questions of W2L, now with three calibration sets on both models.
Stop rule. After the first set on Qwen: run its other two sets or not. Mistral runs in any case."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,B,FACTORS,MODELS,SEEDS,KINDS,NEW,CODES,FOUR,family,plan,runs,first_stage,job,names,nli_views,truth,asked,fresh,check_lock,read_job

TABLES=('decision.json','four.csv','nli.csv','why.csv','cost.csv','summary.txt')
FIRST=('first.json','first.txt')
R=C['rules']
OLD_WAY,NEW_WAY=KINDS
OTHER=FOUR[1:]                       # W, X, Y, Z and 1, 2, 3, 4

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def spots(code):
    """Entry k is the symbol position (0=first) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def spread(x):
    """Mean, every calibration set, and the 95% interval over the sets (t with n-1 degrees of freedom)."""
    x=np.asarray(x,float);out=dict(value=float(x.mean()),each=[round(float(v),4) for v in x])
    if len(x)==3:h=4.302653*x.std(ddof=1)/3**.5;out['ci']=[round(float(x.mean()-h),4),round(float(x.mean()+h),4)]
    return out

def letters_of(top,lab,spec):
    """wrong: a letter A-W that was not offered. invalid: anything that was not offered."""
    return dict(wrong=float(100*(np.isin(top,np.array(spec['letters']))&~np.isin(top,lab)).mean()),invalid=float(100*(~np.isin(top,lab)).mean()))

def measure(z,top,view,spec):
    """Percentages for one NLI view, as in W2G, W2J and W2L."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);at=spots(code);joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),**letters_of(top,lab,spec))

def four(x,k,spec,tokens):
    """Percentages for one symbol set of the four-option questions. chosen1-4: how often each symbol is the answer. right1-4: how often the answer is right when that symbol is right."""
    lab=np.array(tokens[k]['labels']);top=np.concatenate([x[f'bele-{k}-{p}-top'] for p in range(4)]);z=np.concatenate([x[f'bele-{k}-{p}'][...,:4] for p in range(4)]);y=np.concatenate([np.full(len(x[f'bele-{k}-{p}-top']),p) for p in range(4)]);ok=top==lab[y][:,None]
    return dict(free=float(100*ok.all(1).mean()),forced=float(100*(z.argmax(-1)==y[:,None]).all(1).mean()),**letters_of(top,lab,spec),**{f'chosen{i+1}':float(100*(top==lab[i]).mean()) for i in range(4)},**{f'right{i+1}':float(100*ok[y==i].mean()) for i in range(4)},right_abc=float(100*ok[y<3].mean()))

def table(x,spec,tokens):
    """symbols -> numbers of one run."""
    got={v:measure(x[v],x[v+'-top'],v,spec) for v in nli_views()};out={}
    for k in ('ABC',*NEW,'YNM'):
        rr=[r for v,r in got.items() if v.split('-')[1]==k];out[k]={n:float(np.mean([r[n] for r in rr])) for n in rr[0]}
    out['new']={n:float(np.mean([out[k][n] for k in NEW])) for n in out['ABC']}
    for k in FOUR:out[k]=four(x,k,spec,tokens)
    out['other']={n:float(np.mean([out[k][n] for k in OTHER])) for n in ('free','forced','wrong','invalid')}
    return out

def collect(folder,uid,spec,tokens,go):
    """Tables per run: a model name is the uncompressed model, (model, seed, kind) a compressed one."""
    t={};metas={};left={}
    for f in MODELS:
        s,q=spec[family(f)],tokens[family(f)];metas['bf16-'+f],x=read_job(folder,'bf16-'+f,uid);t[f]=table(x,s,q)
        for key in runs(go) if go is not None else first_stage():
            if key[0]==f:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,s,q);left[key]={k:x['why|'+k] for k in FACTORS}
    return t,metas,left

def sets(t,f):return [s for s in SEEDS if (f,s,NEW_WAY) in t]
def pick(t,f,k,where,name):return [t[f,s,k][where][name] for s in sets(t,f)]
def enough(t,f):return len(sets(t,f))==len(SEEDS)

def fourth(t,f):
    """Rule 1. No verdict on a model with fewer than three sets."""
    b=t[f]['ABCD'];g=lambda k,n:np.array(pick(t,f,k,'ABCD',n));old,new=g(OLD_WAY,'chosen4'),g(NEW_WAY,'chosen4');back=g(NEW_WAY,'right4')-g(OLD_WAY,'right4');gain=g(NEW_WAY,'free')-g(OLD_WAY,'free');low=old<=R['lost_at_most']*b['chosen4']
    fault='LOST' if low.all() else 'NOT_LOST' if not low.any() else 'UNCLEAR'
    parts=dict(chosen_again=abs(new.mean()-b['chosen4'])<=R['kept_within'],right_again=back.min()>0 and back.mean()>=R['hit_gain_at_least'],no_harm=gain.mean()>=-R['margin'])
    v='UNREADABLE' if b['free']<R['gate_joint_at_least'] or b['invalid']>R['gate_invalid_at_most'] else 'ONE_SET' if not enough(t,f) else fault if fault!='LOST' else 'LOST_AND_KEPT' if all(parts.values()) else 'LOST_NOT_KEPT'
    m=gain.mean();acc='ONE_SET' if not enough(t,f) else 'BETTER' if m>=R['margin'] and gain.min()>0 else 'WORSE' if m<=-R['margin'] and gain.max()<0 else 'ALIKE' if abs(m)<R['margin'] else 'UNCLEAR'
    return dict(verdict=v,fault=fault,parts={k:bool(x) for k,x in parts.items()},accuracy=dict(verdict=acc,gain=spread(gain)),BF16={n:b[n] for n in ('chosen4','right4','right_abc','free','invalid')},
        **{k:{n:spread(g(k,n)) for n in ('chosen1','chosen2','chosen3','chosen4','right4','right_abc','free','forced','invalid')} for k in KINDS},right4_gain=spread(back))

def symbols_rule(t,f,where,plain):
    """Rules 2 and 3, the rule that W2L used for the recommended recipe. where: the symbols that no answer option of K012 has. plain: ordinary letters."""
    g=lambda k,w,n:np.array(pick(t,f,k,w,n));b=t[f];bad=g(OLD_WAY,where,'invalid');ok=g(NEW_WAY,where,'invalid');fault=bool((bad-ok).min()>=R['fault_at_least']);judge=lambda w:b[w]['free']>=R['gate_joint_at_least']
    parts=dict(no_wrong_letters=g(NEW_WAY,where,'wrong').mean()<=R['cured_at_most'],no_other_words=ok.mean()<=b[where]['invalid']+R['cured_at_most'],more_right=not judge(where) or (g(NEW_WAY,where,'free')-g(OLD_WAY,where,'free')).min()>0,plain_kept=not judge(plain) or g(NEW_WAY,plain,'free').mean()>=g(OLD_WAY,plain,'free').mean()-R['margin'])
    v='ONE_SET' if not enough(t,f) else 'FAULT_CURED' if fault and all(parts.values()) else 'FAULT_NOT_CURED' if fault else 'NO_FAULT' if bad.mean()<=b[where]['invalid']+R['cured_at_most'] else 'UNCLEAR'
    return dict(verdict=v,parts={k:bool(x) for k,x in parts.items()},**{k:{n:spread(g(k,w,m)) for n,w,m in (('wrong',where,'wrong'),('invalid',where,'invalid'),('free',where,'free'),('plain',plain,'free'))} for k in KINDS},gain=spread(g(NEW_WAY,where,'free')-g(OLD_WAY,where,'free')),plain_gain=spread(g(NEW_WAY,plain,'free')-g(OLD_WAY,plain,'free')))

def stop_rule(t):
    """The first set on Qwen. Its other two sets are run only if every part holds."""
    f,s,_=first_stage()[0];b=t[f]['ABCD'];a,c=(t[f,s,k]['ABCD'] for k in KINDS)
    parts=dict(lost=a['chosen4']<=R['lost_at_most']*b['chosen4'],right_again=c['right4']-a['right4']>=R['hit_gain_at_least'],no_harm=c['free']>=a['free']-R['margin'])
    return dict(go=bool(all(parts.values())),parts={k:bool(v) for k,v in parts.items()},model=f,set=s,seen={n:{k:x[k] for k in ('chosen4','right4','right_abc','free')} for n,x in (('BF16',b),(OLD_WAY,a),(NEW_WAY,c))})

def analyze(t,left):
    d=dict(fourth={f:fourth(t,f) for f in MODELS},other={f:symbols_rule(t,f,'other','ABCD') for f in MODELS},nli={f:symbols_rule(t,f,'new','ABC') for f in MODELS})
    n=sum(x['verdict']=='LOST_AND_KEPT' for x in d['fourth'].values());d['overall']='BOTH' if n==len(MODELS) else 'ONE' if n else 'NO'
    d['BF16']={f:{k:{n:t[f][k][n] for n in ('free','forced','wrong','invalid')} for k in (*FOUR,'other','ABC','new','YNM')} for f in MODELS}
    d['survival']={job(*k):{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for k,x in left.items()}
    return d

NAME=dict(pubqwen='Qwen3-4B',pubmistral='Mistral-7B')
WHAT={'BF16':'chưa nén',OLD_WAY:'câu mẫu A/B/C',NEW_WAY:'câu mẫu xáo ký hiệu'}
SAY=dict(BOTH='cả hai mô hình mất đáp án D khi câu mẫu chỉ có A/B/C, và có lại khi xáo ký hiệu',ONE='chỉ một mô hình như vậy',NO='không mô hình nào như vậy theo luật')
PART=dict(chosen_again='D vẫn được chọn quá ít hoặc quá nhiều',right_again='câu có đáp án D chưa đúng hơn rõ',no_harm='tổng số câu đúng giảm quá 3 điểm',lost='câu mẫu A/B/C không làm mất D')
one=lambda x:f"{np.mean(x):5.1f} ("+'; '.join(f'{v:.1f}' for v in x)+')' if len(x)>1 else f'{x[0]:5.1f}'

def text(t,d,metas):
    out=['Công cụ chính thức AutoRound 0.17.0, 2 bit, công thức nó khuyên dùng. Câu mẫu là câu cặp ba đáp án, không có đáp án đúng kèm theo. Đơn vị %, trong ngoặc là từng tập câu mẫu.',
        f'Câu hỏi bốn đáp án: {len(fresh())} câu Belebele chưa từng chấm, tiếng Anh và tiếng Việt. Mỗi chữ là đáp án đúng ở 25% số câu.']
    for f in MODELS:
        out+=['',NAME[f]+', câu bốn đáp án, chữ A/B/C/D bình thường:',f"  {'':22}{'chọn D':26}{'trúng khi đúng là D':26}{'trúng khi đúng là A/B/C':26}{'JointAcc':26}{'lạc'}"]
        for k in ('BF16',*KINDS):
            keys=[f] if k=='BF16' else [(f,s,k) for s in sets(t,f)];out.append(f'  {WHAT[k]:22}'+''.join(f"{one([t[q]['ABCD'][n] for q in keys]):26}" for n in ('chosen4','right4','right_abc','free','invalid')).rstrip())
        out.append(f"  {'':22}{'W/X/Y/Z, 1/2/3/4: lạc':26}{'JointAcc':26}{'câu cặp X/Y/Z, 1/2/3: lạc':26}{'JointAcc':26}{'JointAcc câu cặp A/B/C'}")
        for k in ('BF16',*KINDS):
            keys=[f] if k=='BF16' else [(f,s,k) for s in sets(t,f)];out.append(f'  {WHAT[k]:22}'+''.join(f'{one([t[q][w][n] for q in keys]):26}' for w,n in (('other','invalid'),('other','free'),('new','invalid'),('new','free'),('ABC','free'))).rstrip())
    out+=['','Luật 1, đáp án D: '+f"{d['overall']}: {SAY[d['overall']]}"]
    for f in MODELS:
        x=d['fourth'][f];g=x['accuracy'];out.append(f"  {NAME[f]:12}{x['verdict']}"+(': '+', '.join(PART[n] for n,v in x['parts'].items() if not v) if x['verdict']=='LOST_NOT_KEPT' else '')+f"; JointAcc xáo so với không xáo {g['gain']['value']:+.1f} {g['verdict']}")
    out+=['Luật 2, câu bốn đáp án dùng W/X/Y/Z và 1/2/3/4: '+', '.join(f"{NAME[f]} {x['verdict']}" for f,x in d['other'].items()),'Luật 3, câu cặp dùng X/Y/Z và 1/2/3: '+', '.join(f"{NAME[f]} {x['verdict']}" for f,x in d['nli'].items())]
    out+=['','So với W2L, cùng lượt: '+', '.join(k+(' trùng từng bit' if m['exact'] else f" {100*m['agreement']:.2f}% đáp án trùng") for k,m in metas.items() if 'exact' in m)]
    return '\n'.join(out)+'\n'

def tokens(folder):
    """Run lock and answer tokens (copied from W2G and W2H by prepare.py), all checked."""
    i=folder/'inputs';uid=check_lock(folder);require(sha(i/'formats.json')==C['formats']['sha256'] and sha(i/'four-formats.json')==B['tokens']['sha256'],'Changed answer tokens')
    return uid,load(i/'formats.json'),load(i/'four-formats.json')

def first(folder):
    """Applies the stop rule to the runs of the first stage."""
    f=first_stage()[0][0];uid,spec,tk=tokens(folder);t={f:table(read_job(folder,'bf16-'+f,uid)[1],spec[family(f)],tk[family(f)]),**{k:table(read_job(folder,job(*k),uid)[1],spec[family(f)],tk[family(f)]) for k in first_stage()}};d=stop_rule(t)
    out=[f"{NAME[f]}, tập {d['set']}, câu bốn đáp án A/B/C/D, %:"]+[f"  {WHAT[k]:22}chọn D {v['chosen4']:.1f} | trúng khi đúng là D {v['right4']:.1f} | trúng khi đúng là A/B/C {v['right_abc']:.1f} | JointAcc {v['free']:.1f}" for k,v in d['seen'].items()]
    out+=['Điểm dừng: '+('ĐẠT, chạy cả ba tập' if d['go'] else 'không chạy hai tập còn lại của mô hình này, vì '+'; '.join(PART[k] for k,v in d['parts'].items() if not v))];s='\n'.join(out)+'\n'
    save(folder/'tables/first.json',d);atomic(folder/'tables/first.txt',lambda p:p.write_bytes(s.encode('utf8')));log(s)
    return d

def report(folder):
    uid,spec,tk=tokens(folder);go=load(folder/'tables/first.json')['go'];t,metas,left=collect(folder,uid,spec,tk,go);d=analyze(t,left);d['scope']='four-option: 531 Belebele questions never scored before; NLI: opened V6 dev, the 200 premises of W2G, W2J and W2L'
    dst=folder/'tables';who=lambda k:dict(zip(('model','seed','calibration'),k if isinstance(k,tuple) else (k,'','BF16')))
    write_rows(dst/'four.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in FOUR])
    write_rows(dst/'nli.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in ('ABC',*NEW,'YNM')])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(t,d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
