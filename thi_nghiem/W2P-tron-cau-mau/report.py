"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Part 1, bits. The usual calibration (K012) at 3 bits with three sets, and at 4 bits with one. Clean: no more strays than the original plus 2 points, and D not lost. Where it is not clean, the same with new symbols (WIDE).
Part 2, two kinds of questions in the calibration set, 2 bits. Rule 1: does the fault stay when the letters are the ordinary ones (MIXFIX)? Rule 2: do two kinds of questions and new symbols (MIX) give the best model so far, and D in its place?
Conditions. mix: the first pair decides whether the other two sets follow. three and four: anything not clean at 3 or 4 bits."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,B,SEEDS,GROUPS,FLAGS,FACTORS,NEW,FOUR,BASIC,plan,group_runs,job,before,nli_views,truth,fresh,check_lock,check_answers,read_job,old_answers

TABLES=('decision.json','four.csv','nli.csv','why.csv','cost.csv','summary.txt')
R=C['rules']
USUAL,SHUFFLED=(2,'K012'),(2,'WIDE')      # the runs of W2N
FIX,MIX=(2,'MIXFIX'),(2,'MIX')
OTHER=FOUR[1:]                            # W, X, Y, Z and 1, 2, 3, 4
PLACES=('new','YNM','other')              # NLI with new symbols, NLI with yes, maybe, no, reading questions with new symbols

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
    """Percentages for one NLI view, as in W2G, W2J, W2L and W2N."""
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
    mean=lambda ks:{n:float(np.mean([out[k][n] for k in ks])) for n in ('free','forced','wrong','invalid')}
    out['new']=mean(NEW)
    for k in FOUR:out[k]=four(x,k,spec,tokens)
    out['other']=mean(OTHER);out['nli']=mean(('ABC',*NEW));return out

def sets(t,arm):return [s for s in SEEDS if (*arm,s) in t]
def pick(t,arm,k,n):return np.array([t[(*arm,s)][k][n] for s in sets(t,arm)])
def enough(t,*arms):return all(len(sets(t,a))==len(SEEDS) for a in arms)

# ---- part 1

def lost(x,b):return x['ABCD']['chosen4']<=R['lost_at_most']*b['ABCD']['chosen4']
def clean(x,b):return all(x[p]['invalid']<=b[p]['invalid']+R['clean_at_most'] for p in PLACES) and not lost(x,b)

def bits(t,n):
    """The usual calibration at n bits, and the cure where there is something to cure."""
    b,use,new=t['BF16'],(n,'K012'),(n,'WIDE');tidy=[clean(t[(*use,s)],b) for s in sets(t,use)];out=dict(sets=len(tidy),clean=tidy,**{k:{p:spread(pick(t,use,p,k)) for p in ('ABC','new','YNM','ABCD','other')} for k in ('invalid','free')},chosen4=spread(pick(t,use,'ABCD','chosen4')))
    if all(tidy):return dict(out,verdict='NOT_SEEN' if enough(t,use) else 'CLEAN_ONE_SET')
    if not enough(t,use,new):return dict(out,verdict='UNFINISHED')
    where=[p for p in PLACES if (pick(t,use,p,'invalid')-pick(t,new,p,'invalid')).min()>=R['fault_at_least']]+['D']*all(lost(t[(*use,s)],b) for s in SEEDS)
    cured={p:bool(abs(pick(t,new,'ABCD','chosen4').mean()-b['ABCD']['chosen4'])<=R['kept_within'] if p=='D' else pick(t,new,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most']) for p in where}
    return dict(out,verdict='SEEN' if where else 'A_LITTLE',where=where,cured=cured,gain={p:spread(pick(t,new,p,'free')-pick(t,use,p,'free')) for p in ('ABC','new','YNM','ABCD','other')})

# ---- part 2

def rule1(t):
    """Two kinds of questions, ordinary letters. Is the fault still there?"""
    b=t['BF16'];gap={p:pick(t,FIX,p,'invalid')-pick(t,MIX,p,'invalid') for p in ('new','other')};still=[p for p,d in gap.items() if d.min()>=R['fault_at_least']]
    v='ONE_SET' if not enough(t,FIX,MIX) else 'STILL_FAULTY' if len(still)==2 else 'ONE_PLACE' if still else 'NO_FAULT' if all(pick(t,FIX,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most'] for p in gap) else 'UNCLEAR'
    return dict(verdict=v,where=still,gap={p:spread(d) for p,d in gap.items()})

def rule2(t):
    """Two kinds of questions and new symbols, against the shuffled NLI set of W2N."""
    b=t['BF16'];n=sets(t,MIX);old=lambda k,m:np.array([t[(*SHUFFLED,s)][k][m] for s in n]);read=pick(t,MIX,'ABCD','free')-old('ABCD','free');nli=pick(t,MIX,'nli','free')-old('nli','free')
    parts=dict(clean_symbols=all(pick(t,MIX,p,'wrong').mean()<=R['clean_at_most'] and pick(t,MIX,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most'] for p in ('new','other')),d_in_place=abs(pick(t,MIX,'ABCD','chosen4').mean()-b['ABCD']['chosen4'])<=R['kept_within'],reads_better=read.min()>0 and read.mean()>=R['reading_gain_at_least'],nli_kept=nli.mean()>=-R['margin'])
    return dict(verdict='ONE_SET' if not enough(t,MIX) else 'ALL_HOLD' if all(parts.values()) else 'NOT_ALL',parts={k:bool(v) for k,v in parts.items()},reading_gain=spread(read),nli_gain=spread(nli),chosen4=spread(pick(t,MIX,'ABCD','chosen4')),right4=spread(pick(t,MIX,'ABCD','right4')))

def go_on(t):
    """After the first pair: the other two sets are run only if both hold."""
    s=SEEDS[0];a,c,w=(t[(*k,s)] for k in (FIX,MIX,SHUFFLED))
    return dict(fault_stays=any(a[p]['invalid']-c[p]['invalid']>=R['fault_at_least'] for p in ('new','other')),reads_better=c['ABCD']['free']>=w['ABCD']['free']+R['go_reading_gain'])

def flag(t,name):
    """The condition of a group, from the runs before it."""
    if name=='mix':return all(go_on(t).values())
    n=dict(three=3,four=4)[name];return not all(clean(t[n,'K012',s],t['BF16']) for s in sets(t,(n,'K012')))

# ---- everything

def tokens(folder):
    """Run lock and answer tokens (copied from W2G and W2H by prepare.py), all checked."""
    i=folder/'inputs';uid=check_lock(folder);require(sha(i/'formats.json')==C['formats']['sha256'] and sha(i/'four-formats.json')==B['tokens']['sha256'],'Changed answer tokens')
    return uid,load(i/'formats.json')['qwen'],load(i/'four-formats.json')['qwen']

def collect(folder,runs):
    """Tables of the uncompressed model, of W2N's 2-bit runs, and of the given runs of this package."""
    uid,spec,tk=tokens(folder);metas={};left={};metas[BASIC],x=read_job(folder,BASIC,uid);t={'BF16':table(x,spec,tk)}
    for arm in (USUAL,SHUFFLED):
        for s in SEEDS:n=before(arm[1],s);x=check_answers(old_answers(n),n);t[(*arm,s)]=table(x,spec,tk);left[(*arm,s)]={k:x['why|'+k] for k in FACTORS}
    for key in runs:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,spec,tk);left[key]={k:x['why|'+k] for k in FACTORS}
    return t,metas,left

def flags(folder,upto=None):
    """Conditions in the order of the groups, each from the runs before its group. Stops before the group named upto, whose own condition is included."""
    out={};runs=[]
    for g in GROUPS:
        if g['when']!='always':out[g['when']]=flag(collect(folder,runs)[0],g['when'])
        if g['name']==upto:break
        if g['when']=='always' or out[g['when']]:runs+=group_runs(g)
    return out

def analyze(t,found,left):
    d=dict(flags=found,bits3=bits(t,3),bits4=bits(t,4),mixed_usual=rule1(t),mixed_shuffled=rule2(t),go_on={k:bool(v) for k,v in go_on(t).items()})
    d['mixed_d']={k[1]:dict(chosen4=spread(pick(t,k,'ABCD','chosen4')),right4=spread(pick(t,k,'ABCD','right4')),free=spread(pick(t,k,'ABCD','free'))) for k in (USUAL,SHUFFLED,FIX,MIX)}
    d['BF16']={k:{n:t['BF16'][k][n] for n in ('free','forced','wrong','invalid')} for k in (*FOUR,'other','ABC','new','YNM','nli')}
    d['survival']={f'W{b}-{k}-{s}':{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for (b,k,s),x in left.items()}
    return d

WHAT={(2,'K012'):'2 bit, câu cặp A/B/C (W2N)',(2,'WIDE'):'2 bit, câu cặp xáo (W2N)',(2,'MIXFIX'):'2 bit, trộn, chữ cố định',(2,'MIX'):'2 bit, trộn, xáo nhãn',(3,'K012'):'3 bit, câu cặp A/B/C',(3,'WIDE'):'3 bit, câu cặp xáo',(4,'K012'):'4 bit, câu cặp A/B/C',(4,'WIDE'):'4 bit, câu cặp xáo'}
COLS=((('new','invalid'),'lạc câu cặp'),(('YNM','invalid'),'lạc y/m/n'),(('other','invalid'),'lạc đọc hiểu'),(('ABCD','chosen4'),'chọn D'),(('ABCD','right4'),'trúng D'),(('ABCD','free'),'JA đọc A-D'),(('other','free'),'JA đọc mới'),(('ABC','free'),'JA cặp A/B/C'),(('new','free'),'JA cặp mới'))
SAY1=dict(STILL_FAULTY='trộn hai loại bài mà giữ chữ quen thì vẫn lỗi, ở cả hai loại câu hỏi',ONE_PLACE='vẫn lỗi ở một loại câu hỏi',NO_FAULT='trộn hai loại bài là hết lỗi, không cần xáo nhãn',UNCLEAR='chưa rõ',ONE_SET='mới có một tập')
SAY2=dict(ALL_HOLD='đạt đủ bốn điều',NOT_ALL='thiếu',ONE_SET='mới có một tập')
PART=dict(clean_symbols='còn trả lời lạc',d_in_place='D vẫn lệch quá 8 điểm',reads_better='đọc hiểu chưa hơn rõ bản xáo câu cặp',nli_kept='câu cặp kém đi quá 3 điểm')
SAYB=dict(NOT_SEEN='không thấy lỗi ở cả ba tập',CLEAN_ONE_SET='không thấy lỗi, mới một tập',SEEN='có lỗi',A_LITTLE='có dấu hiệu nhưng chưa đủ để gọi là lỗi',UNFINISHED='chưa đủ lượt')
PLACE=dict(new='câu cặp ký hiệu mới',YNM='yes/maybe/no',other='đọc hiểu ký hiệu mới',D='đáp án D')
one=lambda x:f"{np.mean(x):.1f}"+(' ('+'; '.join(f'{v:.0f}' for v in x)+')' if len(x)>1 else '')

def text(t,d):
    out=['Qwen3-4B, AutoRound 0.17.0, công thức khuyên dùng. Đơn vị %, trong ngoặc là từng tập câu mẫu. JA = JointAcc.',f"{'':28}"+''.join(f'{n:20}' for _,n in COLS).rstrip(),f"{'bản gốc':28}"+''.join(f"{t['BF16'][k][n]:<20.1f}" for (k,n),_ in COLS).rstrip()]
    out+=[f'{name:28}'+''.join(f'{one(pick(t,arm,k,n)):20}' for (k,n),_ in COLS).rstrip() for arm,name in WHAT.items() if sets(t,arm)]
    out+=['']+[f"{n} bit: {(x:=d[f'bits{n}'])['verdict']}, {SAYB[x['verdict']]}"+(': '+', '.join(PLACE[p]+(' (xáo thì hết)' if x['cured'][p] else ' (xáo chưa hết)') for p in x['where']) if x.get('where') else '') for n in (3,4)]
    a,b=d['mixed_usual'],d['mixed_shuffled'];out+=[f"Luật 1, trộn bài, chữ cố định: {a['verdict']}, {SAY1[a['verdict']]}",f"Luật 2, trộn bài và xáo nhãn: {b['verdict']}, {SAY2[b['verdict']]}"+(': '+', '.join(PART[k] for k,v in b['parts'].items() if not v) if b['verdict']=='NOT_ALL' else '')+f"; đọc hiểu A-D {b['reading_gain']['value']:+.1f}, câu cặp {b['nli_gain']['value']:+.1f} so với chỉ xáo câu cặp"]
    out+=['Điều kiện: '+', '.join(f"{k} {'có' if v else 'không'}" for k,v in d['flags'].items())]
    return '\n'.join(out)+'\n'

def report(folder):
    found=flags(folder);t,metas,left=collect(folder,plan(found));d=analyze(t,found,left);d['scope']=f"{len(fresh())} Belebele questions, scored once before in W2N; NLI: opened V6 dev, the 200 premises of W2G, W2J, W2L and W2N"
    dst=folder/'tables';who=lambda k:dict(zip(('bits','calibration','seed'),k if isinstance(k,tuple) else (16,'BF16','')))
    write_rows(dst/'four.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in FOUR])
    write_rows(dst/'nli.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in ('ABC',*NEW,'YNM')])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('bits','quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(t,d)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
