"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Rule 1: calibrated on two kinds of questions with the ordinary letters (MIXFIX), does the fault stay? Rule 2: do two kinds of questions and new symbols (MIX) give the best model so far, with D in its place? Both are the rules of W2P, unchanged.
Rule 3: do new symbols cost anything on plain text, MIX against MIXFIX?
Condition better: the first pair decides whether the other two sets follow."""
import csv,io,math
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,B,SEEDS,GROUPS,FACTORS,NEW,FOUR,LANGS,BASIC,plan,group_runs,job,nli_views,truth,fresh,check_lock,check_answers,read_job,old_answers

TABLES=('decision.json','four.csv','nli.csv','text.csv','why.csv','cost.csv','summary.txt')
R=C['rules']
USUAL,SHUFFLED,FIX,MIX='K012','WIDE','MIXFIX','MIX'      # the first two are runs of W2N
OTHER=FOUR[1:]                                           # W, X, Y, Z and 1, 2, 3, 4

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
    """Percentages for one NLI view, as in W2G, W2J, W2L, W2N and W2P."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);at=spots(code);joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),**letters_of(top,lab,spec))

def four(x,k,spec,tokens):
    """Percentages for one symbol set of the four-option questions. chosen1-4: how often each symbol is the answer. right1-4: how often the answer is right when that symbol is right."""
    lab=np.array(tokens[k]['labels']);top=np.concatenate([x[f'bele-{k}-{p}-top'] for p in range(4)]);z=np.concatenate([x[f'bele-{k}-{p}'][...,:4] for p in range(4)]);y=np.concatenate([np.full(len(x[f'bele-{k}-{p}-top']),p) for p in range(4)]);ok=top==lab[y][:,None]
    return dict(free=float(100*ok.all(1).mean()),forced=float(100*(z.argmax(-1)==y[:,None]).all(1).mean()),**letters_of(top,lab,spec),**{f'chosen{i+1}':float(100*(top==lab[i]).mean()) for i in range(4)},**{f'right{i+1}':float(100*ok[y==i].mean()) for i in range(4)},right_abc=float(100*ok[y<3].mean()))

def table(x,spec,tokens):
    """symbols -> numbers of one run. text: the mean loss per token on plain text, where it was measured."""
    got={v:measure(x[v],x[v+'-top'],v,spec) for v in nli_views()};out={}
    for k in ('ABC',*NEW,'YNM'):
        rr=[r for v,r in got.items() if v.split('-')[1]==k];out[k]={n:float(np.mean([r[n] for r in rr])) for n in rr[0]}
    mean=lambda ks:{n:float(np.mean([out[k][n] for k in ks])) for n in ('free','forced','wrong','invalid')}
    out['new']=mean(NEW)
    for k in FOUR:out[k]=four(x,k,spec,tokens)
    out['other']=mean(OTHER);out['nli']=mean(('ABC',*NEW));out['text']={l:float(x['text|'+l].astype(float).mean()) for l in LANGS if 'text|'+l in x};return out

def sets(t,arm):return [s for s in SEEDS if (arm,s) in t]
def pick(t,arm,k,n):return np.array([t[arm,s][k][n] for s in sets(t,arm)])
def enough(t,*arms):return all(len(sets(t,a))==len(SEEDS) for a in arms)

def rule1(t):
    """Two kinds of questions, ordinary letters. Is the fault still there?"""
    b=t['BF16'];gap={p:pick(t,FIX,p,'invalid')-pick(t,MIX,p,'invalid') for p in ('new','other')};still=[p for p,d in gap.items() if d.min()>=R['fault_at_least']]
    v='ONE_SET' if not enough(t,FIX,MIX) else 'STILL_FAULTY' if len(still)==2 else 'ONE_PLACE' if still else 'NO_FAULT' if all(pick(t,FIX,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most'] for p in gap) else 'UNCLEAR'
    return dict(verdict=v,where=still,gap={p:spread(d) for p,d in gap.items()})

def rule2(t):
    """Two kinds of questions and new symbols, against the shuffled NLI set of W2N."""
    b=t['BF16'];n=sets(t,MIX);old=lambda k,m:np.array([t[SHUFFLED,s][k][m] for s in n]);read=pick(t,MIX,'ABCD','free')-old('ABCD','free');nli=pick(t,MIX,'nli','free')-old('nli','free')
    parts=dict(clean_symbols=all(pick(t,MIX,p,'wrong').mean()<=R['clean_at_most'] and pick(t,MIX,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most'] for p in ('new','other')),d_in_place=abs(pick(t,MIX,'ABCD','chosen4').mean()-b['ABCD']['chosen4'])<=R['kept_within'],reads_better=read.min()>0 and read.mean()>=R['reading_gain_at_least'],nli_kept=nli.mean()>=-R['margin'])
    return dict(verdict='ONE_SET' if not enough(t,MIX) else 'ALL_HOLD' if all(parts.values()) else 'NOT_ALL',parts={k:bool(v) for k,v in parts.items()},reading_gain=spread(read),nli_gain=spread(nli),chosen4=spread(pick(t,MIX,'ABCD','chosen4')),right4=spread(pick(t,MIX,'ABCD','right4')))

def rule3(t):
    """Plain text. The loss per token of MIX minus that of MIXFIX. A difference of 0.05 is about 5% more perplexity."""
    d={l:pick(t,MIX,'text',l)-pick(t,FIX,'text',l) for l in LANGS}
    return dict(verdict='ONE_SET' if not enough(t,FIX,MIX) else 'NO_HARM' if all(x.mean()<=R['text_worse_at_most'] for x in d.values()) else 'HARM',loss_change={l:spread(x) for l,x in d.items()})

def go_on(t):
    """After the first pair: the other two sets are run only if MIX reads clearly better than the shuffled NLI set of W2N."""
    s=SEEDS[0];return t[MIX,s]['ABCD']['free']>=t[SHUFFLED,s]['ABCD']['free']+R['go_reading_gain']

# ---- everything

def tokens(folder):
    """Run lock and answer tokens (copied from W2G and W2H by prepare.py), all checked."""
    i=folder/'inputs';uid=check_lock(folder);require(sha(i/'formats.json')==C['formats']['sha256'] and sha(i/'four-formats.json')==B['tokens']['sha256'],'Changed answer tokens')
    return uid,load(i/'formats.json')['mistral'],load(i/'four-formats.json')['mistral']

def collect(folder,runs):
    """Tables of the uncompressed model, of W2N's runs, and of the given runs of this package."""
    uid,spec,tk=tokens(folder);metas={};left={};metas[BASIC],x=read_job(folder,BASIC,uid);t={'BF16':table(x,spec,tk)}
    for k in (USUAL,SHUFFLED):
        for s in SEEDS:n=job(k,s);x=check_answers(old_answers(n),n,False);t[k,s]=table(x,spec,tk);left[k,s]={f:x['why|'+f] for f in FACTORS}
    for key in runs:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,spec,tk);left[key]={f:x['why|'+f] for f in FACTORS}
    return t,metas,left

def flags(folder,upto=None):
    """Conditions in the order of the groups, each from the runs before its group. Stops before the group named upto, whose own condition is included."""
    out={};runs=[]
    for g in GROUPS:
        if g['when']!='always':out[g['when']]=bool(go_on(collect(folder,runs)[0]))
        if g['name']==upto:break
        if g['when']=='always' or out[g['when']]:runs+=group_runs(g)
    return out

def analyze(t,found,left):
    d=dict(flags=found,mixed_usual=rule1(t),mixed_shuffled=rule2(t),plain_text=rule3(t))
    d['arms']={k:{p:{n:spread(pick(t,k,p,n)) for n in ('free','wrong','invalid')} for p in ('ABC','new','nli','ABCD','other')} for k in (USUAL,SHUFFLED,FIX,MIX)}
    d['mixed_d']={k:dict(chosen4=spread(pick(t,k,'ABCD','chosen4')),right4=spread(pick(t,k,'ABCD','right4'))) for k in (USUAL,SHUFFLED,FIX,MIX)}
    d['perplexity']={'BF16':{l:math.exp(t['BF16']['text'][l]) for l in LANGS},**{k:{l:spread(np.exp(pick(t,k,'text',l))) for l in LANGS} for k in (FIX,MIX)}}
    d['BF16']={k:{n:t['BF16'][k][n] for n in ('free','forced','wrong','invalid')} for k in (*FOUR,'other','ABC','new','YNM','nli')}
    d['survival']={f'{k}-{s}':{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for (k,s),x in left.items()}
    return d

WHAT={USUAL:'câu cặp, A/B/C (W2N)',SHUFFLED:'câu cặp, xáo (W2N)',FIX:'trộn, chữ cố định',MIX:'trộn, xáo nhãn'}
COLS=((('new','invalid'),'lạc câu cặp'),(('other','invalid'),'lạc đọc hiểu'),(('ABCD','chosen4'),'chọn D'),(('ABCD','right4'),'trúng D'),(('ABCD','free'),'JA đọc A-D'),(('other','free'),'JA đọc mới'),(('ABC','free'),'JA cặp A/B/C'),(('new','free'),'JA cặp mới'))
SAY1=dict(STILL_FAULTY='trộn hai loại bài mà giữ chữ quen thì vẫn lỗi, ở cả hai loại câu hỏi',ONE_PLACE='vẫn lỗi ở một loại câu hỏi',NO_FAULT='trộn hai loại bài là hết lỗi, không cần xáo nhãn',UNCLEAR='chưa rõ',ONE_SET='mới có một tập')
SAY2=dict(ALL_HOLD='đạt đủ bốn điều',NOT_ALL='thiếu',ONE_SET='mới có một tập')
SAY3=dict(NO_HARM='xáo nhãn không làm kém đi trên văn bản thường',HARM='xáo nhãn làm kém đi trên văn bản thường',ONE_SET='mới có một tập')
PART=dict(clean_symbols='còn trả lời lạc',d_in_place='D vẫn lệch quá 8 điểm',reads_better='đọc hiểu chưa hơn rõ bản xáo câu cặp',nli_kept='câu cặp kém đi quá 3 điểm')
one=lambda x,n=1:f"{np.mean(x):.{n}f}"+(' ('+'; '.join(f'{v:.0f}' for v in x)+')' if len(x)>1 else '')

def text(t,d):
    out=['Mistral-7B, AutoRound 0.17.0, công thức khuyên dùng, 2 bit. Đơn vị %, trong ngoặc là từng tập câu mẫu. JA = JointAcc.',f"{'':26}"+''.join(f'{n:23}' for _,n in COLS).rstrip(),f"{'bản gốc':26}"+''.join(f"{t['BF16'][k][n]:<23.1f}" for (k,n),_ in COLS).rstrip()]
    out+=[f'{name:26}'+''.join(f'{one(pick(t,arm,k,n)):23}' for (k,n),_ in COLS).rstrip() for arm,name in WHAT.items() if sets(t,arm)]
    p=d['perplexity'];out+=['','Độ rối trên văn bản web (perplexity, thấp là tốt), Anh / Việt: '+'; '.join([f"bản gốc {p['BF16']['en']:.2f} / {p['BF16']['vi']:.2f}"]+[f"{WHAT[k]} {p[k]['en']['value']:.2f} / {p[k]['vi']['value']:.2f}" for k in (FIX,MIX)]),'']
    a,b,c=d['mixed_usual'],d['mixed_shuffled'],d['plain_text'];drift=', '.join(f"{100*(math.exp(x['value'])-1):+.1f}% ({l})" for l,x in c['loss_change'].items())
    out+=[f"Luật 1, trộn bài, chữ cố định: {a['verdict']}, {SAY1[a['verdict']]}",f"Luật 2, trộn bài và xáo nhãn: {b['verdict']}, {SAY2[b['verdict']]}"+(': '+', '.join(PART[k] for k,v in b['parts'].items() if not v) if b['verdict']=='NOT_ALL' else '')+f"; đọc hiểu A-D {b['reading_gain']['value']:+.1f}, câu cặp {b['nli_gain']['value']:+.1f} so với chỉ xáo câu cặp",f"Luật 3, văn bản thường: {c['verdict']}, {SAY3[c['verdict']]}; đổi {drift}"]
    out+=['Điều kiện: '+', '.join(f"{k} {'có' if v else 'không'}" for k,v in d['flags'].items())]
    return '\n'.join(out)+'\n'

def report(folder):
    found=flags(folder);t,metas,left=collect(folder,plan(found));d=analyze(t,found,left);d['scope']=f"{len(fresh())} Belebele questions, scored before in W2N; NLI: opened V6 dev, the 200 premises of W2G, W2J, W2L, W2N and W2P; plain text: {C['text']['blocks']} C4 blocks per language, never used before"
    dst=folder/'tables';who=lambda k:dict(zip(('calibration','seed'),k if isinstance(k,tuple) else ('BF16','')))
    write_rows(dst/'four.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in FOUR])
    write_rows(dst/'nli.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in ('ABC',*NEW,'YNM')])
    write_rows(dst/'text.csv',[dict(who(k),language=l,loss=round(v,6),perplexity=round(math.exp(v),4)) for k,x in t.items() for l,v in x['text'].items()])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','packed_sha','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(t,d)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
