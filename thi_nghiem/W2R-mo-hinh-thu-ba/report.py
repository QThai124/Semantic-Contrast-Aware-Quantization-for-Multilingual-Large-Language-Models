"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Rule 1. NLI with symbols that no calibration set has: wrong answers after the usual calibration (K012), and the cure (WIDE). The rule of W2L and W2N.
Rule 2. The same for reading questions with W, X, Y, Z and with 1, 2, 3, 4. Rule 3. Ordinary reading questions, A to D: does the model stop choosing D, is D back? Both are rules of W2N.
Rule 4. Two kinds of questions with new symbols (MIX): the best model so far? The rule of W2P and W2Q. Rule 5. Do new symbols cost anything on plain text? The limit of W2Q, here WIDE against K012.
Conditions. readable: the uncompressed model gives an offered symbol. fault: the first pair shows any fault. holds: on all three sets the changing symbols remove most of it."""
import csv,io,math
import numpy as np
from common import save,atomic,log,load
from design import C,SEEDS,GROUPS,FLAGS,FACTORS,NEW,FOUR,LANGS,BASIC,plan,group_runs,job,nli_views,truth,fresh,check_lock,read_job

TABLES=('decision.json','four.csv','nli.csv','text.csv','why.csv','cost.csv','summary.txt')
R=C['rules']
USUAL,SHUFFLED,MIX='K012','WIDE','MIX'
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
    """Percentages for one NLI view, as in W2G, W2J, W2L, W2N, W2P and W2Q."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);at=spots(code);joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),**letters_of(top,lab,spec))

def four(x,k,spec):
    """Percentages for one symbol set of the four-option questions. chosen1-4: how often each symbol is the answer. right1-4: how often the answer is right when that symbol is right."""
    lab=np.array(spec[k]['labels']);top=np.concatenate([x[f'bele-{k}-{p}-top'] for p in range(4)]);z=np.concatenate([x[f'bele-{k}-{p}'][...,:4] for p in range(4)]);y=np.concatenate([np.full(len(x[f'bele-{k}-{p}-top']),p) for p in range(4)]);ok=top==lab[y][:,None]
    return dict(free=float(100*ok.all(1).mean()),forced=float(100*(z.argmax(-1)==y[:,None]).all(1).mean()),**letters_of(top,lab,spec),**{f'chosen{i+1}':float(100*(top==lab[i]).mean()) for i in range(4)},**{f'right{i+1}':float(100*ok[y==i].mean()) for i in range(4)},right_abc=float(100*ok[y<3].mean()))

def table(x,spec):
    """symbols -> numbers of one run. text: the mean loss per token on plain text."""
    got={v:measure(x[v],x[v+'-top'],v,spec) for v in nli_views()};out={}
    for k in ('ABC',*NEW,'YNM'):
        rr=[r for v,r in got.items() if v.split('-')[1]==k];out[k]={n:float(np.mean([r[n] for r in rr])) for n in rr[0]}
    mean=lambda ks:{n:float(np.mean([out[k][n] for k in ks])) for n in ('free','forced','wrong','invalid')}
    out['new']=mean(NEW)
    for k in FOUR:out[k]=four(x,k,spec)
    out['other']=mean(OTHER);out['nli']=mean(('ABC',*NEW));out['text']={l:float(x['text|'+l].astype(float).mean()) for l in LANGS};return out

def sets(t,arm):return [s for s in SEEDS if (arm,s) in t]
def pick(t,arm,k,n):return np.array([t[arm,s][k][n] for s in sets(t,arm)])
def enough(t,*arms):return all(len(sets(t,a))==len(SEEDS) for a in arms)

# ---- rules

def symbols_rule(t,where,plain):
    """Rules 1 and 2. where: the symbols that no calibration set of K012 has. plain: ordinary letters, which must not get worse."""
    b=t['BF16'];g=lambda k,w,n:pick(t,k,w,n);bad,ok=g(USUAL,where,'invalid'),g(SHUFFLED,where,'invalid');fault=bool((bad-ok).min()>=R['fault_at_least']);judge=lambda w:b[w]['free']>=R['gate_joint_at_least'];gain=g(SHUFFLED,where,'free')-g(USUAL,where,'free');kept=g(SHUFFLED,plain,'free')-g(USUAL,plain,'free')
    parts=dict(no_wrong_letters=g(SHUFFLED,where,'wrong').mean()<=R['cured_at_most'],no_other_words=ok.mean()<=b[where]['invalid']+R['cured_at_most'],more_right=not judge(where) or gain.min()>0,plain_kept=not judge(plain) or kept.mean()>=-R['margin'])
    v='ONE_SET' if not enough(t,USUAL,SHUFFLED) else 'FAULT_CURED' if fault and all(parts.values()) else 'FAULT_NOT_CURED' if fault else 'NO_FAULT' if bad.mean()<=b[where]['invalid']+R['cured_at_most'] else 'UNCLEAR'
    return dict(verdict=v,fault=fault,parts={k:bool(x) for k,x in parts.items()},accuracy_judged={w:bool(judge(w)) for w in (where,plain)},gain=spread(gain),plain_gain=spread(kept))

def fourth(t):
    """Rule 3."""
    b=t['BF16']['ABCD'];g=lambda k,n:pick(t,k,'ABCD',n);old,new=g(USUAL,'chosen4'),g(SHUFFLED,'chosen4');back=g(SHUFFLED,'right4')-g(USUAL,'right4');gain=g(SHUFFLED,'free')-g(USUAL,'free');low=old<=R['lost_at_most']*b['chosen4']
    fault='LOST' if low.all() else 'NOT_LOST' if not low.any() else 'UNCLEAR'
    parts=dict(chosen_again=abs(new.mean()-b['chosen4'])<=R['kept_within'],right_again=back.min()>0 and back.mean()>=R['hit_gain_at_least'],no_harm=gain.mean()>=-R['margin'])
    v='UNREADABLE' if b['free']<R['gate_joint_at_least'] or b['invalid']>R['gate_invalid_at_most'] else 'ONE_SET' if not enough(t,USUAL,SHUFFLED) else fault if fault!='LOST' else 'LOST_AND_KEPT' if all(parts.values()) else 'LOST_NOT_KEPT'
    return dict(verdict=v,fault=fault,parts={k:bool(x) for k,x in parts.items()},gain=spread(gain),right4_gain=spread(back))

def mixed_rule(t):
    """Rule 4, against the shuffled NLI set."""
    b=t['BF16'];n=sets(t,MIX);v='NOT_RUN' if not n else 'ONE_SET' if not enough(t,MIX,SHUFFLED) else None
    if v:return dict(verdict=v)
    old=lambda k,m:np.array([t[SHUFFLED,s][k][m] for s in n]);read=pick(t,MIX,'ABCD','free')-old('ABCD','free');nli=pick(t,MIX,'nli','free')-old('nli','free')
    parts=dict(clean_symbols=all(pick(t,MIX,p,'wrong').mean()<=R['clean_at_most'] and pick(t,MIX,p,'invalid').mean()<=b[p]['invalid']+R['clean_at_most'] for p in ('new','other')),d_in_place=abs(pick(t,MIX,'ABCD','chosen4').mean()-b['ABCD']['chosen4'])<=R['kept_within'],reads_better=read.min()>0 and read.mean()>=R['reading_gain_at_least'],nli_kept=nli.mean()>=-R['margin'])
    return dict(verdict='ALL_HOLD' if all(parts.values()) else 'NOT_ALL',parts={k:bool(x) for k,x in parts.items()},reading_gain=spread(read),nli_gain=spread(nli))

def text_rule(t):
    """Rule 5. The loss per token of WIDE minus that of K012. A difference of 0.05 is about 5% more perplexity."""
    d={l:pick(t,SHUFFLED,'text',l)-pick(t,USUAL,'text',l) for l in LANGS}
    return dict(verdict='ONE_SET' if not enough(t,USUAL,SHUFFLED) else 'NO_HARM' if all(x.mean()<=R['text_worse_at_most'] for x in d.values()) else 'HARM',loss_change={l:spread(x) for l,x in d.items()})

# ---- conditions

def readable(t):
    """The test makes no sense if the uncompressed model itself often answers with something else."""
    return max(t['BF16'][p]['invalid'] for p in ('ABC','new'))<=R['gate_stray_at_most']

def shows_fault(t):
    """After the first pair: any of the three faults is enough to go on."""
    s=SEEDS[0];a,b=t[USUAL,s],t[SHUFFLED,s]
    return any(a[p]['invalid']-b[p]['invalid']>=R['fault_at_least'] for p in ('new','other')) or a['ABCD']['chosen4']<=R['lost_at_most']*t['BF16']['ABCD']['chosen4']

def holds(t):
    """After three pairs: there is a fault on every set, and changing symbols remove at least ten points of it."""
    return symbols_rule(t,'new','ABC')['fault'] or symbols_rule(t,'other','ABCD')['fault']

ASK=dict(zip(FLAGS,(readable,shows_fault,holds)))

# ---- everything

def collect(folder,runs):
    """Tables of the uncompressed model and of the given runs."""
    uid=check_lock(folder);spec=load(folder/'inputs/formats.json');metas={};left={};metas[BASIC],x=read_job(folder,BASIC,uid);t={'BF16':table(x,spec)}
    for key in runs:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,spec);left[key]={f:x['why|'+f] for f in FACTORS}
    return t,metas,left

def flags(folder,upto=None):
    """Conditions in the order of the groups, each from the runs before its group. Stops before the group named upto, whose own condition is included."""
    out={};runs=[]
    for g in GROUPS:
        out[g['when']]=all(out.values()) and bool(ASK[g['when']](collect(folder,runs)[0]))
        if g['name']==upto:break
        if out[g['when']]:runs+=group_runs(g)
    return out

def analyze(t,found,left):
    d=dict(flags=found);arms=[k for k in (USUAL,SHUFFLED,MIX) if sets(t,k)]
    if sets(t,USUAL):d.update(pairs=symbols_rule(t,'new','ABC'),reading=symbols_rule(t,'other','ABCD'),fourth=fourth(t),mixed=mixed_rule(t),plain_text=text_rule(t))
    d['arms']={k:{**{p:{n:spread(pick(t,k,p,n)) for n in ('free','forced','wrong','invalid')} for p in ('ABC','new','YNM','nli','ABCD','other')},'D':{n:spread(pick(t,k,'ABCD',n)) for n in ('chosen4','right4','right_abc')}} for k in arms}
    d['perplexity']={'BF16':{l:math.exp(t['BF16']['text'][l]) for l in LANGS},**{k:{l:spread(np.exp(pick(t,k,'text',l))) for l in LANGS} for k in arms}}
    d['BF16']={**{k:{n:t['BF16'][k][n] for n in ('free','forced','wrong','invalid')} for k in (*FOUR,'other','ABC','new','YNM','nli')},'D':{n:t['BF16']['ABCD'][n] for n in ('chosen4','right4','right_abc')}}
    d['survival']={f'{k}-{s}':{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for (k,s),x in left.items()}
    return d

WHAT={USUAL:'câu cặp, luôn A/B/C',SHUFFLED:'câu cặp, xáo nhãn',MIX:'trộn hai bài, xáo nhãn'}
COLS=((('new','wrong'),'nhầm chữ, cặp'),(('new','invalid'),'lạc, cặp'),(('other','invalid'),'lạc, đọc'),(('ABCD','chosen4'),'chọn D'),(('ABCD','right4'),'trúng D'),(('ABC','free'),'JA cặp A/B/C'),(('new','free'),'JA cặp mới'),(('ABCD','free'),'JA đọc A-D'),(('other','free'),'JA đọc mới'),(('YNM','invalid'),'lạc, yes/maybe/no'))
SAY=dict(FAULT_CURED='có lỗi ở cả ba tập, xáo nhãn chữa được',FAULT_NOT_CURED='có lỗi ở cả ba tập, xáo nhãn chưa chữa đủ theo luật',NO_FAULT='không thấy lỗi',UNCLEAR='chưa rõ',ONE_SET='mới có một tập',UNREADABLE='bản gốc trả lời quá kém để xét',
    LOST_AND_KEPT='cách thường làm bỏ mất D, xáo nhãn lấy lại D',LOST_NOT_KEPT='cách thường làm bỏ mất D, xáo nhãn chưa đạt đủ điều kiện',NOT_LOST='không bỏ mất D',LOST='bỏ mất D',ALL_HOLD='đạt đủ bốn điều',NOT_ALL='thiếu',NOT_RUN='không chạy',NO_HARM='xáo nhãn không làm kém đi',HARM='xáo nhãn làm kém đi')
PART=dict(no_wrong_letters='còn viết nhầm chữ',no_other_words='còn trả lời lạc',more_right='số câu đúng chưa hơn ở cả ba tập',plain_kept='với chữ quen kém đi quá 3 điểm',chosen_again='D bị chọn quá ít hoặc quá nhiều',right_again='câu có đáp án D chưa đúng hơn rõ',no_harm='tổng số câu đúng giảm quá 3 điểm',clean_symbols='còn trả lời lạc',d_in_place='D vẫn lệch quá 8 điểm',reads_better='đọc hiểu chưa hơn rõ bản xáo câu cặp',nli_kept='câu cặp kém đi quá 3 điểm')
one=lambda x,n=1:f"{np.mean(x):.{n}f}"+(' ('+'; '.join(f'{v:.0f}' for v in x)+')' if len(x)>1 else '')

def said(r):return f"{r['verdict']}, {SAY[r['verdict']]}"+(': '+', '.join(PART[k] for k,v in r['parts'].items() if not v) if r['verdict'] in ('FAULT_NOT_CURED','LOST_NOT_KEPT','NOT_ALL') else '')

def text(t,d):
    out=['Llama-SEA-LION-v3-8B-IT, AutoRound 0.17.0, công thức khuyên dùng, 2 bit. Đơn vị %, trong ngoặc là từng tập câu mẫu. JA = JointAcc.',f"{'':24}"+''.join(f'{n:21}' for _,n in COLS).rstrip(),f"{'bản gốc':24}"+''.join(f"{t['BF16'][k][n]:<21.1f}" for (k,n),_ in COLS).rstrip()]
    out+=[f'{name:24}'+''.join(f'{one(pick(t,arm,k,n)):21}' for (k,n),_ in COLS).rstrip() for arm,name in WHAT.items() if sets(t,arm)]
    p=d['perplexity'];out+=['','Độ rối trên văn bản web (perplexity, thấp là tốt), Anh / Việt: '+'; '.join([f"bản gốc {p['BF16']['en']:.2f} / {p['BF16']['vi']:.2f}"]+[f"{WHAT[k]} {p[k]['en']['value']:.2f} / {p[k]['vi']['value']:.2f}" for k in WHAT if k in p]),'']
    if 'pairs' in d:
        drift=', '.join(f"{100*(math.exp(x['value'])-1):+.1f}% ({l})" for l,x in d['plain_text']['loss_change'].items())
        out+=['Luật 1, câu cặp dùng X/Y/Z và 1/2/3: '+said(d['pairs']),'Luật 2, đọc hiểu dùng W/X/Y/Z và 1/2/3/4: '+said(d['reading']),'Luật 3, đáp án D: '+said(d['fourth']),'Luật 4, trộn hai bài và xáo nhãn: '+said(d['mixed'])+(f"; đọc hiểu {d['mixed']['reading_gain']['value']:+.1f}, câu cặp {d['mixed']['nli_gain']['value']:+.1f} so với chỉ xáo câu cặp" if 'reading_gain' in d['mixed'] else ''),'Luật 5, văn bản web: '+said(d['plain_text'])+'; đổi '+drift]
    say=dict(readable='bản gốc trả lời được',fault='tập đầu có lỗi',holds='ba tập đều có lỗi và xáo nhãn bớt được')
    return '\n'.join(out+['Điều kiện: '+', '.join(f"{say[k]}: {'có' if v else 'không'}" for k,v in d['flags'].items())])+'\n'

def report(folder):
    found=flags(folder);t,metas,left=collect(folder,plan(found));d=analyze(t,found,left);d['scope']=f"{len(fresh())} Belebele questions, scored before on other models in W2N; NLI: opened V6 dev, the 200 premises of W2G, W2J, W2L, W2N, W2P and W2Q; plain text: {C['text']['blocks']} C4 blocks per language"
    dst=folder/'tables';who=lambda k:dict(zip(('calibration','seed'),k if isinstance(k,tuple) else ('BF16','')))
    write_rows(dst/'four.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in FOUR])
    write_rows(dst/'nli.csv',[dict(who(k),symbols=b,**{n:round(v,4) for n,v in x[b].items()}) for k,x in t.items() for b in ('ABC',*NEW,'YNM')])
    write_rows(dst/'text.csv',[dict(who(k),language=l,loss=round(v,6),perplexity=round(math.exp(v),4)) for k,x in t.items() for l,v in x['text'].items()])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)] or [dict(who('BF16'),factor='',layer='',left='',size='')])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','packed_sha','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(t,d)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
