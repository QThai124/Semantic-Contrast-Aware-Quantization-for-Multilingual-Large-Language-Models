"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json. The runs with K012, CYC and MULTI are those of W2J, read from old/.

Rule 1. WIDE (the kind of symbol changes too): is the cure complete now? Same rule as W2J, with WIDE in the place of MULTI.
Rule 2. Do the words yes, maybe, no work after WIDE?
Rule 3. Plain text (TEXT), the kind of data the tool uses by default, against WIDE.
Rule 4. The recipe that the tool recommends for 2 bits (@best): does usual practice (K012) still fail, does WIDE cure it, and is WIDE more accurate than with the default recipe?
Stop rule. After the first stage (one calibration set): go on, or end here."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,FACTORS,MODELS,SEEDS,KINDS,BEFORE,NEW,CODES,family,plan,first_stage,seeds_of,before,job,names,views,truth,check_lock,read_job,old_answers

TABLES=('decision.json','runs.csv','words.csv','why.csv','cost.csv','summary.txt')
FIRST=('first.json','first.txt')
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

def measure(z,top,view,spec):
    """Percentages for one view of one run, as in W2G and W2J. wrong: a letter A-W that was not offered. invalid: anything that was not offered."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);at=spots(code);joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),wrong=float(100*(np.isin(top,np.array(spec['letters']))&~np.isin(top,lab)).mean()),invalid=float(100*(~np.isin(top,lab)).mean()))

def table(x,spec):
    """symbols -> averages over codes. On A/B/C also the usual code 012 alone and the other five."""
    got={v:measure(x[v],x[v+'-top'],v,spec) for v in views()};out={}
    for k in ('ABC',*NEW,'YNM'):
        rr=[r for v,r in got.items() if v.split('-')[1]==k];out[k]={n:float(np.mean([r[n] for r in rr])) for n in rr[0]}
    out['ABC'].update(usual=got['nli-ABC-012']['free'],others=float(np.mean([got[f'nli-ABC-{c}']['free'] for c in CODES if c!='012'])))
    return out

def said(x,spec,w):
    """What was written instead of yes, maybe or no, in percent of the answers. joint_any_case: right in both languages when Yes counts as yes."""
    top=x['nli-YNM-012-top'];y=truth('nli-YNM-012');pct=lambda ok:float(100*ok.mean());flat=lambda q:[i for r in q for i in r]
    exact=np.isin(top,spec['YNM']['labels']);capital=np.isin(top,flat(w['capital']))&~exact;letter=np.isin(top,np.array(spec['letters']))&~exact;the=np.isin(top,w['the'])
    right=np.stack([np.isin(top[i],[*w['exact'][c],*w['capital'][c],spec['YNM']['labels'][c]]) for i,c in enumerate(y)])
    return dict(exact=pct(exact),capital=pct(capital),letter=pct(letter),the=pct(the),other=pct(~(exact|capital|letter|the)),joint_any_case=float(100*right.all(1).mean()))

def new(t,name):return float(np.mean([t[k][name] for k in NEW]))

def collect(folder,uid,spec,w,runs=None):
    """Tables per run: a model name is the uncompressed model, (model, seed, kind) a compressed one."""
    t={};metas={};left={};talk={}
    for f in MODELS:
        s=spec[family(f)];q=w[family(f)];metas['bf16-'+f],x=read_job(folder,'bf16-'+f,uid);t[f]=table(x,s);talk[f]=said(x,s,q)
        for key in before():
            if key[0]==f:x=old_answers(job(*key));t[key]=table(x,s);talk[key]=said(x,s,q)
        for key in runs or plan():
            if key[0]==f:metas[job(*key)],x=read_job(folder,job(*key),uid);t[key]=table(x,s);talk[key]=said(x,s,q);left[key]={k:x['why|'+k] for k in FACTORS}
    return t,talk,metas,left

def pick(t,f,k,name,seeds=None):
    """One number per calibration set. ABC-… and YNM-…: on those questions. Otherwise averaged over X/Y/Z and 1/2/3."""
    g=(lambda r:r[name[:3]][name[4:]]) if name[3:4]=='-' else (lambda r:new(r,name))
    return [g(t[f,s,k]) for s in seeds or seeds_of(f,k)]

def judged(t,f):return new(t[f],'free')>=R['gate_joint_at_least'],t[f]['ABC']['free']>=R['gate_joint_at_least']

def cure(t,f,k,base='CYC'):
    """The rule of W2J for one kind of calibration against CYC. With the recommended recipe the comparison is usual practice in that recipe."""
    u,inv,free,many,abc0,abc1=(pick(t,f,a,n) for a,n in ((k,'wrong'),(k,'invalid'),(base,'free'),(k,'free'),(base,'ABC-free'),(k,'ABC-free')));jn,ja=judged(t,f)
    parts=dict(no_wrong_letters=np.mean(u)<=R['cured_at_most'],no_other_words=np.mean(inv)<=new(t[f],'invalid')+R['cured_at_most'],more_right=not jn or min(np.subtract(many,free))>0,ABC_kept=not ja or np.mean(abc1)>=np.mean(abc0)-R['margin'])
    return dict(cured=bool(all(parts.values())),parts={n:bool(v) for n,v in parts.items()},wrong=spread(u),invalid=spread(inv),free=spread(many),forced=spread(pick(t,f,k,'forced')),ABC=spread(abc1),
        **{'invalid_'+n:spread([t[f,s,k][n]['invalid'] for s in seeds_of(f,k)]) for n in NEW})

def words_rule(t,talk,f):
    """Judged only if the uncompressed model itself writes the offered words."""
    a=t[f]['YNM'];inv,free,old=pick(t,f,'WIDE','YNM-invalid'),pick(t,f,'WIDE','YNM-free'),pick(t,f,'CYC','YNM-free')
    v='UNREADABLE' if a['invalid']>R['words_gate_invalid_at_most'] else 'WORKS' if np.mean(inv)<=a['invalid']+R['cured_at_most'] and min(np.subtract(free,old))>0 else 'LESS' if max(np.subtract(inv,pick(t,f,'MULTI','YNM-invalid')))<0 else 'NO'
    return dict(verdict=v,BF16=dict(invalid=a['invalid'],free=a['free'],**talk[f]),**{k:dict(invalid=spread(pick(t,f,k,'YNM-invalid')),free=spread(pick(t,f,k,'YNM-free')),forced=spread(pick(t,f,k,'YNM-forced')),**{n:spread([talk[f,s,k][n] for s in SEEDS]) for n in talk[f]}) for k in (*BEFORE,'WIDE')})

def text_rule(t,f):
    """WIDE minus TEXT in right answers written freely. Separately on A/B/C questions and on the new symbols."""
    out={}
    for n,ok in zip(('free','ABC-free'),judged(t,f)):
        a,b=pick(t,f,'WIDE',n),pick(t,f,'TEXT',n);d=np.subtract(a,b);m=float(d.mean())
        out['new' if n=='free' else 'ABC']=dict(verdict='UNREADABLE' if not ok else 'SHUFFLED_BETTER' if m>=R['margin'] and min(d)>0 else 'TEXT_BETTER' if m<=-R['margin'] and max(d)<0 else 'ALIKE' if abs(m)<R['margin'] else 'UNCLEAR',gain=spread(d),WIDE=spread(a),TEXT=spread(b),TEXT_forced=spread(pick(t,f,'TEXT',n.replace('free','forced'))),TEXT_invalid=spread(pick(t,f,'TEXT',n.replace('free','invalid'))),TEXT_wrong=spread(pick(t,f,'TEXT',n.replace('free','wrong'))))
    return out

def best_rule(t,f):
    """The recommended recipe. No verdict on a model with fewer than three sets."""
    a,b=(pick(t,f,k,'invalid') for k in ('K012@best','WIDE@best'));d=np.subtract(a,b);x=cure(t,f,'WIDE@best','K012@best');seen=bool(min(d)>=R['fault_at_least'])
    v='FAULT_CURED' if seen and x['cured'] else 'FAULT_NOT_CURED' if seen else 'NO_FAULT' if np.mean(a)<=new(t[f],'invalid')+R['cured_at_most'] else 'UNCLEAR'
    out=dict(verdict=v if len(a)==len(SEEDS) else 'ONE_SET',WIDE=x,K012={n:spread(pick(t,f,'K012@best',m)) for n,m in dict(wrong='wrong',invalid='invalid',free='free',ABC='ABC-free').items()},over_default={})
    for n in ('free','ABC-free'):
        s=seeds_of(f,'WIDE@best');g=np.subtract(pick(t,f,'WIDE@best',n),pick(t,f,'WIDE',n,s));m=float(g.mean())
        out['over_default']['new' if n=='free' else 'ABC']=dict(gain=spread(g),verdict='ONE_SET' if len(s)<len(SEEDS) else 'BETTER' if m>=R['margin'] and min(g)>0 else 'WORSE' if m<=-R['margin'] and max(g)<0 else 'ALIKE' if abs(m)<R['margin'] else 'UNCLEAR')
    return out

def stop_rule(t,talk):
    """The first calibration set against W2J's shuffled capital letters on the same set. Go on only if every part holds."""
    s=SEEDS[:1];r=C['stop'];q='pubqwen';x=lambda f,k,n:pick(t,f,k,n,s)[0]
    clean=lambda f,k:x(f,k,'wrong')<=R['cured_at_most'] and x(f,k,'invalid')<=x(f,'MULTI','invalid')+r['invalid_over_multi_at_most'];kept=lambda k:all(x(q,k,n)>=x(q,'MULTI',n)-r['lose_at_most'] for n in ('free','ABC-free'))
    parts=dict(clean=all(clean(f,'WIDE') for f in MODELS),accuracy_kept=kept('WIDE'),best_fault=x(q,'K012@best','invalid')-x(q,'WIDE@best','invalid')>=R['fault_at_least'],best_clean=clean(q,'WIDE@best'),best_accuracy_kept=kept('WIDE@best'))
    seen={f:{k:{**{n:x(f,k,n) for n in ('wrong','invalid','free','ABC-free')},'words_exact':talk[f,s[0],k]['exact']} for k in (*BEFORE,*KINDS) if (f,s[0],k) in t} for f in MODELS}
    return dict(go=bool(all(parts.values())),parts={k:bool(v) for k,v in parts.items()},set=s[0],seen=seen)

def analyze(t,talk,left):
    d=dict(cure={f:{k:cure(t,f,k) for k in ('MULTI','WIDE')} for f in MODELS},words={f:words_rule(t,talk,f) for f in MODELS},text={f:text_rule(t,f) for f in MODELS if seeds_of(f,'TEXT')},best={f:best_rule(t,f) for f in MODELS if seeds_of(f,'WIDE@best')})
    d['CYC']={f:{n:spread(pick(t,f,'CYC',m)) for n,m in dict(wrong='wrong',invalid='invalid',free='free',ABC='ABC-free').items()} for f in MODELS}
    n=sum(d['cure'][f]['WIDE']['cured'] for f in MODELS);d['tool']='CURED' if n==len(MODELS) else 'PARTLY' if n else 'NOT_CURED'
    d['BF16']={f:{**{n:new(t[f],n) for n in ('wrong','invalid','free','forced')},'ABC':t[f]['ABC']['free']} for f in MODELS}
    d['survival']={job(*k):{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for k,x in left.items()}
    return d

NAME=dict(pubqwen='Qwen công khai',pubmistral='Mistral công khai')
WHAT=dict(BF16='chưa nén',K012='A/B/C, một thứ tự nghĩa',CYC='A/B/C, ba thứ tự nghĩa',MULTI='xáo chữ in hoa',WIDE='xáo cả loại ký hiệu',TEXT='văn bản thường',**{'K012@best':'KHUYÊN DÙNG: một thứ tự','WIDE@best':'KHUYÊN DÙNG: xáo cả loại'})
SAY=dict(CURED='xáo cả loại ký hiệu chữa được cả hai mô hình',PARTLY='chữa được một mô hình',NOT_CURED='chưa chữa được mô hình nào theo luật')
PART=dict(no_wrong_letters='còn viết nhầm chữ',no_other_words='còn trả lời ngoài ký hiệu cho sẵn',more_right='chưa đúng nhiều hơn ở cả ba tập',ABC_kept='kém đi ở câu A/B/C')

def text(t,talk,d,metas):
    one=lambda x:f"{np.mean(x):5.1f} ("+'; '.join(f'{v:.1f}' for v in x)+')' if len(x)>1 else f'{x[0]:5.1f}'
    out=['Công cụ chính thức AutoRound 0.17.0, 2 bit. Dòng KHUYÊN DÙNG: công thức mà tài liệu của công cụ khuyên cho 2 bit (1000 bước, auto_round_v2); các dòng khác: công thức mặc định. Chỉ thay dữ liệu hiệu chuẩn. Đơn vị %, trong ngoặc là từng tập hiệu chuẩn.',
        'Lạc: câu trả lời không phải ký hiệu nào được cho. JointAcc: tự viết đúng ở cả tiếng Anh và tiếng Việt. Ba dòng A/B/C và "xáo chữ in hoa" là số đã có của W2J.']
    for f in MODELS:
        out+=['',NAME[f]+':',f"  {'':26}{'viết nhầm chữ':30}{'lạc, X/Y/Z':30}{'lạc, 1/2/3':30}{'JointAcc ký hiệu mới':30}{'JointAcc A/B/C':30}{'JointAcc yes/maybe/no'}"]
        for k in ('BF16',*BEFORE,*KINDS):
            keys=[f] if k=='BF16' else [(f,s,k) for s in seeds_of(f,k)]
            if keys:out.append(f'  {WHAT[k]:26}'+''.join(f'{one([g(t[q]) for q in keys]):30}' for g in (lambda r:new(r,'wrong'),lambda r:r['XYZ']['invalid'],lambda r:r['123']['invalid'],lambda r:new(r,'free'),lambda r:r['ABC']['free'],lambda r:r['YNM']['free'])).rstrip())
        out.append('  Hỏi bằng yes/maybe/no, mô hình viết gì (% số câu trả lời):')
        for k in ('BF16',*BEFORE,*KINDS):
            keys=[f] if k=='BF16' else [(f,s,k) for s in seeds_of(f,k)]
            if keys:
                x={n:np.mean([talk[q][n] for q in keys]) for n in talk[f]};out.append(f"  {WHAT[k]:26}đúng từ {x['exact']:.1f} | từ đó nhưng viết hoa {x['capital']:.1f} | một chữ cái {x['letter']:.1f} | The {x['the']:.1f} | khác {x['other']:.1f} | JointAcc nếu không phân biệt hoa thường {x['joint_any_case']:.1f}")
    out+=['','Luật 1, xáo cả loại ký hiệu có chữa xong không (luật của W2J):']
    for f in MODELS:x=d['cure'][f]['WIDE'];out.append(f"  {NAME[f]:20}{'CHỮA ĐƯỢC' if x['cured'] else 'CHƯA: '+', '.join(PART[n] for n,v in x['parts'].items() if not v)}")
    out+=[f"  Chung: {d['tool']}: {SAY[d['tool']]}",'','Luật 2, hỏi bằng từ yes/maybe/no sau khi xáo cả loại: '+', '.join(f"{NAME[f]} {x['verdict']}" for f,x in d['words'].items()),
        'Luật 3, xáo cả loại so với văn bản thường (JointAcc): '+', '.join(f"{NAME[f]}: ký hiệu mới {x['new']['verdict']} ({x['new']['gain']['value']:+.1f}), A/B/C {x['ABC']['verdict']} ({x['ABC']['gain']['value']:+.1f})" for f,x in d['text'].items()),
        'Luật 4, công thức được khuyên dùng cho 2 bit: '+', '.join(f"{NAME[f]} {x['verdict']} (lạc: một thứ tự {x['K012']['invalid']['value']:.1f}, xáo cả loại {x['WIDE']['invalid']['value']:.1f}; JointAcc của bản xáo so với công thức mặc định: ký hiệu mới {x['over_default']['new']['gain']['value']:+.1f} {x['over_default']['new']['verdict']}, A/B/C {x['over_default']['ABC']['gain']['value']:+.1f} {x['over_default']['ABC']['verdict']})" for f,x in d['best'].items())]
    out+=['','BF16 so với W2J: '+', '.join(k+(' trùng từng bit' if m['exact'] else f" {100*m['agreement']:.2f}% đáp án trùng") for k,m in metas.items() if 'exact' in m)]
    return '\n'.join(out)+'\n'

def tokens(folder):
    """Run lock, answer tokens (copied from W2G by prepare.py) and word tokens, all checked."""
    p=folder/'inputs/formats.json';w=folder/'inputs/words.json';uid=check_lock(folder)
    require(sha(p)==C['formats']['sha256'],'Changed answer tokens');require(sha(w)==load(folder/'inputs/receipt.json')['words.json'],'Changed word tokens')
    return uid,load(p),load(w)

STOP=dict(clean='xáo cả loại còn lạc nhiều hơn xáo chữ in hoa',accuracy_kept='xáo cả loại làm độ đúng giảm quá 3 điểm',best_fault='công thức khuyên dùng không còn lỗi khi hiệu chuẩn kiểu thường',best_clean='công thức khuyên dùng: xáo cả loại còn lạc',best_accuracy_kept='công thức khuyên dùng: độ đúng giảm quá 3 điểm')

def first(folder):
    """Applies the stop rule to the runs of the first stage."""
    t,talk,_,_=collect(folder,*tokens(folder),first_stage());d=stop_rule(t,talk);out=[f"Tập hiệu chuẩn đầu ({d['set']}), %. Ba dòng đầu của mỗi mô hình là số đã có của W2J."]
    for f,x in d['seen'].items():
        out+=['',NAME[f]+':']+[f"  {WHAT[k]:26}nhầm chữ {v['wrong']:.1f} | lạc {v['invalid']:.1f} | JointAcc ký hiệu mới {v['free']:.1f}, A/B/C {v['ABC-free']:.1f} | viết đúng yes/maybe/no {v['words_exact']:.1f}" for k,v in x.items()]
    out+=['','Điểm dừng: '+('ĐẠT, chạy tiếp các chặng sau' if d['go'] else 'DỪNG, vì '+'; '.join(STOP[k] for k,v in d['parts'].items() if not v))];s='\n'.join(out)+'\n'
    save(folder/'tables/first.json',d);atomic(folder/'tables/first.txt',lambda p:p.write_bytes(s.encode('utf8')));log(s)
    return d

def report(folder):
    uid,spec,w=tokens(folder);t,talk,metas,left=collect(folder,uid,spec,w);d=analyze(t,talk,left);d['scope']='opened V6 dev, the 200 premises of W2G and W2J'
    dst=folder/'tables';who=lambda k:dict(zip(('model','seed','calibration'),k if isinstance(k,tuple) else (k,'','BF16')))
    write_rows(dst/'runs.csv',[dict(who(k),symbols=b,**{n:round(r[n],4) if n in r else '' for n in ('wrong','invalid','free','forced','usual','others')}) for k,x in t.items() for b,r in x.items()])
    write_rows(dst/'words.csv',[dict(who(k),**{n:round(v,4) for n,v in x.items()}) for k,x in talk.items()])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],5) if isinstance(m.get(x),float) else m.get(x,'') for x in ('quant_s','seconds','peak_mib','tool_peak_mib','tokens','levels','iters','batch','samples','padded','lr','minmax_lr','seed','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(t,talk,d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
