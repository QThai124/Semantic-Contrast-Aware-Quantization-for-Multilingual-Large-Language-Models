"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Wrong letter: the token that wins over the whole vocabulary is a letter A-W although the question offers only X/Y/Z or 1/2/3.
A. Do the usual remedies stop it (more questions, a stronger pull towards the original weights, half plain text)? How few varied questions are enough?
B. Is a constant calibration set bad because it is constant, or because it is the usual one? One unusual label code against the usual code 012.
C. Does the teacher's method (ACBQ-R) have the same fault and the same cure?
D. What does the uncompressed model write when it cannot see which letters are offered?
E. When only the letters of a question change, how much of the change inside the uncompressed model is left after compression? No label is needed for this."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,FACTORS,PUBLIC,SEEDS,NEW,CODES,family,plan,part_of,job,views,truth,sizes,probe_sizes,used_models,references,reference,old_name,check_lock,read_job,w2g_input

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

def collect(folder,uid):
    spec=load(folder/'inputs/formats.json');t={};metas={};left={}
    for f in used_models():
        ref=reference('bf16-'+f);t[f]=table(ref,spec[family(f)],ref)
        for name in references():
            if name.startswith(f+'-'):_,s,_,rest=name.split('-',3);t[f,int(s),'LoaQ-R',name.rsplit('-',1)[1]]=table(reference(name),spec[family(f)],ref)
        for key in plan():
            if key[0]==f:metas[job(*key)],x=read_job(folder,job(*key),uid,sizes(),True);t[key]=table(x,spec[family(f)],ref);left[key]={k:x['why|'+k] for k in FACTORS}
    probes={}
    for f in used_models():
        metas['probe-'+f],x=read_job(folder,'probe-'+f,uid,probe_sizes());probes[f]=blurred(x,spec[family(f)],reference('bf16-'+f))
    return t,metas,probes,left

def ranks(x):
    x=np.asarray(x,float);return np.array([(np.sum(x<v)+np.sum(x<=v)-1)/2 for v in x])

def survival(t,left):
    """Share of a change that is left at the answer position after the final norm, and how it goes with wrong letters over all runs."""
    end={k:{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for k,x in left.items()};out=dict(runs={job(*k):x for k,x in end.items()},rank_correlation={})
    for name,keys in (*((f,[k for k in end if k[0]==f]) for f in used_models()),('all',list(end))):
        if len(keys)>4:
            a,b=ranks([np.mean([end[k][n] for n in ('letters','digits')]) for k in keys]),ranks([new(t[k],'wrong') for k in keys])
            if a.std() and b.std():out['rank_correlation'][name]=dict(value=float(np.corrcoef(a,b)[0,1]),runs=len(keys))
    r=[out['rank_correlation'].get(f,{}).get('value',0.) for f in PUBLIC];out['forecast']='GOOD' if max(r)<=R['forecast_rank_at_most'] else 'WEAK'
    return out

def letter(top,spec):
    """Which letter A-W a token is, in either spelling. -1 for every other token."""
    out=np.full(top.shape,-1)
    for p,pair in enumerate(spec['letters']):out[np.isin(top,pair)]=p
    return out

def blurred(x,spec,ref):
    """What BF16 writes when it cannot see which letters are offered. same: share of calibration questions that keep their answer letter when the letters are hidden."""
    said,kept,right=[],[],[]
    for code in CODES:
        v=f'nli-XYZ-{code}';w=letter(x[f'blur|{v}-top'],spec);at=spots(code);abc=(w>=0)&(w<3)
        said.append(abc);kept.append((w==at[ref[v][...,:3].argmax(-1)])[abc]);right.append((w==at[truth(v)][:,None]).all(1))
    mean=lambda q:float(100*np.concatenate([v.ravel() for v in q]).mean()) if sum(v.size for v in q) else None
    same=lambda k:float(100*((letter(x[f'clear|{k}-top'],spec)==letter(x[f'blur|{k}-top'],spec))&(letter(x[f'clear|{k}-top'],spec)>=0)).mean())
    return dict(writes_ABC=mean(said),same_place=mean(kept),joint_by_place=mean(right),same={k:same(k) for k in C['probe_kinds']})

def pick(t,f,a,k,name,seeds=SEEDS):
    g=(lambda r:r['ABC'][name[4:]]) if name.startswith('ABC-') else (lambda r:new(r,name))
    return [g(t[f,s,a,k]) for s in seeds]

def judged(t,f):return new(t[f],'free')>=R['gate_joint_at_least'],t[f]['ABC']['free']>=R['gate_joint_at_least']

def remedy(t,f,k,seeds):
    """One change of the calibration against plain A/B/C and against random letters. All with LoaQ-R."""
    row={n:spread(pick(t,f,'LoaQ-R',k,m,seeds)) for n,m in (('wrong','wrong'),('invalid','invalid'),('free','free'),('forced','forced'),('ABC','ABC-free'))}
    base={n:float(np.mean(pick(t,f,'LoaQ-R','CYC',m,seeds))) for n,m in (('wrong','wrong'),('ABC','ABC-free'))};best=float(np.mean(pick(t,f,'LoaQ-R','MULTI','free',seeds)))
    if base['wrong']<R['affected_at_least']:return dict(row,verdict='NOT_SEEN')
    many,abc=judged(t,f);w=row['wrong']['value']
    ok=w<=R['cured_at_most'] and row['invalid']['value']<=new(t[f],'invalid')+R['cured_at_most'] and (not many or row['free']['value']>=best-R['margin']) and (not abc or row['ABC']['value']>=base['ABC']-R['margin'])
    return dict(row,verdict='CURED' if ok else 'PARTLY' if w<=R['half']*base['wrong'] else 'NO')

def codes(t,f,seeds):
    """Mean of the six label codes with A/B/C. CONSTANT predicts that code 210 is as bad as code 012, HABIT that it is as good as three codes."""
    x={k:spread(pick(t,f,'LoaQ-R',k,'ABC-free',seeds)) for k in ('K012','K210','CYC')};d=spread(np.subtract(x['K210']['each'],x['K012']['each']))
    if not judged(t,f)[1]:v='UNREADABLE'
    else:v='HABIT' if d['value']>=R['margin'] and min(d['each'])>0 and x['K210']['value']>=x['CYC']['value']-R['margin'] else 'CONSTANT' if d['value']<R['margin'] and x['K210']['value']<x['CYC']['value']-R['margin'] else 'UNCLEAR'
    return dict(verdict=v,**x,gain=d,BF16=t[f]['ABC']['free'],wrong={k:spread(pick(t,f,'LoaQ-R',k,'wrong',seeds)) for k in ('K012','K210')},
        usual={k:spread(pick(t,f,'LoaQ-R',k,'ABC-usual',seeds)) for k in ('K012','K210','CYC')},others={k:spread(pick(t,f,'LoaQ-R',k,'ABC-others',seeds)) for k in ('K012','K210','CYC')})

def method(t,f,a,seeds):
    """The W2G rule for one method: wrong letters after A/B/C, and whether random letters stop them."""
    w,u,free,many,inv,abc0,abc1=(pick(t,f,a,k,n,seeds) for k,n in (('CYC','wrong'),('MULTI','wrong'),('CYC','free'),('MULTI','free'),('MULTI','invalid'),('CYC','ABC-free'),('MULTI','ABC-free')))
    v='NOT_SEEN' if np.mean(w)<R['affected_at_least'] else 'AFFECTED' if all(p>q for p,q in zip(w,u)) else 'UNCLEAR';jn,ja=judged(t,f)
    cured=np.mean(u)<=R['cured_at_most'] and np.mean(inv)<=new(t[f],'invalid')+R['cured_at_most'] and (not jn or min(np.subtract(many,free))>0) and (not ja or np.mean(abc1)>=np.mean(abc0)-R['margin'])
    return dict(verdict=v,cured=bool(cured),wrong_CYC=spread(w),wrong_MULTI=spread(u),invalid_MULTI=spread(inv),free_CYC=spread(free),free_MULTI=spread(many),free_BF16=new(t[f],'free'),ABC_CYC=spread(abc0),ABC_MULTI=spread(abc1))

def analyze(t,probes,left):
    P=C['parts'];d={}
    if 'remedies' in P:
        p=P['remedies'];d['remedies']={f:{k:remedy(t,f,k,p['seeds']) for k in ('CYC',*p['kinds'],*(('KPR',) if f in PUBLIC else ()),'MULTI')} for f in p['models']}
        usual=p['usual'];hit=[f for f in p['models'] if d['remedies'][f]['CYC']['verdict']!='NOT_SEEN']
        cures=lambda k:bool(hit) and all(d['remedies'][f][k]['verdict']=='CURED' for f in hit)
        d['idea']='NOT_SEEN' if not hit else 'NOT_CURED' if not cures('MULTI') else 'EQUAL' if any(cures(k) for k in usual) else 'BEST' if not any(d['remedies'][f][k]['verdict']=='CURED' for f in hit for k in usual) else 'MOSTLY'
        d['enough']={f:next((k for k in p['dose'] if d['remedies'][f][k]['verdict']=='CURED'),None) for f in hit}
    if 'codes' in P:p=P['codes'];d['codes']={f:codes(t,f,p['seeds']) for f in p['models']}
    d['methods']={f'{f} {a}':method(t,f,a,p['seeds']) for p in P.values() if p.get('rule')=='method' for f in p['models'] for a in p['methods']}
    if 'graded' in P:p=P['graded'];d['graded']={f:{k:dict(all=spread(pick(t,f,'LoaQ-R',k,'ABC-free',p['seeds']))) for k in p['kinds']} for f in p['models']}
    d['blurred']=probes;d['survival']=survival(t,left)
    d['BF16']={f:{**{n:new(t[f],n) for n in ('wrong','invalid','free','forced')},'ABC':t[f]['ABC']['free']} for f in used_models()}
    return d

NAME=dict(pubqwen='Qwen công khai',pubmistral='Mistral công khai',mistral='Mistral của nhóm',qwen='Qwen của nhóm')
WHAT=dict(CYC='câu hỏi A/B/C (như thường)',X3='gấp ba số câu hỏi A/B/C',DAMP10='A/B/C, giữ gần trọng số gốc ×10',DAMP100='A/B/C, giữ gần trọng số gốc ×100',TEXT='nửa câu hỏi A/B/C, nửa văn bản thường',
    TWO='hai bộ chữ thay phiên, A/B/C và K/P/R',MIX4='đổi chữ ở 4/128 tiền đề (3%)',MIX16='đổi chữ ở 16/128 tiền đề (12,5%)',KPR='chữ cố định K/P/R',MULTI='đổi chữ ở mọi câu')
SAY=dict(BEST='đổi chữ chữa được, các cách thông thường thì không',MOSTLY='đổi chữ chữa được, có cách thông thường chỉ chữa được ở một phần mô hình',EQUAL='có cách thông thường chữa được như đổi chữ',NOT_CURED='đổi chữ chưa chữa được ở mọi mô hình',NOT_SEEN='không thấy lỗi')

def text(d,metas):
    one=lambda r:f"{r['value']:.1f} ("+', '.join(f'{x:.1f}' for x in r['each'])+')'
    out=['Viết nhầm chữ: token mô hình tự chọn là một chữ A–W dù câu hỏi chỉ có X/Y/Z hoặc 1/2/3. Đơn vị %, 2 bit, mỗi số trong ngoặc là một tập hiệu chuẩn.',
        'JointAcc: mô hình tự viết đúng ở cả tiếng Anh và tiếng Việt. Câu hỏi kiểm của W2G.','','Bản chưa nén (BF16):']
    for f,x in d['BF16'].items():out.append(f"  {NAME[f]:20}viết nhầm {x['wrong']:.1f}, JointAcc ký hiệu mới {x['free']:.1f}, JointAcc A/B/C {x['ABC']:.1f}")
    if 'remedies' in d:
        out+=['','A. Các cách sửa, LoaQ-R:']
        for f,x in d['remedies'].items():
            out.append('  '+NAME[f])
            for k,r in x.items():out.append(f"    {WHAT[k]:42}{r['verdict']:9} viết nhầm {one(r['wrong']):20} JointAcc ký hiệu mới {one(r['free']):20} A/B/C {one(r['ABC'])}")
        out+=[f"  Kết luận theo luật: {d['idea']}: {SAY[d['idea']]}. Liều nhỏ nhất đủ chữa: "+', '.join(f'{NAME[f]} {k}' for f,k in d['enough'].items())]
    if 'codes' in d:
        out+=['','B. Hiệu chuẩn một mã nhãn duy nhất, JointAcc trung bình sáu mã với A/B/C, LoaQ-R:']
        for f,x in d['codes'].items():out.append(f"  {NAME[f]:20}{x['verdict']:11}mã quen 012 {one(x['K012'])} | mã lạ 210 {one(x['K210'])} | ba mã {one(x['CYC'])} | BF16 {x['BF16']:.1f} | viết nhầm chữ 012 {x['wrong']['K012']['value']:.1f}, 210 {x['wrong']['K210']['value']:.1f}")
    if 'graded' in d:
        out+=['','   Từng mã khi hiệu chuẩn chỉ một mã (thăm dò):']
        for f,x in d['graded'].items():out.append(f"  {NAME[f]:20}"+' | '.join(f"{k[1:]} {one(r['all'])}" for k,r in x.items()))
    if d['methods']:
        out+=['','C. Phương pháp khác (ACBQ-R là bản nhóm viết lại theo bài của thầy):']
        for k,x in d['methods'].items():out.append(f"  {NAME[k.split()[0]]+' '+k.split()[1]:28}{x['verdict']:10}{'CHỮA ĐƯỢC' if x['cured'] else 'CHƯA CHỮA ĐƯỢC'}: viết nhầm {one(x['wrong_CYC'])} → {one(x['wrong_MULTI'])}, JointAcc ký hiệu mới {one(x['free_CYC'])} → {one(x['free_MULTI'])} (BF16 {x['free_BF16']:.1f}), A/B/C {one(x['ABC_CYC'])} → {one(x['ABC_MULTI'])}")
    out+=['','D. Bản chưa nén khi bị che mất chữ nào được dùng (thăm dò):']
    for f,x in d['blurred'].items():out.append(f"  {NAME[f]:20}viết A/B/C {x['writes_ABC']:.1f}"+(f", đúng vị trí vốn chọn {x['same_place']:.0f}" if x['same_place'] is not None else '')+'; câu hiệu chuẩn mà che chữ đi vẫn trả lời y như cũ: '+', '.join(f'{k} {v:.1f}' for k,v in x['same'].items()))
    out+=['','E. Chỉ đổi một thứ trong câu hỏi: phần thay đổi của bản gốc còn lại sau khi nén, ở vị trí trả lời (%):']
    for k in plan():
        x=d['survival']['runs'][job(*k)];out.append(f"  {NAME[k[0]]:20}{k[1]} {k[2]:9}{k[3]:9}"+' | '.join(f"{w} {100*x[n]:5.0f}" for n,w in (('letters','đổi chữ'),('digits','đổi sang số'),('code','đổi mã nhãn'),('content','đổi nội dung'))))
    out+=['  Tương quan hạng giữa phần còn lại khi đổi ký hiệu và tỷ lệ viết nhầm: '+', '.join(f"{NAME.get(f,'mọi lượt')} {x['value']:+.2f} ({x['runs']} lượt)" for f,x in d['survival']['rank_correlation'].items())+f". Theo luật: {d['survival']['forecast']}"]
    again={k:m for k,m in metas.items() if 'exact' in m}
    out+=['',f"Lặp lại {len(again)} lượt W2G: {sum(m['exact'] for m in again.values())} lượt trùng từng bit, thấp nhất {100*min([1.,*(m['agreement'] for m in again.values())]):.2f}% đáp án trùng"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder);t,metas,probes,left=collect(folder,uid);d=analyze(t,probes,left);d['scope']='opened V6 dev, the 200 premises of W2G'
    dst=folder/'tables';rows=[]
    for k,x in t.items():
        m=dict(zip(('model','seed','method','calibration'),k if isinstance(k,tuple) else (k,'','BF16','')),source='W2I' if k in plan() else 'W2G',part=part_of(k) if k in plan() else '')
        rows+=[dict(m,symbols=b,**{n:round(r[n],4) if isinstance(r.get(n),float) else r.get(n,'') for n in ('wrong','free','forced','invalid','margin','abc','n_own','n_kept','usual','others')}) for b,r in x.items()]
    write_rows(dst/'runs.csv',rows)
    write_rows(dst/'why.csv',[dict(zip(('model','seed','method','calibration'),k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],4) if x in m else '' for x in ('quant_s','seconds','peak_mib','effective_bpw','tokens','damping','bits','exact','agreement')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
