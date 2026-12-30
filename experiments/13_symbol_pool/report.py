"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Stray answer: what the model writes by itself does not begin with an offered symbol. Wrong letter: the stray token is a capital letter.
Rule 1: with the old pool A-V or A-W the model strays on X/Y/Z or W/X/Y/Z. Does that stop when these letters are in the pool?
Rule 2: is each side task cured now, compared with calibration on fixed letters? Same conditions as in W2G and W2H.
Stop rule: after Mistral's first set of each task, a task goes on only if the strays on these letters fell to half or less."""
import csv,io
import numpy as np
from common import save,atomic,log,load
from design import C,MODELS,TASKS,BEFORE,AZ,family,plan,runs,first_stage,job,views,place,reference,check_lock,read_job

TABLES=('decision.json','runs.csv','cost.csv','summary.txt')
FIRST=('first.json','first.txt')
R=C['rules']
T95={2:4.303}      # two-sided 5% point of Student's t, three calibration sets
X=C['tasks']

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def interval(x):
    """Mean over the calibration sets with a 95% t interval."""
    x=np.asarray(x,float);half=T95[len(x)-1]*x.std(ddof=1)/len(x)**.5
    return dict(value=float(x.mean()),each=[round(float(v),4) for v in x],low95=float(x.mean()-half),high95=float(x.mean()+half))

def measure(x,view,spec):
    """Percentages for one view of one run. free: the model's own answers are right in EN and VI. forced: the same when it may only choose among the offered symbols.
    start: strays counted from the very first token. None for runs of W2G and W2H, which had written Mistral's space before a digit for it."""
    task,k,_=view.split('-');s=spec[task][k];lab=np.array(s['labels']);top=x[view+'-top'];p=place(view);pct=lambda a:float(100*a.mean());stray=~np.isin(top,lab)
    first=x.get(view+'-first') if s['lead'] else top;start=None if first is None else pct(stray|(first!=s['lead'][0])) if s['lead'] else pct(stray)
    return dict(free=pct((top==lab[p]).all(1)),forced=pct((x[view][...,:len(lab)].argmax(-1)==(0 if task=='mc' else p)).all(1)),right=pct(top==lab[p]),stray=pct(stray),wrong=pct(stray&np.isin(top,np.array(spec['pool']))),stray_EN=pct(stray[:,0]),stray_VI=pct(stray[:,1]),start=start)

def table(x,task,spec):
    """symbols -> averages over the views."""
    got={}
    for v in views(task):got.setdefault(v.split('-')[1],[]).append(measure(x,v,spec))
    return {k:{n:None if rr[0][n] is None else float(np.mean([r[n] for r in rr])) for n in rr[0]} for k,rr in got.items()}

def collect(folder,uid,keys):
    """(model, task) for the uncompressed models and (model, task, set, calibration) for the rest, stored runs included."""
    spec=load(folder/'inputs/formats.json');metas={};t={}
    for f in MODELS:
        metas['bf16-'+f],x=read_job(folder,'bf16-'+f,uid)
        for k in TASKS:t[f,k]=table(x,k,spec[family(f)])
    for f,s,k,c in keys:
        metas[job(f,s,k,c)],x=read_job(folder,job(f,s,k,c),uid)
        if c==AZ:t[f,k,s,c]=table(x,k,spec[family(f)])      # the two repeats only prove that the stored runs come back
    for f in MODELS:
        for k in TASKS:
            for s in X[k]['sets']:
                for c in BEFORE:t[f,k,s,c]=table(reference(f,k,s,c),k,spec[family(f)])
    return t,metas

def stop(t):
    """The two runs of the first stage against the stored runs of the same set."""
    out={}
    for f,s,k,c in first_stage():
        q=X[k]['outside'];old,new=(t[f,k,s,x][q]['stray'] for x in ('MULTI',c));out[k]=dict(model=f,set=s,letters=q,old=old,new=new,go=new<=R['stop_share']*old)
    return out

def pool_rule(b,old,new,q):
    """Letters q were outside the old pool. Lower is asked only of the sets where there was something to cure."""
    limit=b[q]['stray']+R['clean_within'];m,n=([r[q]['stray'] for r in rr] for rr in (old,new));lower=all(y<x for x,y in zip(m,n) if x>limit);clean=float(np.mean(n))<=limit
    v=('NOTHING_TO_CURE' if clean else 'WORSE') if np.mean(m)<=limit else 'GONE' if clean and lower else 'LESS' if lower and np.mean(n)<=R['stop_share']*np.mean(m) else 'STAYS'
    return dict(verdict=v,limit=limit,original=b[q]['stray'],old=interval(m),new=interval(n),free_original=b[q]['free'],free_old=interval([r[q]['free'] for r in old]),free_new=interval([r[q]['free'] for r in new]),gain=interval([y[q]['free']-x[q]['free'] for x,y in zip(old,new)]))

def side_rule(b,usual,new,x):
    """All conditions of W2G and W2H. One is made precise: in a set where fixed letters did no harm there is nothing to gain, so there the accuracy must only not fall by more than the margin."""
    avg=lambda r,n:float(np.mean([r[k][n] for k in (x['outside'],x['other'])]));u=x['usual'];limit=avg(b,'stray')+R['clean_within']
    w,s,before=[avg(r,'wrong') for r in new],[avg(r,'stray') for r in new],[avg(r,'stray') for r in usual];gain=[avg(n,'free')-avg(c,'free') for c,n in zip(usual,new)];same=[n[u]['free']-c[u]['free'] for c,n in zip(usual,new)]
    parts=dict(few_letters=float(np.mean(w))<=R['wrong_at_most'],clean=float(np.mean(s))<=limit,better=all(g>0 if q>limit else g>=-R['margin'] for g,q in zip(gain,before)),safe=float(np.mean(same))>=-R['margin'])
    return dict(verdict='CURED' if all(parts.values()) else 'NOT_CURED',parts=parts,limit=limit,original=avg(b,'stray'),usual=interval(before),new=interval(s),wrong=interval(w),free_original=avg(b,'free'),free_usual=interval([avg(r,'free') for r in usual]),free_new=interval([avg(r,'free') for r in new]),gain=interval(gain),
        same_original=b[u]['free'],same_usual=interval([r[u]['free'] for r in usual]),same_new=interval([r[u]['free'] for r in new]),same=interval(same))

def analyze(t,go):
    d=dict(go=go,pool={},side={},digits={})
    for f in MODELS:
        for k in TASKS:
            n=f'{f} {k}';x=X[k]
            if not go[k]:d['pool'][n]=d['side'][n]=dict(verdict='NOT_RUN');continue
            usual,old,new=([t[f,k,s,c] for s in x['sets']] for c in (*BEFORE,AZ));b=t[f,k]
            d['pool'][n]=pool_rule(b,old,new,x['outside']);d['side'][n]=side_rule(b,usual,new,x)
            d['digits'][n]=dict(original=b[x['other']]['start'],new=interval([r[x['other']]['start'] for r in new]))      # no rule
    ill=[v['verdict'] for v in d['pool'].values() if v['verdict']!='NOTHING_TO_CURE'];d['in_pool']='NO' if 'GONE' not in ill else 'YES' if set(ill)=={'GONE'} else 'PARTLY'
    n=sum(v['verdict']=='CURED' for v in d['side'].values());d['cured']=n
    return d

NAME=dict(pubqwen='Qwen3-4B',pubmistral='Mistral-7B')
TASK=dict(mc='chọn câu chắc chắn đúng',bele='đọc hiểu Belebele')
SAY=dict(YES='đưa chữ vào kho xáo là hết câu trả lời lạc ở các chữ đó, ở mọi ô từng bị.',PARTLY='chỉ hết ở một phần các ô từng bị.',NO='chưa ô nào hết.')

def text_first(s):
    out=['Sau lượt đầu của mỗi bài trên Mistral-7B, tỉ lệ câu trả lời lạc ở các chữ ngoài kho cũ:']
    for k,v in s.items():out.append(f"  {TASK[k]:26}{'/'.join(v['letters'])}: kho cũ {v['old']:.1f}% → kho A–Z {v['new']:.1f}%. {'Chạy tiếp' if v['go'] else 'DỪNG bài này'}")
    return '\n'.join(out)+'\n'

def text(d,metas):
    one=lambda r:f"{r['value']:.1f} ("+'; '.join(f'{v:.1f}' for v in r['each'])+')';ci=lambda r:f"{r['value']:+.1f} [{r['low95']:+.1f}; {r['high95']:+.1f}]"
    out=['Câu trả lời lạc: chữ mô hình tự viết ra không phải ký hiệu đề cho. Đơn vị %, trong ngoặc là từng tập câu mẫu. JointAcc: đúng cả tiếng Anh lẫn tiếng Việt, mô hình tự viết.','','1. Các chữ nằm ngoài kho cũ (có luật)']
    for n,v in d['pool'].items():
        f,k=n.split();head=f"  {NAME[f]}, {TASK[k]}, {'/'.join(X[k]['outside'])}: {v['verdict']}"
        if v['verdict']=='NOT_RUN':out.append(head);continue
        out+=[head,f"      lạc: bản gốc {v['original']:.1f}, kho cũ {one(v['old'])}, kho A–Z {one(v['new'])}",f"      JointAcc: bản gốc {v['free_original']:.1f}, kho cũ {one(v['free_old'])}, kho A–Z {one(v['free_new'])}; đổi {ci(v['gain'])}"]
    out+=['','2. Hai bài phụ, so với câu mẫu chữ cố định (có luật; trung bình chữ lạ và chữ số)']
    for n,v in d['side'].items():
        f,k=n.split();head=f"  {NAME[f]}, {TASK[k]}: {v['verdict']}"
        if v['verdict']=='NOT_RUN':out.append(head);continue
        fail=[x for x,ok in v['parts'].items() if not ok]
        out+=[head+(f" (thiếu: {', '.join(fail)})" if fail else ''),f"      lạc: bản gốc {v['original']:.1f}, chữ cố định {one(v['usual'])}, kho A–Z {one(v['new'])}; viết nhầm chữ {one(v['wrong'])}",f"      JointAcc ký hiệu mới: bản gốc {v['free_original']:.1f}, chữ cố định {one(v['free_usual'])}, kho A–Z {one(v['free_new'])}; tăng {ci(v['gain'])}",f"      JointAcc {'/'.join(X[k]['usual'])}: bản gốc {v['same_original']:.1f}, chữ cố định {one(v['same_usual'])}, kho A–Z {one(v['same_new'])}; đổi {ci(v['same'])}"]
    out+=['','3. Chữ số, tính từ token đầu tiên (không có luật, không so được với các gói trước trên Mistral-7B)']
    for n,v in d['digits'].items():f,k=n.split();out.append(f"  {NAME[f]}, {TASK[k]}: lạc, bản gốc {v['original']:.1f}, kho A–Z {one(v['new'])}")
    same=[(j,k,r) for j,m in metas.items() for k,r in m.get('same',{}).items()]
    out+=['',f"Theo luật đã khóa: {d['in_pool']}: {SAY[d['in_pool']]} Bài phụ chữa được: {d['cured']} trong 4 ô.",f"Lặp lại {len(same)} phần của W2G và W2H: {sum(r['exact'] for *_,r in same)} phần trùng từng bit, đáp án trùng ít nhất {100*min(r['agreement'] for *_,r in same):.2f}%."]
    return '\n'.join(out)+'\n'

def first(folder):
    """Applied once, right after the first stage, and again whenever tables are rebuilt."""
    uid=check_lock(folder);keys=[k for k in plan() if k[3]!=AZ or k in first_stage()];s=stop(collect(folder,uid,keys)[0]);dst=folder/'tables'
    d=dict(tasks=s,go={k:v['go'] for k,v in s.items()});save(dst/'first.json',d);msg=text_first(s)
    atomic(dst/'first.txt',lambda p:p.write_bytes(msg.encode('utf8')));log(msg)
    return d

def report(folder):
    uid=check_lock(folder);go=load(folder/'tables/first.json')['go'];t,metas=collect(folder,uid,runs(go))
    d=analyze(t,go);dst=folder/'tables';rows=[]
    for k,x in t.items():
        m=dict(zip(('model','task','set','calibration'),k if len(k)==4 else (*k,'','BF16')))
        rows+=[dict(m,symbols=s,**{n:'' if v is None else round(v,4) for n,v in r.items()}) for s,r in x.items()]
    write_rows(dst/'runs.csv',rows)
    write_rows(dst/'cost.csv',[dict(job=k,**{n:round(m[n],4) if n in m else '' for n in ('quant_s','seconds','peak_mib','effective_bpw','tokens')}) for k,m in metas.items()])
    save(dst/'decision.json',d);s=text(d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')));log(s)
    return d
