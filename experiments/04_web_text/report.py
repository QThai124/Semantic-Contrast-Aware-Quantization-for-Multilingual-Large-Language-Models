"""CPU only. Recomputes every table from logits and applies the rules fixed in protocol.json.

Question 1: is plain-text calibration (TEXT) as good as the three-code set (CYC) on the six A/B/C codes?
Question 2: how much does CYC still lose when the answer symbols are new?"""
import csv,io
import numpy as np
from common import save,atomic,log,load,require
from design import C,FAMS,SEEDS,ARMS,plan,job,job_views,new_views,check_lock,labels,read_job,read_old

TABLES=('decision.json','cells.csv','scores.csv','letters.csv','cost.csv','summary.txt')
SIX=C['codes']

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def hits(logits,y):
    """1 when both the EN and the VI version are right."""
    return (logits.argmax(-1)==y[:,None]).all(1)

def kl3(p,q):
    f=lambda x:(lambda z:z-np.log(np.exp(z).sum(-1,keepdims=True)))(x.astype(np.float64)-x.max(-1,keepdims=True))
    a,b=f(p),f(q)
    return float((np.exp(a)*(a-b)).sum(-1).mean())

def letters(code):
    """Entry k is the symbol position (0=first) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def follows(logits,view,code,y):
    """Share of answers that give the symbol which the other code would use, on rows where the two right symbols differ."""
    here,there=letters(view[-3:]),letters(code)
    rows=here[y]!=there[y]
    said=here[logits.argmax(-1)]
    return float(100*(said==there[y][:,None])[rows].mean())

def bf16_joint(folder,f,fmt,uid):
    _,x=read_job(folder,f'bf16-{f}-{fmt}',uid,['012','210',*new_views(fmt)])
    y=labels()
    return float(np.mean([100*hits(x[v],y).mean() for v in new_views(fmt)]))

def choose_format(folder,uid):
    """First format that uncompressed BF16 can read in both models. Quantized results play no part."""
    seen={}
    for fmt in C['formats']:
        if not all((folder/f'jobs/bf16-{f}-{fmt}.json').is_file() for f in FAMS):return None,seen
        seen[fmt]={f:bf16_joint(folder,f,fmt,uid) for f in FAMS}
        if min(seen[fmt].values())>=C['format_min_BF16']:return fmt,seen
    return None,seen

def collect(folder,uid,fmt):
    bag={};costs=[];same={}
    new=new_views(fmt)
    for f in FAMS:
        m,x=read_job(folder,f'bf16-{f}-{fmt}',uid,['012','210',*new])
        same['BF16 '+f]=m
        for s in SEEDS:bag[f,s,'BF16','']={**read_old(f),**{v:x[v] for v in new}}
        for s in SEEDS:
            for a in ARMS:
                for c in ('K012','CYC'):bag[f,s,a,c]=read_old(f,s,a,c)
    for f,s,a,c in plan():
        m,x=read_job(folder,job(f,s,a,c),uid,job_views(c,fmt))
        require(m['format']==fmt,'Mixed label formats')
        if c=='TEXT':
            require(m['text_sha']==load(folder/'inputs/text/receipt.json')[f'{f}-text{s}.jsonl'],'Run used other text')
            bag[f,s,a,c]=x
        else:
            bag[f,s,a,c]={**bag[f,s,a,c],**{v:x[v] for v in new}}
            same[job(f,s,a,c)]=m
        costs.append(dict(family=f,seed=s,arm=a,calibration=c,**{k:round(m[k],4) for k in ('quant_s','seconds','peak_mib','effective_bpw')}))
    return bag,costs,same

def decide(text,hold,room):
    """text, hold, room: {family: bool}. Outcomes were agreed with the user before the run."""
    t='ENOUGH' if all(text.values()) else 'PARTIAL' if any(text.values()) else 'NOT_ENOUGH'
    l='HOLD' if all(hold.values()) else 'ROOM' if all(room.values()) else 'MIXED'
    if t=='ENOUGH':return t,l,'NARROW_FINDING'
    if t=='NOT_ENOUGH' and l!='MIXED':return t,l,'FINDING_PAPER' if l=='HOLD' else 'BOTH_GOALS'
    return t,l,'UNCLEAR'

def analyze(bag,y,draws,fmt):
    n=len(y)//3;new=new_views(fmt)
    good={k:{v:hits(z,y).reshape(n,3).mean(1)*100 for v,z in x.items() if v in (*C['views'],*new)} for k,x in bag.items()}
    def per(f,a,c,views,seeds=SEEDS):      # percent per premise
        return np.mean([good[f,s,a,c][v] for s in seeds for v in views],0)
    def ci(x):
        lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5])
        return dict(value=float(x.mean()),low95=float(lo),high95=float(hi))
    m=lambda x:float(x.mean())
    has=lambda f,a,c:new[0] in good[f,SEEDS[0],a,c]
    cells=[]
    for f in FAMS:
        for a,c in [('BF16','')]+[(a,c) for a in ARMS for c in ('K012','CYC','TEXT')]:
            b=lambda vs:per(f,'BF16','',vs)
            r=dict(family=f,arm=a,calibration=c,joint6=m(per(f,a,c,SIX)),**{f'joint6_{s}':m(per(f,a,c,SIX,[s])) for s in SEEDS},joint012=m(per(f,a,c,['012'])),
                moved=m(per(f,a,c,C['moved'])),kept=m(per(f,a,c,C['kept'])),local=m(per(f,a,c,['local'])),
                code_loss=m(b(C['moved'])-per(f,a,c,C['moved']))-m(b(C['kept'])-per(f,a,c,C['kept'])))
            r.update(new6='',new6_2609='',new6_2621='',new_loss='',new_loss_low95='',new_loss_high95='')
            if has(f,a,c):
                l=ci(b(new)-per(f,a,c,new))
                r.update(new6=m(per(f,a,c,new)),**{f'new6_{s}':m(per(f,a,c,new,[s])) for s in SEEDS},new_loss=l['value'],new_loss_low95=l['low95'],new_loss_high95=l['high95'])
            cells.append(r)
    top=lambda f,c,vs,arms:max(arms,key=lambda a:per(f,a,c,vs).mean())
    text={};lab={}
    for f in FAMS:
        a,q=top(f,'TEXT',SIX,ARMS),top(f,'CYC',SIX,ARMS)
        need=C['text_enough_at_least'][f];r=ci(per(f,a,'TEXT',SIX))
        text[f]=dict(enough=r['value']>=need,need=need,best_text=a,best_cyc=q,joint6=r,cyc=m(per(f,q,'CYC',SIX)),minus_cyc=ci(per(f,a,'TEXT',SIX)-per(f,q,'CYC',SIX)),
            seeds={str(s):m(per(f,a,'TEXT',SIX,[s])) for s in SEEDS},borderline=bool(r['low95']<need<r['high95']))
        b=per(f,'BF16','',new);cyc=ci(b-per(f,'LoaQ-R','CYC',new))
        t=top(f,'TEXT',new,ARMS);alt=ci(b-per(f,t,'TEXT',new))
        low=min(cyc['value'],alt['value']);h,g=C['labels_hold_loss_at_most'][f],C['labels_room_loss_at_least'][f]
        lab[f]=dict(hold=cyc['value']<=h,room=low>=g,hold_at_most=h,room_at_least=g,BF16=m(b),loss_cyc=cyc,loss_text=alt,text_arm=t,
            loss_k012=ci(b-per(f,'LoaQ-R','K012',new)),gain_cyc_over_k012=ci(per(f,'LoaQ-R','CYC',new)-per(f,'LoaQ-R','K012',new)),
            seeds={str(s):float((per(f,'BF16','',new,[s])-per(f,'LoaQ-R','CYC',new,[s])).mean()) for s in SEEDS},
            borderline=bool(cyc['low95']<h<cyc['high95'] or cyc['low95']<g<cyc['high95'] or alt['low95']<g<alt['high95']))
    t,l,d=decide({f:v['enough'] for f,v in text.items()},{f:v['hold'] for f,v in lab.items()},{f:v['room'] for f,v in lab.items()})
    decision=dict(decision=d,text_verdict=t,label_verdict=l,format=fmt,text=text,labels=lab,borderline=any(v['borderline'] for v in (*text.values(),*lab.values())),
        metric='JointAcc in percent, two calibration seeds, 95% premise bootstrap',scope='opened V6 dev, screening only')
    scores=[dict(family=k[0],seed=k[1],arm=k[2],calibration=k[3],view=v,joint=float(good[k][v].mean()),EN=float(100*(x[v][:,0].argmax(-1)==y).mean()),VI=float(100*(x[v][:,1].argmax(-1)==y).mean()),
        kl3_vs_BF16=kl3(bag[k[0],k[1],'BF16',''][v],x[v])) for k,x in bag.items() for v in good[k]]
    follow=[dict(family=k[0],seed=k[1],arm=k[2],calibration=k[3],view=v,symbol_of_012=follows(x[v],v,'012',y)) for k,x in bag.items() for v in good[k] if v!='local' and v[-3:]!='012']
    return decision,cells,scores,follow

MEANING=dict(NARROW_FINDING='văn bản thường đã đủ tốt ở cả hai mô hình. Phát hiện hẹp lại, chưa nên viết bài theo hướng này.',
    FINDING_PAPER='văn bản thường không đủ, và ba mã giữ tốt cả với nhãn mới. Viết bài phát hiện kèm cách hiệu chuẩn, không cần bộ lượng tử hóa mới.',
    BOTH_GOALS='văn bản thường không đủ, và mọi cách hiệu chuẩn đã thử vẫn mất nhiều với nhãn mới. Còn chỗ cho phương pháp mới, làm cả hai mục tiêu.',
    UNCLEAR='chưa rõ, kết quả không rơi gọn vào ba trường hợp đã chốt. Không tự kết luận.')

def text(d,cells,same,seen):
    f1=lambda r:f"{r['value']:.2f} [{r['low95']:.1f}; {r['high95']:.1f}]"
    out=[f"W2 | JointAcc %, 2 seed | dev V6 đã mở, chỉ để sàng lọc | nhãn mới: {d['format']}",
         'K012 = hiệu chuẩn bằng mã 012, CYC = ba mã, TEXT = văn bản C4 Anh–Việt cùng số token.','',
         f"{'mô hình':9}{'phương pháp':13}{'hiệu chuẩn':12}{'6 mã ABC':>10}{'mã 012':>8}{'mất do mã':>11}{'6 mã '+d['format']:>12}{'còn cách BF16':>15}"]
    for r in cells:
        a,b=(f"{r['new6']:.2f}",f"{r['new_loss']:.2f}") if r['new6']!='' else ('–','–')
        out.append(f"{r['family']:9}{r['arm']:13}{r['calibration'] or '–':12}{r['joint6']:10.2f}{r['joint012']:8.2f}{r['code_loss']:11.2f}{a:>12}{b:>15}")
    note=lambda x:' (sát ranh giới)' if x['borderline'] else ''
    out+=['','Câu 1. Văn bản thường có đủ tốt không?']
    for f,v in d['text'].items():
        out.append(f"  {f}: tốt nhất {v['best_text']} đạt {f1(v['joint6'])}, cần {v['need']}. So với ba mã ({v['best_cyc']} {v['cyc']:.2f}): {f1(v['minus_cyc'])}. {'ĐỦ' if v['enough'] else 'KHÔNG ĐỦ'}{note(v)}")
    out.append(f"Câu 2. Với nhãn mới {d['format']}, ba mã còn mất bao nhiêu?")
    for f,v in d['labels'].items():
        out.append(f"  {f}: BF16 {v['BF16']:.2f}. LoaQ-R ba mã còn mất {f1(v['loss_cyc'])}, một mã {f1(v['loss_k012'])}, văn bản thường ({v['text_arm']}) {f1(v['loss_text'])}. Giữ tốt nếu ≤ {v['hold_at_most']}, còn chỗ nếu mọi cách ≥ {v['room_at_least']}: {'GIỮ TỐT' if v['hold'] else 'CÒN CHỖ' if v['room'] else 'Ở GIỮA'}{note(v)}")
    out+=['',f"Kết luận theo luật đã chốt: {d['decision']} ({d['text_verdict']}, {d['label_verdict']}): {MEANING[d['decision']]}",
        'BF16 đọc nhãn mới (6 mã): '+'; '.join(f"{k}: "+', '.join(f'{f} {x:.1f}' for f,x in v.items()) for k,v in seen.items()),
        f"Lặp lại logits cũ: {sum(m['exact'] for m in same.values())}/{len(same)} trùng từng bit"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder)
    fmt,seen=choose_format(folder,uid)
    require(fmt is not None,'No label format was readable for BF16')
    bag,costs,same=collect(folder,uid,fmt)
    y=labels();n=len(y)//3
    draws=np.random.default_rng(C['bootstrap_seed']).integers(n,size=(C['bootstrap'],n),dtype=np.int32)
    d,cells,scores,follow=analyze(bag,y,draws,fmt)
    t=folder/'tables'
    for name,rows in (('cells',cells),('scores',scores),('letters',follow),('cost',costs)):write_rows(t/(name+'.csv'),rows)
    save(t/'decision.json',d)
    s=text(d,cells,same,seen)
    atomic(t/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);y=labels();out=[]
    fmt,seen=choose_format(folder,uid)
    out.append(f'BF16 trên nhãn mới {seen}, đã chọn {fmt}')
    if fmt is None:return out
    for f,s,a,c in plan():
        if (folder/'jobs'/(job(f,s,a,c)+'.json')).is_file():
            x=read_job(folder,job(f,s,a,c),uid,job_views(c,fmt))[1]
            if c!='TEXT':x={**read_old(f,s,a,c),**{v:x[v] for v in new_views(fmt)}}
            j=lambda vs:100*np.mean([hits(x[v],y).mean() for v in vs])
            out.append(f'{f:8}{s} {a:8}{c:5} 6 mã ABC {j(SIX):.1f}, 6 mã {fmt} {j(new_views(fmt)):.1f}')
    return out
