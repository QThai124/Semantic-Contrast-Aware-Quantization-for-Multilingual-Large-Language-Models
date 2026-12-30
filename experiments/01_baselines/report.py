"""CPU only. Recomputes every table from logits. Main number: JointAcc averaged over the six label codes."""
import csv,io
import numpy as np
from common import save,atomic,require,load,log
from design import C,FAMS,SEEDS,ARMS,plan,job,check_lock,labels,read_job,read_old

TABLES=('decision.json','scores.csv','recovery.csv','comparisons.csv','cost.csv','calibration.csv','summary.txt')
SIX=C['primary_views']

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

def collect(folder,uid):
    bag={};costs=[];raw={}
    for f in FAMS:
        for s in SEEDS:
            for a in C['reference']:bag[f,s,a]=read_old(f,s,a)
    for key in plan():
        meta,out=read_job(folder,job(*key),uid,C['views']+['cal'])
        bag[key]=out
        costs.append(dict(family=key[0],seed=key[1],arm=key[2],**{k:round(meta[k],4) for k in ('quant_s','seconds','peak_mib','effective_bpw')}))
    anchors={}
    for f in FAMS:
        meta,out=read_job(folder,'anchor-'+f,uid,['012']+['cal'+str(s) for s in SEEDS])
        anchors[f]=dict(out=out,exact=meta['exact'],agreement=meta['agreement'],max_abs=meta['max_abs'])
    return bag,costs,anchors

def analyze(bag,y,draws):
    n=len(y)//3
    order=(*C['reference'],*ARMS)
    # premise sums over 3 hypotheses, both seeds; shape (arm) -> (view, premise)
    good={(f,a,s):np.stack([hits(bag[f,s,a][v],y) for v in C['views']]) for f in FAMS for a in order for s in SEEDS}
    k=len(SIX)
    def per_premise(f,a,views):
        return sum(good[f,a,s][views].reshape(-1,n,3).sum((0,2)) for s in SEEDS)*100/(len(SEEDS)*3*len(good[f,a,SEEDS[0]][views]))
    six=slice(0,k);first=slice(0,1)
    recovery=[];comps=[];families={}
    for f in FAMS:
        x={a:per_premise(f,a,six) for a in order}
        boot={a:x[a][draws].mean(1) for a in order}
        lost=x['BF16'].mean()-x['GPTQ'].mean()
        require(lost>0,'No W2 loss to recover')
        rows={}
        for a in ('ACBQ-R',*ARMS):
            r=(boot[a]-boot['GPTQ'])/(boot['BF16']-boot['GPTQ'])
            lo,hi=np.percentile(r,[2.5,97.5])
            rows[a]=dict(family=f,arm=a,joint6=float(x[a].mean()),joint012=float(per_premise(f,a,first).mean()),
                recovered=float((x[a].mean()-x['GPTQ'].mean())/lost),low95=float(lo),high95=float(hi),left_pp=float(x['BF16'].mean()-x[a].mean()),
                **{f'joint6_{s}':float(100*good[f,a,s][six].mean()) for s in SEEDS})
            recovery.append(rows[a])
        for a,b in (('GPTQ-clip','GPTQ'),('GPTAQ-R','GPTQ-clip'),('LoaQ-R','GPTQ-clip'),('LoaQ-R','GPTAQ-R'),*((a,'ACBQ-R') for a in ARMS)):
            for name,views in (('six',six),('012',first)):
                d=per_premise(f,a,views)-per_premise(f,b,views)
                lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5])
                comps.append(dict(family=f,arm=a,minus=b,views=name,delta_pp=float(d.mean()),low95=float(lo),high95=float(hi),
                    **{f'delta_{s}':float(100*(good[f,a,s][views].mean()-good[f,b,s][views].mean())) for s in SEEDS}))
        best=max(ARMS,key=lambda a:rows[a]['recovered'])
        g=C['recovery_gate'];r=rows[best]
        families[f]=dict(BF16=float(x['BF16'].mean()),GPTQ=float(x['GPTQ'].mean()),best=best,**{q:r[q] for q in ('joint6','recovered','low95','high95','left_pp')},
            passes=bool(r['recovered']>=g),borderline=bool(r['low95']<g<r['high95']))
    decision=dict(gate=C['recovery_gate'],families=families,metric='JointAcc, mean of six label codes, two seeds',
        decision='BASELINE_WAS_WEAK' if all(v['passes'] for v in families.values()) else 'HEADROOM_REMAINS',
        borderline=any(v['borderline'] for v in families.values()),scope='opened V6 dev, screening only')
    scores=[dict(family=f,seed=s,arm=a,view=v,joint=float(100*good[f,a,s][i].mean()),
                 EN=float(100*(bag[f,s,a][v][:,0].argmax(-1)==y).mean()),VI=float(100*(bag[f,s,a][v][:,1].argmax(-1)==y).mean()),
                 kl3_vs_BF16=kl3(bag[f,s,'BF16'][v],bag[f,s,a][v]))
            for f in FAMS for s in SEEDS for a in order for i,v in enumerate(C['views'])]
    return decision,scores,recovery,comps

def gap_rows(bag,anchors,y):
    """Same prompt format, own calibration set against dev. A large gap means the method fits its calibration set."""
    rows=[]
    for f in FAMS:
        for s in SEEDS:
            cy=labels('cal'+str(s));ref=anchors[f]['out']['cal'+str(s)]
            for a in ARMS:
                x=bag[f,s,a]
                rows.append(dict(family=f,seed=s,arm=a,kl3_cal=kl3(ref,x['cal']),kl3_dev=kl3(bag[f,s,'BF16']['012'],x['012']),
                    joint_cal=float(100*hits(x['cal'],cy).mean()),joint_dev=float(100*hits(x['012'],y).mean()),
                    BF16_cal=float(100*hits(ref,cy).mean()),BF16_dev=float(100*hits(bag[f,s,'BF16']['012'],y).mean())))
    return rows

def text(d,recovery,anchors):
    out=['W2, nhóm 128 | JointAcc trung bình 6 mã nhãn, 2 seed | dev V6 đã mở, chỉ để sàng lọc',
         'GPTQ và ACBQ-R lấy từ logits V6. GPTAQ-R và LoaQ-R là bản nhóm viết lại.','']
    for f,v in d['families'].items():
        out.append(f"{f}: BF16 {v['BF16']:.2f}%, GPTQ V6 {v['GPTQ']:.2f}%, phần mất {v['BF16']-v['GPTQ']:.2f} điểm")
        for r in recovery:
            if r['family']==f:out.append(f"  {r['arm']:10} {r['joint6']:6.2f}%   lấy lại {100*r['recovered']:6.1f}% phần mất, CI 95% [{100*r['low95']:.1f}; {100*r['high95']:.1f}]   mã 012: {r['joint012']:.2f}%")
        out.append(f"  Tốt nhất trong 3 nhánh mới: {v['best']}, còn cách BF16 {v['left_pp']:.2f} điểm. Đạt mốc {100*d['gate']:.0f}%? {'CÓ' if v['passes'] else 'KHÔNG'}{' (sát ranh giới)' if v['borderline'] else ''}")
        a=anchors[f];out.append(f"  Mốc BF16 so với V6: {'trùng từng bit' if a['exact'] else 'đáp án trùng %.2f%%, lệch logit tối đa %.3g'%(100*a['agreement'],a['max_abs'])}")
    out+=['','Kết luận theo luật đã chốt: '+('BASELINE YẾU. Dừng làm phương pháp W2 trên nền GPTQ cũ.' if d['decision']=='BASELINE_WAS_WEAK' else 'CÒN CHỖ. Baseline mạnh chưa lấy lại đủ một nửa phần mất ở cả hai mô hình.')]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder)
    bag,costs,anchors=collect(folder,uid)
    y=labels();n=len(y)//3
    draws=np.random.default_rng(C['bootstrap_seed']).integers(n,size=(C['bootstrap'],n),dtype=np.int32)
    d,scores,recovery,comps=analyze(bag,y,draws)
    t=folder/'tables'
    for name,rows in (('scores',scores),('recovery',recovery),('comparisons',comps),('cost',costs),('calibration',gap_rows(bag,anchors,y))):write_rows(t/(name+'.csv'),rows)
    save(t/'decision.json',d)
    s=text(d,recovery,anchors)
    atomic(t/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);y=labels();out=[]
    six=lambda x:100*np.mean([hits(x[v],y).mean() for v in SIX])
    for f,s,a in plan():
        if (folder/'jobs'/(job(f,s,a)+'.json')).is_file():
            _,x=read_job(folder,job(f,s,a),uid,C['views'])
            out.append(f"{f:8}{s} {a:10} {six(x):6.2f}%   (GPTQ V6 {six(read_old(f,s,'GPTQ')):.2f}%, BF16 {six(read_old(f,s,'BF16')):.2f}%)")
    return out
