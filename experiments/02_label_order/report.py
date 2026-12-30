"""CPU only. Recomputes every table from logits and applies the thresholds fixed in protocol.json."""
import csv,io
import numpy as np
from common import save,atomic,log
from design import C,F,SEEDS,ARMS,CAL,DATA,plan,job,arrays,check_lock,labels,read_job,read_old

TABLES=('decision.json','scores.csv','changes.csv','letters.csv','calibration.csv','cost.csv','summary.txt')
SIX=C['primary_views']
ALL=(*C['reference'],*ARMS)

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
    """Entry k is the letter (0=A) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def follows(logits,view,code,y):
    """Share of answers that give the letter which the other code would use, on rows where the two right letters differ."""
    here,there=letters(view),letters(code)
    rows=here[y]!=there[y]
    said=here[logits.argmax(-1)]
    return float(100*(said==there[y][:,None])[rows].mean())

def collect(folder,uid):
    bag={(s,a):read_old(s,a) for s in SEEDS for a in C['reference']}
    costs=[]
    for key in plan():
        meta,out=read_job(folder,job(*key),uid,C['views']+['cal'])
        bag[key]=out
        costs.append(dict(seed=key[0],arm=key[1],**{k:round(meta[k],4) for k in ('quant_s','seconds','peak_mib','effective_bpw')}))
    meta,out=read_job(folder,'anchor',uid,['012','210',*CAL])
    return bag,costs,dict(out=out,**{k:meta[k] for k in ('exact','agreement','max_abs')})

def analyze(bag,y,draws):
    n=len(y)//3
    good={(s,a):np.stack([hits(bag[s,a][v],y) for v in C['views']]) for s in SEEDS for a in ALL}
    pick=lambda views:[C['views'].index(v) for v in views]
    def premises(a,views):      # percent per premise, both seeds
        return 100*np.mean([good[s,a][pick(views)].reshape(-1,n,3).mean((0,2)) for s in SEEDS],0)
    def stat(x):
        lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5])
        return dict(value=float(x.mean()),low95=float(lo),high95=float(hi))
    seeds=lambda a,views,b=None:{str(s):float(100*(good[s,a][pick(views)].mean()-(good[s,b][pick(views)].mean() if b else 0))) for s in SEEDS}
    inside=lambda r,x:bool(r['low95']<x<r['high95'])

    one=C['test1'];v=[one['view']]
    r=stat(premises(one['arm'],v))
    old,top=premises('K012',v).mean(),premises('BF16',v).mean()
    verdict='MAIN_CAUSE' if r['value']>=one['main_cause_at_least'] else 'REJECTED' if r['value']<one['rejected_below'] else 'PARTIAL'
    test1=dict(verdict=verdict,joint=r,seeds=seeds(one['arm'],v),K012=float(old),BF16=float(top),recovered=float((r['value']-old)/(top-old)),
        borderline=inside(r,one['main_cause_at_least']) or inside(r,one['rejected_below']),change_012=stat(premises(one['arm'],['012'])-premises('K012',['012'])))

    two=C['test2'];v=two['unseen'];k=[two['keep_view']]
    r=stat(premises(two['arm'],v));d=stat(premises(two['arm'],k)-premises('K012',k))
    a,b=r['value']>=two['unseen_at_least'],-d['value']<=two['max_drop']
    old,top=premises('K012',v).mean(),premises('BF16',v).mean()
    test2=dict(passes=bool(a and b),unseen_ok=bool(a),keep_ok=bool(b),unseen=r,seeds=seeds(two['arm'],v),K012=float(old),BF16=float(top),
        recovered=float((r['value']-old)/(top-old)),change_012=d,borderline=inside(r,two['unseen_at_least']) or inside(d,-two['max_drop']))

    decision=dict(test1=test1,test2=test2,metric='JointAcc in percent, mean of two calibration seeds, 95% premise bootstrap',scope='opened V6 dev, screening only')
    groups=[(v,[v]) for v in C['views']]+[('six',SIX),('102+210',['102','210'])]
    changes=[dict(arm=a,minus='K012',views=name,joint=float(premises(a,vs).mean()),K012=float(premises('K012',vs).mean()),BF16=float(premises('BF16',vs).mean()),
                  **{'delta_pp' if k=='value' else k:x for k,x in stat(premises(a,vs)-premises('K012',vs)).items()},**{'delta_'+s:x for s,x in seeds(a,vs,'K012').items()})
             for a in ARMS for name,vs in groups]
    scores=[dict(seed=s,arm=a,view=v,joint=float(100*good[s,a][i].mean()),
                 EN=float(100*(bag[s,a][v][:,0].argmax(-1)==y).mean()),VI=float(100*(bag[s,a][v][:,1].argmax(-1)==y).mean()),
                 kl3_vs_BF16=kl3(bag[s,'BF16'][v],bag[s,a][v])) for s in SEEDS for a in ALL for i,v in enumerate(C['views'])]
    follow=[dict(arm=a,view=v,letter_of=c,**{str(s):follows(bag[s,a][v],v,c,y) for s in SEEDS}) for a in ALL for v in SIX for c in ('012','210') if c!=v]
    return decision,scores,changes,follow

def gap_rows(bag,anchor,y):
    """Own calibration prompts against dev prompts with the same codes. A large gap means the method fits its calibration set."""
    rows=[]
    for s,a in plan():
        cy=labels(f'cal{s}');ref=anchor['out'][f'cal{s}-{a}'];x=bag[s,a];vs=C['arms'][a]
        rows.append(dict(seed=s,arm=a,kl3_cal=kl3(ref,x['cal']),kl3_dev=float(np.mean([kl3(bag[s,'BF16'][v],x[v]) for v in vs])),
            joint_cal=float(100*hits(x['cal'],cy).mean()),joint_dev=float(np.mean([100*hits(x[v],y).mean() for v in vs])),
            BF16_cal=float(100*hits(ref,cy).mean()),BF16_dev=float(np.mean([100*hits(bag[s,'BF16'][v],y).mean() for v in vs]))))
    return rows

def text(d,changes,anchor):
    f=lambda r:f"{r['value']:.2f} [{r['low95']:.1f}; {r['high95']:.1f}]"
    a,b=d['test1'],d['test2'];one,two=C['test1'],C['test2']
    say=dict(MAIN_CAUSE='tập hiệu chuẩn là nguyên nhân chính',PARTIAL='chỉ là một phần nguyên nhân',REJECTED='BÁC BỎ, lỗi chủ yếu nằm trong mô hình gốc')
    out=['Mistral-7B, W2, LoaQ-R | JointAcc (%), trung bình 2 tập hiệu chuẩn | dev V6 đã mở, chỉ để sàng lọc',
         'K012 = hiệu chuẩn bằng mã 012 (W2B). K210 = chỉ mã 210. CYC = ba mã 012/120/201 chia đều.','',
         f"{'mã':10}{'BF16':>8}{'K012':>8}"+''.join(f'{x:>8}' for x in ARMS)]
    for v in (*C['views'],'six'):
        r={c['arm']:c for c in changes if c['views']==v}
        first=next(iter(r.values()))
        out.append(f"{v:10}{first['BF16']:8.2f}{first['K012']:8.2f}"+''.join(f"{r[x]['joint']:8.2f}" for x in ARMS))
    note=lambda t:' (sát ranh giới)' if t['borderline'] else ''
    out+=['',f"Phép 1. Mã {one['view']} khi hiệu chuẩn bằng {one['view']}: {f(a['joint'])}, từng seed {', '.join(f'{x:.2f}' for x in a['seeds'].values())}",
        f"  Trước đó {a['K012']:.2f}, BF16 {a['BF16']:.2f}, lấy lại {100*a['recovered']:.0f}% phần mất. Ngưỡng: từ {one['main_cause_at_least']} là nguyên nhân chính, dưới {one['rejected_below']} là bác bỏ.",
        f"  Mã 012 đổi {f(a['change_012'])} điểm.",f"  Kết luận: {say[a['verdict']]}{note(a)}",
        f"Phép 2. Trung bình hai mã chưa thấy {' và '.join(two['unseen'])} khi hiệu chuẩn xoay vòng: {f(b['unseen'])}, từng seed {', '.join(f'{x:.2f}' for x in b['seeds'].values())}",
        f"  Trước đó {b['K012']:.2f}, BF16 {b['BF16']:.2f}, lấy lại {100*b['recovered']:.0f}% phần mất. Ngưỡng: từ {two['unseen_at_least']} và mã 012 giảm không quá {two['max_drop']} điểm.",
        f"  Mã 012 đổi {f(b['change_012'])} điểm.",f"  Kết luận: {'ĐẠT' if b['passes'] else 'KHÔNG ĐẠT'}{note(b)}",'',
        f"Mốc BF16 so với V6: {'trùng từng bit' if anchor['exact'] else 'đáp án trùng %.2f%%, lệch logit tối đa %.3g'%(100*anchor['agreement'],anchor['max_abs'])}"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder)
    bag,costs,anchor=collect(folder,uid)
    y=labels();n=len(y)//3
    draws=np.random.default_rng(C['bootstrap_seed']).integers(n,size=(C['bootstrap'],n),dtype=np.int32)
    d,scores,changes,follow=analyze(bag,y,draws)
    t=folder/'tables'
    for name,rows in (('scores',scores),('changes',changes),('letters',follow),('cost',costs),('calibration',gap_rows(bag,anchor,y))):write_rows(t/(name+'.csv'),rows)
    save(t/'decision.json',d)
    s=text(d,changes,anchor)
    atomic(t/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);y=labels();out=[]
    for s,a in plan():
        if (folder/'jobs'/(job(s,a)+'.json')).is_file():
            x=read_job(folder,job(s,a),uid,C['views'])[1]
            out.append(f'{s} {a:5}'+'  '.join(f'{v} {100*hits(x[v],y).mean():.1f}' for v in SIX))
    return out
