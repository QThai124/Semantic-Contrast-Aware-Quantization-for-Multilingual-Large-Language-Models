"""CPU only. Recomputes every table from logits and applies the rule fixed in protocol.json.

kept  = codes 012 and 021, where letter A still means entailment.
moved = codes 102, 120, 201, 210, where it does not.
Code loss = extra JointAcc lost on the moved codes compared with the kept codes, under calibration with code 012 only."""
import csv,io
import numpy as np
from common import save,atomic,log
from design import C,FAMS,SEEDS,ARMS,CELLS,DONE,CAL,plan,job,check_lock,labels,read_job,read_old

TABLES=('decision.json','cells.csv','scores.csv','changes.csv','letters.csv','calibration.csv','cost.csv','summary.txt')
SIX=C['primary_views']
ORDER=(DONE,*CELLS)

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
    """bag[family,seed,arm,calibration]; BF16 has no arm."""
    bag={(f,s,'BF16',''):read_old(f) for f in FAMS for s in SEEDS}
    bag.update({(f,s,a,'K012'):read_old(f,s,a) for f in FAMS for s in SEEDS for a in ARMS})
    bag.update({(DONE[0],s,DONE[1],'CYC'):read_old(DONE[0],s,DONE[1],'CYC') for s in SEEDS})
    costs=[]
    for f,s,a in plan():
        meta,out=read_job(folder,job(f,s,a),uid,C['views']+['cal'])
        bag[f,s,a,'CYC']=out
        costs.append(dict(family=f,seed=s,arm=a,**{k:round(meta[k],4) for k in ('quant_s','seconds','peak_mib','effective_bpw')}))
    checks={n:read_job(folder,n,uid,v) for n,v in (('anchor-mistral',['012','210',*CAL]),('anchor-qwen',['012','210',*CAL]),('repeat-gptq',['012','210','cal']))}
    return bag,costs,checks

def decide(repeats):
    """Two clean comparisons: new method on the same model, same method on the new model."""
    m,q=repeats['mistral/GPTAQ-R'],repeats['qwen/LoaQ-R']
    if m and q:return 'GENERAL' if repeats['qwen/GPTAQ-R'] or repeats['qwen/GPTQ'] else 'MIXED'
    return 'MISTRAL_ONLY' if m else 'LOAQ_ONLY' if q else 'NARROW'

def analyze(bag,y,draws):
    n=len(y)//3
    good={k:{v:hits(x[v],y).reshape(n,3).mean(1)*100 for v in C['views']} for k,x in bag.items()}
    def per(f,a,cal,views,seeds=SEEDS):      # percent per premise
        return np.mean([good[f,s,a,cal][v] for s in seeds for v in views],0)
    def ci(x):
        lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5])
        return float(lo),float(hi)
    cells={};table=[];changes=[]
    for f,a in ORDER:
        key=f'{f}/{a}'
        b=lambda vs:per(f,'BF16','',vs)
        k=lambda vs:per(f,a,'K012',vs)
        c=lambda vs:per(f,a,'CYC',vs)
        loss=(b(C['moved'])-k(C['moved']))-(b(C['kept'])-k(C['kept']))
        after=(b(C['moved'])-c(C['moved']))-(b(C['kept'])-c(C['kept']))
        d=c(C['moved'])-k(C['moved']);lo,hi=ci(d)
        d6=c(SIX)-k(SIX);lo6,hi6=ci(d6)
        keep=c(['012'])-k(['012']);lok,hik=ci(keep)
        by=[float((per(f,a,'CYC',C['moved'],[s])-per(f,a,'K012',C['moved'],[s])).mean()) for s in SEEDS]
        need=C['gain_at_least'].get(key)
        r=dict(code_loss=float(loss.mean()),code_loss_after=float(after.mean()),moved_BF16=float(b(C['moved']).mean()),moved_K012=float(k(C['moved']).mean()),moved_CYC=float(c(C['moved']).mean()),
            gain=float(d.mean()),gain_low95=lo,gain_high95=hi,**{f'gain_{s}':v for s,v in zip(SEEDS,by)},change_012=float(keep.mean()),change_012_low95=lok,change_012_high95=hik,
            six_BF16=float(b(SIX).mean()),six_K012=float(k(SIX).mean()),six_CYC=float(c(SIX).mean()),six_gain=float(d6.mean()),six_low95=lo6,six_high95=hi6,
            role='gate' if need is not None else 'control' if key==C['control'] else 'W2C')
        table.append(dict(family=f,arm=a,**r))
        if need is not None:
            why=dict(gain=r['gain']>=need,ci=lo>0,seeds=min(by)>0,keep=-r['change_012']<=C['max_drop_012'])
            cells[key]=dict(repeats=all(why.values()),need=need,checks=why,borderline=bool(lo<need<hi or lok< -C['max_drop_012']<hik),**{q:r[q] for q in ('gain','gain_low95','gain_high95','code_loss','change_012')})
        for v in C['views']:
            x=c([v])-k([v]);l,h=ci(x)
            changes.append(dict(family=f,arm=a,view=v,BF16=float(b([v]).mean()),K012=float(k([v]).mean()),CYC=float(c([v]).mean()),delta_pp=float(x.mean()),low95=l,high95=h,
                **{f'delta_{s}':float((per(f,a,'CYC',[v],[s])-per(f,a,'K012',[v],[s])).mean()) for s in SEEDS}))
    decision=dict(decision=decide({k:v['repeats'] for k,v in cells.items()}),repeated=sum(v['repeats'] for v in cells.values()),of=len(cells),cells=cells,
        metric='JointAcc in percent on codes 102,120,201,210, two calibration seeds, 95% premise bootstrap',scope='opened V6 dev, screening only')
    scores=[dict(family=k[0],seed=k[1],arm=k[2],calibration=k[3],view=v,joint=float(good[k][v].mean()),EN=float(100*(x[v][:,0].argmax(-1)==y).mean()),VI=float(100*(x[v][:,1].argmax(-1)==y).mean()),
        kl3_vs_BF16=kl3(bag[k[0],k[1],'BF16',''][v],x[v])) for k,x in bag.items() for v in C['views']]
    follow=[dict(family=k[0],seed=k[1],arm=k[2],calibration=k[3],view=v,letter_of_012=follows(x[v],v,'012',y)) for k,x in bag.items() for v in SIX if v!='012']
    return decision,table,scores,changes,follow

def gap_rows(bag,checks,y):
    """Own calibration prompts against dev prompts with the same codes. A large gap means the method fits its calibration set."""
    rows=[];vs=C['cycle']
    for f,s,a in plan():
        cy=labels(f'cal{s}');ref=checks['anchor-'+f][1][f'cal{s}-CYC'];x=bag[f,s,a,'CYC'];b=bag[f,s,'BF16','']
        rows.append(dict(family=f,seed=s,arm=a,kl3_cal=kl3(ref,x['cal']),kl3_dev=float(np.mean([kl3(b[v],x[v]) for v in vs])),
            joint_cal=float(100*hits(x['cal'],cy).mean()),joint_dev=float(np.mean([100*hits(x[v],y).mean() for v in vs])),
            BF16_cal=float(100*hits(ref,cy).mean()),BF16_dev=float(np.mean([100*hits(b[v],y).mean() for v in vs]))))
    return rows

MEANING=dict(GENERAL='CHUNG cho cả phương pháp khác lẫn mô hình khác',MIXED='lặp lại ở hai phép so chính nhưng không ở GPTAQ-R và GPTQ trên Qwen, chưa được nói là chung',
    MISTRAL_ONLY='chung cho phương pháp khác trên Mistral, KHÔNG lặp lại với LoaQ-R trên Qwen',LOAQ_ONLY='chỉ của LoaQ-R, có ở cả hai mô hình',NARROW='chỉ là đặc điểm của LoaQ-R trên Mistral')

def text(d,table,checks):
    out=['W2 | hiệu chuẩn ba mã 012/120/201 (CYC) so với chỉ mã 012 (K012) | JointAcc %, 2 seed | dev V6 đã mở, chỉ để sàng lọc',
         'Bốn mã = 102, 120, 201, 210 (chữ A không còn nghĩa là entailment).','',
         f"{'ô':18}{'BF16':>7}{'K012':>7}{'CYC':>7}   {'tăng ở bốn mã [CI 95%]':28}{'cần':>5}{'mã 012':>8}{'6 mã: K012→CYC':>18}   kết quả"]
    for r in table:
        k=f"{r['family']}/{r['arm']}";c=d['cells'].get(k)
        res=('LẶP LẠI' if c['repeats'] else 'KHÔNG')+(' (sát ranh giới)' if c['borderline'] else '') if c else 'đối chứng' if r['role']=='control' else 'đã có ở W2C'
        gain=f"{r['gain']:+.2f} [{r['gain_low95']:+.1f}; {r['gain_high95']:+.1f}]"
        out.append(f"{k:18}{r['moved_BF16']:7.2f}{r['moved_K012']:7.2f}{r['moved_CYC']:7.2f}   {gain:28}{c['need'] if c else '':>5}{r['change_012']:+8.2f}{r['six_K012']:10.2f} →{r['six_CYC']:6.2f}   {res}")
    out+=['','Tăng từng seed: '+'; '.join(f"{r['family']}/{r['arm']} "+', '.join(f"{r[f'gain_{s}']:+.1f}" for s in SEEDS) for r in table),
          f"Kết luận theo luật đã chốt: {d['decision']} ({d['repeated']}/{d['of']} ô). Hiện tượng {MEANING[d['decision']]}."]
    for n,(m,_) in checks.items():
        out.append(f"{dict(zip(checks,('Mốc BF16 Mistral','Mốc BF16 Qwen','Chạy lại GPTQ V6 trên Qwen')))[n]}: {'trùng từng bit' if m['exact'] else 'đáp án trùng %.2f%%, lệch logit tối đa %.3g'%(100*m['agreement'],m['max_abs'])}")
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder)
    bag,costs,checks=collect(folder,uid)
    y=labels();n=len(y)//3
    draws=np.random.default_rng(C['bootstrap_seed']).integers(n,size=(C['bootstrap'],n),dtype=np.int32)
    d,table,scores,changes,follow=analyze(bag,y,draws)
    t=folder/'tables'
    for name,rows in (('cells',table),('scores',scores),('changes',changes),('letters',follow),('cost',costs),('calibration',gap_rows(bag,checks,y))):write_rows(t/(name+'.csv'),rows)
    save(t/'decision.json',d)
    s=text(d,table,checks)
    atomic(t/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);y=labels();out=[]
    for f,s,a in plan():
        if (folder/'jobs'/(job(f,s,a)+'.json')).is_file():
            x=read_job(folder,job(f,s,a),uid,C['views'])[1];o=read_old(f,s,a)
            j=lambda z,vs:100*np.mean([hits(z[v],y).mean() for v in vs])
            out.append(f"{f:8}{s} {a:8} bốn mã {j(o,C['moved']):.1f} → {j(x,C['moved']):.1f}, mã 012 {j(o,['012']):.1f} → {j(x,['012']):.1f}")
    return out
