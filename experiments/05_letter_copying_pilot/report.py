"""CPU only. Recomputes every table from logits and applies the rules fixed in protocol.json.

1. Does one-code calibration also damage a public model?          K012 against CYC on Qwen3-4B-Instruct-2507
2. Does many-symbol calibration keep label symbols never seen?     MULTI against CYC on X/Y/Z and 1/2/3
3. Is mixing plain text into one-code prompts enough?              MIX against CYC on A/B/C
4. Is the damage also there at 3 bits?                             K012 at W3
5. Does the usual amount of plain text help?                       LONG against CYC on A/B/C"""
import csv,io
import numpy as np
from common import save,atomic,log,load,require
from design import C,TEAM,MODELS,SEEDS,FROZEN,CODES,FORMATS,NEW,family,plan,job,views,scored,rows_of,check_lock,labels,read_job,read_old

TABLES=('decision.json','cells.csv','scores.csv','shift.csv','cost.csv','summary.txt')
R=C['rules']
OTHER=tuple(c for c in CODES if c!='012')
T95={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,11:2.201}      # two-sided 5% points of Student's t

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def joint(z,y):
    """Percent per premise with both the EN and the VI version right."""
    return (z.argmax(-1)==y[:,None]).all(1).reshape(-1,3).mean(1)*100

def spots(code):
    """Entry k is the symbol position (0=first) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def interval(x):
    """Mean over calibration seeds with a 95% t interval. It excludes 0 exactly when a paired t-test rejects at 5%."""
    x=np.asarray(x,float);half=T95[len(x)-1]*x.std(ddof=1)/len(x)**.5
    return dict(value=float(x.mean()),low95=float(x.mean()-half),high95=float(x.mean()+half),each=[round(float(v),4) for v in x])

def answers_y():return labels()[rows_of(scored())]

def gates(folder,uid):
    """JointAcc of uncompressed BF16 per model and label format. Quantized results play no part."""
    y=answers_y();out={}
    for f in MODELS:
        x=read_job(folder,'bf16-'+f,uid,views())[1]
        out[f]={k:float(np.mean([joint(x[f'{k}-{c}'],y).mean() for c in CODES])) for k in FORMATS}
    return out

def readable(g):return g['public']['ABC']>=R['gate_BF16']

def collect(folder,uid,public):
    bag={};metas={}
    for f in MODELS:metas['bf16-'+f],bag[f,0,16,'BF16']=read_job(folder,'bf16-'+f,uid,views())
    for k in plan(public):metas[job(*k)],bag[k]=read_job(folder,job(*k),uid,views(k[3]))
    rows=rows_of(scored())
    for f in TEAM:      # one-code runs of the two team models were scored in W2B, same premises and codes
        for s in FROZEN:bag[f,s,2,'K012']={f'ABC-{c}':read_old(f,s,'K012')[c][rows] for c in CODES}
    return bag,metas

def shift(q,b,fmt,rows):
    """Three numbers: mean logit gap to BF16 per symbol over six codes, both languages and unlabeled premises. The common part changes no answer."""
    w=np.zeros(3)
    for c in CODES:
        gap=(q[f'{fmt}-{c}'][rows].astype(np.float64)-b[f'{fmt}-{c}'][rows]).reshape(-1,3).mean(0)
        t=np.empty(3);t[spots(c)]=gap;w+=(t-t.mean())/len(CODES)
    return w

def shift_rows(bag,y):
    """Fitted on the first 32 premises without labels, scored on the other 168."""
    n=3*C['shift_premises'];fit,use=np.arange(n),np.arange(n,len(y));out=[]
    mean=lambda x,fmt,w:float(np.mean([joint(x[f'{fmt}-{c}'][use]-w[spots(c)],y[use]).mean() for c in CODES]))
    for (f,s,bits,c),x in bag.items():
        if c=='BF16':continue
        b=bag[f,0,16,'BF16']
        for k in FORMATS:
            if f'{k}-012' in x:
                w=shift(x,b,k,fit)
                out.append(dict(family=f,seed=s,bits=bits,calibration=c,format=k,BF16=mean(b,k,np.zeros(3)),raw=mean(x,k,np.zeros(3)),shifted=mean(x,k,w),**{f'symbol{i+1}':float(w[i]) for i in range(3)}))
    return out

def analyze(bag,y,g,spec,draws):
    good={k:{v:joint(z,y) for v,z in x.items() if not v.endswith('-top')} for k,x in bag.items()}
    models=TEAM+(('public',) if readable(g) else ())
    def per(k,fmts=('ABC',),codes=CODES):return np.mean([good[k][f'{a}-{c}'] for a in fmts for c in codes],0)
    def score(k,*a):return float(per(k,*a).mean())
    bf=lambda f:(f,0,16,'BF16')
    fresh={f:[k for k in NEW if g[f][k]>=R['gate_BF16']] for f in models}      # new formats that BF16 can read
    d={}

    # 1. public model: gain of CYC over K012 on the five other codes minus the gain on code 012
    if 'public' in models:
        step=lambda s,codes:score(('public',s,2,'CYC'),('ABC',),codes)-score(('public',s,2,'K012'),('ABC',),codes)
        r=interval([step(s,OTHER)-step(s,('012',)) for s in SEEDS])
        verdict='AFFECTED' if r['value']>=R['public_effect_min'] and r['low95']>0 else 'NOT_SEEN' if r['value']<R['public_effect_min'] else 'UNCLEAR'
        d['public']=dict(verdict=verdict,effect=r,gain_other=interval([step(s,OTHER) for s in SEEDS]),gain_012=interval([step(s,('012',)) for s in SEEDS]),
            loss_K012=interval([score(bf('public'))-score(('public',s,2,'K012')) for s in SEEDS]),loss_CYC=interval([score(bf('public'))-score(('public',s,2,'CYC')) for s in SEEDS]))
    else:d['public']=dict(verdict='UNREADABLE')

    # 2. many symbols
    each={};pairs=[]
    for f in models:
        if not fresh[f]:each[f]=dict(judged=False);continue
        abc=interval([score(bf(f))-score((f,s,2,'CYC')) for s in SEEDS])
        limit=R['hold_loss_at_most'].get(f,abc['value']+R['margin'])
        lost=lambda c,fmts:interval([score(bf(f),fmts)-score((f,s,2,c),fmts) for s in SEEDS])
        gain=[score((f,s,2,'MULTI'),fresh[f])-score((f,s,2,'CYC'),fresh[f]) for s in SEEDS];pairs+=gain
        safe=interval([score((f,s,2,'MULTI'))-score((f,s,2,'CYC')) for s in SEEDS]);m=lost('MULTI',fresh[f])
        each[f]=dict(judged=True,formats=fresh[f],loss_MULTI=m,loss_CYC=lost('CYC',fresh[f]),limit=limit,holds=m['value']<=limit,gain=interval(gain),ABC_loss_CYC=abc,
            ABC_change=safe,safe=safe['value']>=-R['margin'],by_format={k:dict(MULTI=lost('MULTI',[k]),CYC=lost('CYC',[k])) for k in fresh[f]})
    judged=[v for v in each.values() if v['judged']]
    pooled=interval(pairs) if len(pairs)>1 else None
    beats=bool(pooled and pooled['value']>0 and pooled['low95']>0)
    verdict='NOT_JUDGED' if len(judged)<len(models) else 'WORKS' if beats and all(v['holds'] and v['safe'] for v in judged) else 'PARTLY' if beats else 'NO_GAIN'
    d['many']=dict(verdict=verdict,pooled_gain=pooled,models=each)

    # 3-5. scope, two team models, A/B/C
    two=lambda f,c,codes,bits=2:float(np.mean([score((f,s,bits,c),('ABC',),codes) for s in FROZEN]))
    each={}
    for f in TEAM:
        k,c,m=(two(f,x,OTHER) for x in ('K012','CYC','MIX'))
        each[f]=dict(K012=k,CYC=c,MIX=m,recovered=(m-k)/(c-k) if c>k else None,six_MIX=two(f,'MIX',CODES),six_CYC=two(f,'CYC',CODES),seeds_MIX=[score((f,s,2,'MIX')) for s in FROZEN])
    ok=[v['six_MIX']>=v['six_CYC']-R['margin'] for v in each.values()];bad=[v['recovered'] is not None and v['recovered']<R['mix_recovered_below'] for v in each.values()]
    d['mix']=dict(verdict='ENOUGH' if all(ok) else 'NOT_ENOUGH' if all(bad) else 'PARTLY',models=each)
    each={}
    for f in TEAM:
        lost=lambda s,bits,codes:score(bf(f),('ABC',),codes)-score((f,s,bits,'K012'),('ABC',),codes)
        extra=lambda bits:[lost(s,bits,OTHER)-lost(s,bits,('012',)) for s in FROZEN]
        each[f]=dict(extra_W3=float(np.mean(extra(3))),seeds_W3=extra(3),extra_W2=float(np.mean(extra(2))),loss012_W3=float(np.mean([lost(s,3,('012',)) for s in FROZEN])),
            new_loss_W3={k:float(np.mean([score(bf(f),[k])-score((f,s,3,'K012'),[k]) for s in FROZEN])) for k in fresh[f]})
    d['bits3']=dict(verdict='ALSO_AT_3_BITS' if any(v['extra_W3']>=R['extra_loss_at_3_bits'] for v in each.values()) else 'NOT_SEEN_AT_3_BITS',models=each)
    s=SEEDS[0];each={f:dict(LONG=score((f,s,2,'LONG')),CYC=score((f,s,2,'CYC'))) for f in TEAM}
    d['long']=dict(verdict='ENOUGH' if all(v['LONG']>=v['CYC']-R['margin'] for v in each.values()) else 'NOT_ENOUGH' if all(v['LONG']<v['CYC']-R['margin'] for v in each.values()) else 'PARTLY',models=each)

    p,m=d['public']['verdict'],d['many']['verdict']
    d['direction']='NARROW' if p=='NOT_SEEN' else 'OPEN' if p!='AFFECTED' or m=='NOT_JUDGED' else 'RECIPE' if m=='WORKS' else 'METHOD'

    # tables
    def free(k,v):
        """The token the model would write itself, without restricting it to the three symbols."""
        fmt,code=v.split('-');names=np.array(spec[family(k[0])][fmt]['labels']);top=bag[k].get(v+'-top')
        if top is None:return '',''
        return float(100*(top==names[spots(code)][y][:,None]).all(1).mean()),float(100*np.isin(top,names).mean())
    scores=[]
    for k,x in bag.items():
        for v in good[k]:
            a,b=free(k,v)
            scores.append(dict(family=k[0],seed=k[1],bits=k[2],calibration=k[3],view=v,joint=float(good[k][v].mean()),EN=float(100*(x[v][:,0].argmax(-1)==y).mean()),VI=float(100*(x[v][:,1].argmax(-1)==y).mean()),joint_free=a,valid=b))
    cells=[]
    for f,bits,c in dict.fromkeys((k[0],k[2],k[3]) for k in bag):
        runs=[k for k in bag if (k[0],k[2],k[3])==(f,bits,c)]
        for fmt in FORMATS:
            if f'{fmt}-012' not in good[runs[0]]:continue
            v=[score(k,(fmt,)) for k in runs];gap=per(bf(f),(fmt,))-np.mean([per(k,(fmt,)) for k in runs],0);lo,hi=np.percentile(gap[draws].mean(1),[2.5,97.5])
            z=[r for r in scores if (r['family'],r['bits'],r['calibration'])==(f,bits,c) and r['view'].startswith(fmt)]
            mean=lambda key:float(np.mean([r[key] for r in z])) if z[0][key]!='' else ''
            cells.append(dict(family=f,bits=bits,calibration=c,format=fmt,runs=len(runs),joint=float(np.mean(v)),lowest_seed=min(v),highest_seed=max(v),joint_012=float(np.mean([score(k,(fmt,),('012',)) for k in runs])),
                joint_other=float(np.mean([score(k,(fmt,),OTHER) for k in runs])),loss=float(gap.mean()),loss_low95=float(lo),loss_high95=float(hi),joint_free=mean('joint_free'),valid=mean('valid')))
    return d,cells,scores

SAY=dict(RECIPE='mô hình công khai cũng bị lỗi và đa ký hiệu giữ được nhãn chưa từng thấy. Hướng đi: bài phát hiện kèm cách dựng tập hiệu chuẩn.',
    METHOD='mô hình công khai cũng bị lỗi nhưng đa ký hiệu chưa đủ. Có căn cứ để làm bộ lượng tử hóa mới.',
    NARROW='mô hình công khai không bị lỗi rõ. Phát hiện chỉ đúng cho mô hình huấn luyện với một bảng mã, cần bàn lại mục tiêu.',
    OPEN='chưa kết luận được về mô hình công khai hoặc về nhãn mới. Không tự chọn hướng.')

def text(d,cells,shifts,g,metas):
    f1=lambda r:f"{r['value']:+.2f} [{r['low95']:+.1f}; {r['high95']:+.1f}]"
    out=['JointAcc %, trung bình 6 mã, 200 tiền đề của dev V6 đã mở, chỉ để sàng lọc. Tất cả dùng LoaQ-R.',
        'K012 = một mã, CYC = ba mã, MULTI = đa ký hiệu, MIX = một mã pha văn bản C4, LONG = C4 128 × 2.048 token. public = Qwen3-4B-Instruct gốc.','',
        f"{'mô hình':9}{'bit':>4} {'hiệu chuẩn':11}{'nhãn':5}{'lượt':>5}{'JointAcc':>9}{'thấp–cao theo seed':>20}{'mất so với BF16':>22}{'trả lời tự do':>14}{'chữ hợp lệ':>11}"]
    num=lambda v:f'{v:.1f}' if v!='' else '–'
    for r in cells:
        out.append(f"{r['family']:9}{r['bits']:4} {r['calibration']:11}{r['format']:5}{r['runs']:5}{r['joint']:9.2f}{r['lowest_seed']:12.1f}–{r['highest_seed']:.1f}   {r['loss']:8.2f} [{r['loss_low95']:.1f}; {r['loss_high95']:.1f}]{num(r['joint_free']):>12}{num(r['valid']):>11}")
    p=d['public'];out+=['',f"Câu 1. Mô hình công khai có bị lỗi không? {p['verdict']}"]
    if p['verdict']=='UNREADABLE':out.append(f"  BF16 chỉ đạt {g['public']['ABC']:.1f} trên A/B/C, dưới {R['gate_BF16']}. Đã bỏ 12 lượt.")
    else:out+=[f"  Ba mã giúp năm mã chưa hiệu chuẩn hơn mã 012: {f1(p['effect'])} điểm theo 4 seed (cần ≥ {R['public_effect_min']} và khoảng tin cậy trên 0).",f"  Còn cách BF16: một mã {f1(p['loss_K012'])}, ba mã {f1(p['loss_CYC'])}."]
    m=d['many'];out.append(f"Câu 2. Đa ký hiệu có giữ được nhãn chưa từng thấy không? {m['verdict']}")
    if m['pooled_gain']:out.append(f"  Hơn ba mã, ghép theo mô hình và seed: {f1(m['pooled_gain'])} điểm, {len(m['pooled_gain']['each'])} cặp.")
    for f,v in m['models'].items():
        if not v['judged']:out.append(f'  {f}: BF16 không đọc được nhãn mới, không chấm.');continue
        out.append(f"  {f}: nhãn mới còn mất {f1(v['loss_MULTI'])} (ba mã {f1(v['loss_CYC'])}), cho phép ≤ {v['limit']:.1f}: {'GIỮ TỐT' if v['holds'] else 'CHƯA ĐỦ'}. Trên A/B/C đổi {f1(v['ABC_change'])}: {'ĐẠT' if v['safe'] else 'KHÔNG ĐẠT'}. "
            +'; '.join(f"{k}: {b['CYC']['value']:.1f} → {b['MULTI']['value']:.1f}" for k,b in v['by_format'].items()))
    out.append(f"Câu 3. Pha văn bản thường vào tập một mã có đủ không? {d['mix']['verdict']}")
    for f,v in d['mix']['models'].items():out.append(f"  {f}: năm mã chưa hiệu chuẩn: một mã {v['K012']:.1f}, pha văn bản {v['MIX']:.1f}, ba mã {v['CYC']:.1f}. Trung bình 6 mã {v['six_MIX']:.1f} so với {v['six_CYC']:.1f}.")
    out.append(f"Câu 4. Lỗi có ở 3 bit không? {d['bits3']['verdict']}")
    for f,v in d['bits3']['models'].items():out.append(f"  {f}: phần mất thêm ở năm mã kia: 3 bit {v['extra_W3']:+.1f} ({', '.join(f'{x:+.1f}' for x in v['seeds_W3'])}), 2 bit {v['extra_W2']:+.1f}. Nhãn mới ở 3 bit mất "+', '.join(f'{k} {x:+.1f}' for k,x in v['new_loss_W3'].items())+'.')
    out.append(f"Câu 5. Văn bản thường đủ 262 nghìn token có đủ tốt không? {d['long']['verdict']}")
    for f,v in d['long']['models'].items():out.append(f"  {f}: {v['LONG']:.1f} so với ba mã {v['CYC']:.1f}.")
    out+=['','Kết quả phụ. Cộng ba con số lấy từ 32 tiền đề không cần nhãn, chấm trên 168 tiền đề còn lại:']
    for f,bits,c in dict.fromkeys((r['family'],r['bits'],r['calibration']) for r in shifts):
        z=[r for r in shifts if (r['family'],r['bits'],r['calibration'])==(f,bits,c)]
        if bits==2 and c!='LONG':out.append(f'  {f:8}{c:6}'+'; '.join(f"{k} {np.mean([r['raw'] for r in z if r['format']==k]):.1f} → {np.mean([r['shifted'] for r in z if r['format']==k]):.1f} (BF16 {np.mean([r['BF16'] for r in z if r['format']==k]):.1f})" for k in dict.fromkeys(r['format'] for r in z)))
    same={k:m for k,m in metas.items() if 'exact' in m}
    out+=['',f"Kết luận theo luật đã khóa: {d['direction']}: {SAY[d['direction']]}",f"Lặp lại logits cũ: {sum(m['exact'] for m in same.values())}/{len(same)} trùng từng bit"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder)
    g=gates(folder,uid)
    bag,metas=collect(folder,uid,readable(g))
    y=answers_y();n=len(y)//3
    draws=np.random.default_rng(C['bootstrap_seed']).integers(n,size=(C['bootstrap'],n),dtype=np.int32)
    d,cells,scores=analyze(bag,y,g,load(folder/'inputs/formats.json'),draws)
    d.update(BF16=g,scope='opened V6 dev, screening only');shifts=shift_rows(bag,y)
    t=folder/'tables'
    cost=[dict(job=k,**{x:round(m[x],4) if x in m else '' for x in ('quant_s','seconds','peak_mib','effective_bpw','tokens')}) for k,m in metas.items()]
    for name,rows in (('cells',cells),('scores',scores),('shift',shifts),('cost',cost)):write_rows(t/(name+'.csv'),rows)
    save(t/'decision.json',d)
    s=text(d,cells,shifts,g,metas)
    atomic(t/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);y=answers_y();out=[]
    for name,c in [('bf16-'+f,'') for f in MODELS]+[(job(*k),k[3]) for k in plan()]:
        if not (folder/f'jobs/{name}.json').is_file():continue
        x=read_job(folder,name,uid,views(c))[1]
        out.append(f'{name:24}'+'  '.join(f"{k} {np.mean([joint(x[f'{k}-{v}'],y).mean() for v in CODES]):.1f}" for k in FORMATS if f'{k}-012' in x))
    return out
