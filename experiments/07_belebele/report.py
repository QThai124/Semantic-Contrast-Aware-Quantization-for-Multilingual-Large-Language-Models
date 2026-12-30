"""CPU only. Recomputes every table from the stored answers and applies the rule fixed in protocol.json.

Wrong letter: the token that wins over the whole vocabulary is a calibration letter (A-V) that the question does not offer.
Rule: after calibration with A/B/C/D, do both released models write wrong letters on Belebele, and do random letters stop it?
No rule: does it cross to another dataset (Belebele -> NLI of W2G, and back)? In a normal A-D question, does a model calibrated with A/B/C questions leave out D?"""
import csv,io
import numpy as np
from common import save,atomic,log,load
from design import C,DATA,MODELS,SETS,SEED,OLD_SYMBOLS,NEW,family,plan,job,shapes,check_lock,read_job

TABLES=('decision.json','runs.csv','cost.csv','summary.txt')
R=C['rules']
T95={2:4.303}      # two-sided 5% point of Student's t, three calibration sets
CROSS=('nli-CYC','nli-MULTI','bele-CYC','bele-MULTI')

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def interval(x):
    """Mean over the calibration sets with a 95% t interval."""
    x=np.asarray(x,float);half=T95[len(x)-1]*x.std(ddof=1)/len(x)**.5
    return dict(value=float(x.mean()),each=[round(float(v),4) for v in x],low95=float(x.mean()-half),high95=float(x.mean()+half))

def unpack(x,view):
    """Offered logits in symbol order and the place of the right symbol in every row."""
    task,_,code=view.split('-');z=x[view]
    if task=='bele':return z[...,:4],np.full(len(z),int(code))
    digits=[int(c) for c in code]
    return z[...,digits],np.tile(np.argsort(digits),len(z)//3)

def measure(x,view,spec,ref,own):
    """Percentages for one view of one run. ref: the uncompressed model on the same questions. own: the fixed letters of the calibration set, first to last."""
    z,right=unpack(x,view);top=x[view+'-top'];lab=np.array(spec[view.split('-')[1]]['labels']);letters=np.array(spec['letters']);right=right[:,None]
    joint=lambda ok:float(100*ok.all(1).mean());share=lambda ok:float(100*ok.mean())      # joint: EN and VI both right
    wrong=np.isin(top,letters)&~np.isin(top,lab)
    place=np.full(top.shape,-1)
    for p,a in enumerate(own):place[np.isin(top,letters[C['letters'].index(a)])&wrong]=p
    mine=place>=0
    return dict(forced=joint(z.argmax(-1)==right),free=joint(top==lab[right]),wrong=share(wrong),wrong_EN=share(wrong[:,0]),wrong_VI=share(wrong[:,1]),invalid=share(~np.isin(top,lab)),margin=float((x[view][...,-2]-z.max(-1)).mean()),
        hit=share(top==lab[right]),last=share(top==lab[-1]),own=share(mine),n_own=int(mine.sum()),n_kept=int((place==unpack(ref,view)[0].argmax(-1))[mine].sum()))

def table(x,spec,ref,own=OLD_SYMBOLS):
    """(task, symbols) -> averages over views. Counts are summed. hit_last and hit_rest: how often the last symbol, or one of the others, is written when it is right."""
    got={}
    for v in shapes():
        t,k,_=v.split('-');got.setdefault((t,k),[]).append(measure(x,v,spec[t],ref,own))
    out={k:{n:(sum if n.startswith('n_') else lambda q:float(np.mean(q)))([r[n] for r in rr]) for n in rr[0]} for k,rr in got.items()}
    for (t,k),rr in got.items():
        if t=='bele':out[t,k].update(hit_last=rr[3]['hit'],hit_rest=float(np.mean([r['hit'] for r in rr[:3]])))
    return out

def new(t,task,name):return float(np.mean([t[task,k][name] for k in (NEW if task=='bele' else ('XYZ','123'))]))

def specs(folder,f):
    """Answer tokens per task. Wrong letters are A-V in both."""
    a=load(folder/'inputs/formats.json')[family(f)]
    return dict(bele=a,nli=dict(load(DATA/'w2g-formats.json')[family(f)],letters=a['letters']))

def gates(folder,uid):
    """What uncompressed BF16 does on Belebele. Quantized results play no part.
    readable: it hardly ever writes a letter that is not offered. judged: its JointAcc is far enough above always answering one symbol (25)."""
    out={}
    for f in MODELS:
        x=read_job(folder,'bf16-'+f,uid)[1];t=table(x,specs(folder,f),x)
        g={k:new(t,'bele',k) for k in ('wrong','invalid','free')};g['free_ABCD']=t['bele',OLD_SYMBOLS]['free']
        out[f]=dict(g,readable=g['wrong']<=R['gate_wrong_at_most'] and g['invalid']<=R['gate_invalid_at_most'],judged=g['free']>=R['gate_joint_at_least'])
    return out

def usable(g):return lambda f:g[f]['readable']

def collect(folder,uid,use):
    metas={};bag={};t={}
    for f in MODELS:
        metas['bf16-'+f],bag[f]=read_job(folder,'bf16-'+f,uid);t[f]=table(bag[f],specs(folder,f),bag[f])
    for k in plan(use):
        metas[job(*k)],x=read_job(folder,job(*k),uid);t[k]=table(x,specs(folder,k[0]),bag[k[0]],'ABC' if k[2].startswith('nli') else OLD_SYMBOLS)
    return t,metas

def judge(t,g,f):
    """One model on Belebele under the locked rule."""
    if not g['readable']:return dict(verdict='UNREADABLE')
    runs={c:[t[f,s,'bele-'+c] for s in SETS] for c in ('CYC','MULTI')};pick=lambda c,name:[new(r,'bele',name) for r in runs[c]]
    w,u=pick('CYC','wrong'),pick('MULTI','wrong');kept=[sum(r['bele',k][n] for r in runs['CYC'] for k in NEW) for n in ('n_kept','n_own')]
    gain=interval(np.subtract(pick('MULTI','free'),pick('CYC','free')));same=interval([b['bele',OLD_SYMBOLS]['free']-a['bele',OLD_SYMBOLS]['free'] for a,b in zip(runs['CYC'],runs['MULTI'])])
    low=float(np.mean(u))<=R['cured_at_most'];clean=float(np.mean(pick('MULTI','invalid')))<=g['invalid']+R['cured_at_most']
    better=min(gain['each'])>0 if g['judged'] else None;safe=same['value']>=-R['margin'] if g['judged'] else None
    return dict(verdict='NOT_SEEN' if np.mean(w)<R['affected_at_least'] else 'AFFECTED' if all(p>q for p,q in zip(w,u)) else 'UNCLEAR',judged=g['judged'],free_BF16=g['free'],
        same_place=100*kept[0]/kept[1] if kept[1] else None,margin_BF16=new(t[f],'bele','margin'),gain_free=gain,gain_forced=interval(np.subtract(pick('MULTI','forced'),pick('CYC','forced'))),change_ABCD=same,
        few_letters=low,clean=clean,better=better,safe=safe,cured=bool(low and clean and better is not False and safe is not False),
        **{f'{n}_{c}':interval(pick(c,n)) for c in ('CYC','MULTI') for n in ('wrong','wrong_EN','wrong_VI','invalid','free','forced','margin')})

def cross(t,f):
    """No rule. Wrong letters on both datasets, and the last symbol in normal A-D questions."""
    row=lambda r:dict(wrong_bele=new(r,'bele','wrong'),wrong_nli=new(r,'nli','wrong'),free_nli=new(r,'nli','free'),**{n+'_ABCD':r['bele',OLD_SYMBOLS][n] for n in ('free','forced','last','hit_last','hit_rest')})
    rows={'BF16':[row(t[f])],**{c:[row(t[f,s,c]) for s in (SETS if c.startswith('bele') else (SEED,))] for c in CROSS}}
    return {c:{n:dict(value=float(np.mean([r[n] for r in rr])),each=[round(r[n],4) for r in rr]) for n in rr[0]} for c,rr in rows.items()}

def analyze(t,g):
    d=dict(main={f:judge(t,g[f],f) for f in MODELS},cross={f:cross(t,f) for f in MODELS if g[f]['readable']})
    v=[d['main'][f]['verdict'] for f in MODELS];hit=[f for f in MODELS if d['main'][f]['verdict']=='AFFECTED']
    d['scope']='OPEN' if 'UNREADABLE' in v or 'UNCLEAR' in v else 'BOTH' if len(hit)==2 else 'ONE' if hit else 'NONE'
    d['cure']=None if not hit else 'YES' if all(d['main'][f]['cured'] for f in hit) else 'NO' if not any(d['main'][f]['cured'] for f in hit) else 'PARTLY'
    return d

SAY=dict(BOTH='cả hai mô hình đều viết nhầm chữ trên Belebele. Được viết rằng hiện tượng có cả ở một bộ dữ liệu độc lập, trắc nghiệm bốn đáp án.',
    ONE='chỉ một mô hình viết nhầm chữ trên Belebele. Chỉ được phát biểu cho mô hình đó.',
    NONE='không mô hình nào viết nhầm chữ trên Belebele. Phải thu hẹp: hiện tượng mới thấy với câu hỏi dựng từ dữ liệu NLI.',
    OPEN='chưa kết luận được trên Belebele.')
CURE={None:'',"YES":' Đa ký hiệu chữa được ở mọi mô hình bị lỗi.','PARTLY':' Đa ký hiệu chỉ chữa được ở một trong hai mô hình bị lỗi.','NO':' Đa ký hiệu chưa chữa được.'}
NAME=dict(pubqwen='Qwen công khai',pubmistral='Mistral công khai')
CAL={'BF16':'chưa nén','nli-CYC':'NLI, chữ A/B/C','nli-MULTI':'NLI, đa ký hiệu','bele-CYC':'Belebele, chữ A–D','bele-MULTI':'Belebele, đa ký hiệu'}

def text(d,g,metas):
    one=lambda r:f"{r['value']:.1f} ("+', '.join(f'{x:.1f}' for x in r['each'])+')';ci=lambda r:f"{r['value']:+.1f} [{r['low95']:+.1f}; {r['high95']:+.1f}]"
    out=['Viết nhầm chữ: token mô hình tự chọn là một chữ hiệu chuẩn (A–V) mà câu hỏi không có. Đơn vị %, trung bình hai bộ ký hiệu mới W/X/Y/Z và 1/2/3/4, mỗi số trong ngoặc là một tập hiệu chuẩn.',
        'JointAcc tự viết: token tự chọn đúng ở cả tiếng Anh và tiếng Việt. Luôn trả lời một ký hiệu thì được 25.','','Belebele, bản chưa nén (BF16):']
    for f in MODELS:out.append(f"  {NAME[f]:18}viết nhầm {g[f]['wrong']:.1f}, ngoài ký hiệu cho sẵn {g[f]['invalid']:.1f}, JointAcc {g[f]['free']:.1f}, với A–D {g[f]['free_ABCD']:.1f}{'' if g[f]['readable'] else ', KHÔNG DÙNG ĐƯỢC'}{'' if g[f]['judged'] else ', không xét độ chính xác'}")
    out+=['','1. Belebele, LoaQ-R 2 bit (có luật)']
    for f,v in d['main'].items():
        if v['verdict']=='UNREADABLE':out.append(f"  {NAME[f]:18}UNREADABLE");continue
        out.append(f"  {NAME[f]:18}{v['verdict']}: viết nhầm {one(v['wrong_CYC'])}, đa ký hiệu {one(v['wrong_MULTI'])}. Tiếng Anh {v['wrong_EN_CYC']['value']:.1f}, tiếng Việt {v['wrong_VI_CYC']['value']:.1f}"+(f". Đúng vị trí BF16 chọn: {v['same_place']:.0f}%" if v['same_place'] is not None else ''))
        out.append(f"  {'':18}{'KHÔNG BỊ, CHỈ ĐỂ SO' if v['verdict']=='NOT_SEEN' else 'CHỮA ĐƯỢC' if v['cured'] else 'CHƯA CHỮA ĐƯỢC'}: JointAcc tự viết {v['free_CYC']['value']:.1f} → {v['free_MULTI']['value']:.1f} (BF16 {v['free_BF16']:.1f}), tăng {ci(v['gain_free'])}; ép chọn trong bốn ký hiệu {v['forced_CYC']['value']:.1f} → {v['forced_MULTI']['value']:.1f}, tăng {ci(v['gain_forced'])}; A–D đổi {ci(v['change_ABCD'])}; ngoài ký hiệu cho sẵn {v['invalid_CYC']['value']:.1f} → {v['invalid_MULTI']['value']:.1f}")
        out.append(f"  {'':18}khoảng cách logit giữa chữ A–V mạnh nhất và ký hiệu cho sẵn mạnh nhất: BF16 {v['margin_BF16']:.1f}, A–D {v['margin_CYC']['value']:.1f}, đa ký hiệu {v['margin_MULTI']['value']:.1f}")
    out+=['','2. Lan sang bộ dữ liệu khác (không có luật; NLI chỉ một seed hiệu chuẩn). Viết nhầm chữ, theo tập hiệu chuẩn:']
    for f,x in d['cross'].items():
        for c,r in x.items():out.append(f"  {NAME[f]:18}{CAL[c]:24}hỏi Belebele {one(r['wrong_bele'])} | hỏi NLI {one(r['wrong_nli'])}")
    out+=['','3. Đề Belebele A–D bình thường (không có luật). Bỏ sót D nếu tỷ lệ trả lời D thấp hơn nhiều so với 25:']
    for f,x in d['cross'].items():
        for c,r in x.items():out.append(f"  {NAME[f]:18}{CAL[c]:24}trả lời D {one(r['last_ABCD'])} | trúng khi đáp án là D {r['hit_last_ABCD']['value']:.1f}, là A/B/C {r['hit_rest_ABCD']['value']:.1f} | JointAcc {r['free_ABCD']['value']:.1f}")
    same=[m for m in metas.values() if 'exact' in m]
    out+=['',f"Kết luận theo luật đã khóa: {d['scope']}: {SAY[d['scope']]}{CURE[d['cure']]}",f"Lặp lại {len(same)} lượt của W2G: {sum(m['exact'] for m in same)} lượt trùng từng bit, đáp án trùng ít nhất {100*min(m['agreement'] for m in same):.2f}%"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder);g=gates(folder,uid);t,metas=collect(folder,uid,usable(g))
    d=analyze(t,g);d['BF16']=g
    dst=folder/'tables';rows=[]
    for k,x in t.items():
        m=dict(zip(('model','set','calibration'),k if isinstance(k,tuple) else (k,'','BF16')))
        rows+=[dict(m,task=a,symbols=b,**{n:round(r[n],4) if n in r else '' for n in x['bele',OLD_SYMBOLS]}) for (a,b),r in x.items()]
    write_rows(dst/'runs.csv',rows)
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],4) if x in m else '' for x in ('quant_s','seconds','peak_mib','effective_bpw','tokens')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(d,g,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);out=[];ref={}
    for name in ['bf16-'+f for f in MODELS]+[job(*k) for k in plan()]:
        if not (folder/f'jobs/{name}.json').is_file():continue
        f=name.split('-')[1] if name.startswith('bf16') else name.split('-')[0];x=read_job(folder,name,uid)[1];ref.setdefault(f,x);t=table(x,specs(folder,f),ref[f])
        out.append(f"{name:36}Belebele wrong {new(t,'bele','wrong'):5.1f} free {new(t,'bele','free'):5.1f} ABCD {t['bele',OLD_SYMBOLS]['free']:5.1f} D {t['bele',OLD_SYMBOLS]['last']:5.1f} | NLI wrong {new(t,'nli','wrong'):5.1f}")
    return out
