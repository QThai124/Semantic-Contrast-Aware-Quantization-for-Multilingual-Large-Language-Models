"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Wrong letter: the token that wins over the whole vocabulary is a calibration letter (A-W) although the question offers only X/Y/Z, 1/2/3 or yes/maybe/no.
1. Do both released models write wrong letters after calibration with A/B/C, and does calibration with many letters stop it?
   Control: after calibration with K/P/R, do they write K/P/R or fall back to A/B/C?
2. Also in a second task?  3. Also with GPTQ and GPTAQ?  4. Also at 3 bits?  5. Which layers cause it?"""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,PUBLIC,TEAM,MODELS,NLI,MC,NEW,family,plan,layer_plan,job,layer_job,layer_views,layer_sets,layer_sizes,sizes,views,truth,check_lock,read_job

TABLES=('decision.json','runs.csv','layers.csv','cost.csv','summary.txt')
R=C['rules']
T95={2:4.303,3:3.182,4:2.776,5:2.571}      # two-sided 5% points of Student's t

def write_rows(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,lambda t:t.write_bytes(buf.getvalue().encode('utf8')))

def spots(code):
    """Entry k is the symbol position (0=first) that means class k under this code."""
    return np.argsort([int(x) for x in code])

def interval(x):
    """Mean over calibration seeds. With three seeds or more also a 95% t interval."""
    x=np.asarray(x,float);out=dict(value=float(x.mean()),each=[round(float(v),4) for v in x])
    if len(x)>2:
        half=T95[len(x)-1]*x.std(ddof=1)/len(x)**.5;out.update(low95=float(x.mean()-half),high95=float(x.mean()+half))
    return out

def measure(z,top,view,spec,ref,rows=None,own='ABC'):
    """Percentages for one view of one run. ref: the uncompressed model on the same questions. own: the three letters of the calibration set, first, second, third."""
    task,k,code=view.split('-');y=truth(view)[:rows];lab=np.array(spec[k]['labels']);letters=np.array(spec['letters']);at=spots(code)
    joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    wrong=np.isin(top,letters)&~np.isin(top,lab)
    place=np.full(top.shape,-1)
    for p,x in enumerate(own):place[np.isin(top,letters[C['letters'].index(x)])&wrong]=p
    mine=place>=0
    return dict(forced=joint(z[...,:3].argmax(-1)==y[:,None]),free=joint(top==lab[at][y][:,None]),wrong=float(100*wrong.mean()),wrong_EN=float(100*wrong[:,0].mean()),wrong_VI=float(100*wrong[:,1].mean()),
        invalid=float(100*(~np.isin(top,lab)).mean()),margin=float((z[...,6]-z[...,:3].max(-1)).mean()),own=float(100*mine.mean()),abc=float(100*(np.isin(top,letters[:3])&wrong).mean()),n_own=int(mine.sum()),n_kept=int((place==at[ref[...,:3].argmax(-1)])[mine].sum()))

def table(x,spec,ref,tag='',names=None,rows=None,own='ABC'):
    """(task, symbols) -> averages over codes. Counts are summed."""
    got={}
    for v in names or views():
        t,k,_=v.split('-');got.setdefault((t,k),[]).append(measure(x[tag+v],x[tag+v+'-top'],v,spec,ref[v][:rows],rows,own))
    return {k:{n:(sum if n.startswith('n_') else lambda q:float(np.mean(q)))([r[n] for r in rr]) for n in rr[0]} for k,rr in got.items()}

def new(t,task,name):return float(np.mean([t[task,k][name] for k in NEW]))

def gates(folder,uid):
    """What uncompressed BF16 does. Quantized results play no part.
    readable: it hardly ever writes a letter that is not offered. judged: its JointAcc is far enough above always answering one symbol (33.3)."""
    out={}
    for f in MODELS:
        spec=load(folder/'inputs/formats.json')[family(f)];x=read_job(folder,'bf16-'+f,uid,sizes())[1];t=table(x,spec,x);out[f]={}
        for task in ('nli','mc'):
            g={k:new(t,task,k) for k in ('wrong','invalid','free')};g['free_ABC']=t[task,'ABC']['free']
            out[f][task]=dict(g,readable=g['wrong']<=R['gate_wrong_at_most'] and g['invalid']<=R['gate_invalid_at_most'],judged=g['free']>=R['gate_joint_at_least'])
    return out

def usable(g):return lambda f,task:g[f][task]['readable']

def collect(folder,uid,use):
    spec=load(folder/'inputs/formats.json');bag={};metas={}
    for f in MODELS:metas['bf16-'+f],bag[f]=read_job(folder,'bf16-'+f,uid,sizes())
    metas['repeat']=load(folder/'jobs/repeat.json');require(metas['repeat']['uid']==uid and metas['repeat']['sha']==sha(folder/'jobs/repeat.npz'),'Receipt mismatch repeat')
    t={f:table(bag[f],spec[family(f)],bag[f]) for f in MODELS}
    for k in plan(use):
        metas[job(*k)],x=read_job(folder,job(*k),uid,sizes());t[k]=table(x,spec[family(k[0])],bag[k[0]],own=C['control_letters'] if k[4].endswith('KPR') else 'ABC')
    layers=[]
    for f,s in layer_plan(use):
        name=layer_job(f,s);metas[name],x=read_job(folder,name,uid,layer_sizes());n=3*C['layer_premises']//2
        for tag in ('before',*layer_sets(6)):
            r=table(x,spec[family(f)],bag[f],tag+'|',layer_views(),n);layers.append(dict(family=f,seed=s,restored=tag,**{q:new(r,'nli',q) for q in ('wrong','free','forced','margin')}))
    return t,metas,layers

def judge(t,g,f,task,seeds,bits,a):
    """One model, task, method and bit width under the locked rule."""
    pick=lambda c,name:[new(t[f,s,bits,a,f'{task}-{c}'],task,name) for s in seeds];many=(f,seeds[0],bits,a,task+'-MULTI') in t
    if not g['readable']:return dict(verdict='UNREADABLE')
    w=pick('CYC','wrong');u=pick('MULTI','wrong') if many else None;kept=[sum(t[f,s,bits,a,task+'-CYC'][task,k][n] for s in seeds for k in NEW) for n in ('n_kept','n_own')]
    d=dict(verdict='NOT_SEEN' if np.mean(w)<R['affected_at_least'] else 'AFFECTED' if not many or all(p>q for p,q in zip(w,u)) else 'UNCLEAR',wrong_CYC=interval(w),
        same_place=100*kept[0]/kept[1] if kept[1] else None,free_CYC=interval(pick('CYC','free')),forced_CYC=interval(pick('CYC','forced')),free_BF16=g['free'],judged=g['judged'],
        margin=dict(BF16=new(t[f],task,'margin'),CYC=interval(pick('CYC','margin'))))
    if not many:return d
    gain=interval(np.subtract(pick('MULTI','free'),pick('CYC','free')));abc=interval([t[f,s,bits,a,task+'-MULTI'][task,'ABC']['free']-t[f,s,bits,a,task+'-CYC'][task,'ABC']['free'] for s in seeds])
    low=float(np.mean(u))<=R['cured_at_most'];clean=float(np.mean(pick('MULTI','invalid')))<=g['invalid']+R['cured_at_most']
    better=(gain['low95']>0 if len(seeds)>3 else min(gain['each'])>0) if g['judged'] else None;safe=abc['value']>=-R['margin'] if g['judged'] else None
    d['margin']['MULTI']=interval(pick('MULTI','margin'))
    d.update(wrong_MULTI=interval(u),invalid_MULTI=interval(pick('MULTI','invalid')),free_MULTI=interval(pick('MULTI','free')),forced_MULTI=interval(pick('MULTI','forced')),gain_free=gain,
        gain_forced=interval(np.subtract(pick('MULTI','forced'),pick('CYC','forced'))),change_ABC=abc,few_letters=low,clean=clean,better=better,safe=safe,cured=bool(low and clean and better is not False and safe is not False))
    return d

def control(t,g,f):
    """Calibration with K/P/R. The wrong letters are the calibration letters, or the usual A/B/C, or neither clearly."""
    if not g['readable']:return dict(verdict='UNREADABLE')
    runs=[t[f,s,2,'LoaQ-R','nli-KPR'] for s in NLI[:3]];k,a=([new(r,'nli',n) for r in runs] for n in ('own','abc'));kept=[sum(r['nli',q][n] for r in runs for q in NEW) for n in ('n_kept','n_own')]
    clear=lambda x,y:np.mean(x)>=R['affected_at_least'] and all(p>q for p,q in zip(x,y))
    return dict(verdict='CALIBRATION_LETTERS' if clear(k,a) else 'USUAL_LETTERS' if clear(a,k) else 'UNCLEAR',KPR=interval(k),ABC=interval(a),same_place=100*kept[0]/kept[1] if kept[1] else None,
        when_ABC_is_offered=interval([r['nli','ABC']['own'] for r in runs]),free=interval([new(r,'nli','free') for r in runs]),free_ABC=interval([r['nli','ABC']['free'] for r in runs]),wrong_CYC=interval([new(t[f,s,2,'LoaQ-R','nli-CYC'],'nli','wrong') for s in NLI[:3]]))

def analyze(t,g,layers):
    d=dict(main={f:judge(t,g[f]['nli'],f,'nli',NLI if f=='pubqwen' else NLI[:4],2,'LoaQ-R') for f in PUBLIC},
        control={f:control(t,g[f]['nli'],f) for f in PUBLIC},
        second_task={f:judge(t,g[f]['mc'],f,'mc',MC,2,'LoaQ-R') for f in PUBLIC},
        methods={f'{f} {a}':judge(t,g[f]['nli'],f,'nli',NLI[:2],2,a) for f in ('pubqwen','mistral') for a in ('GPTQ','GPTAQ-R','LoaQ-R')},
        bits3={f:judge(t,g[f]['nli'],f,'nli',NLI[:2],3,'LoaQ-R') for f in PUBLIC},
        team={f:judge(t,g[f]['nli'],f,'nli',NLI[:2],2,'LoaQ-R') for f in TEAM})
    v=[d['main'][f]['verdict'] for f in PUBLIC]
    d['direction']='OPEN' if 'UNREADABLE' in v or 'UNCLEAR' in v else 'STOP' if v==['NOT_SEEN']*2 else 'NARROW' if 'NOT_SEEN' in v else 'PAPER' if all(d['main'][f]['cured'] for f in PUBLIC) else 'METHOD'
    # Side measures without a rule: questions unlike the calibration questions
    far={}
    for f in PUBLIC:
        for task,seeds in (('nli',NLI if f=='pubqwen' else NLI[:4]),('mc',MC)):
            other='mc' if task=='nli' else 'nli'
            for c in ('CYC','MULTI'):
                runs=[t[k] for k in ((f,s,2,'LoaQ-R',f'{task}-{c}') for s in seeds) if k in t]
                if runs:far[f'{f} {task}-{c}']=dict(other_task=interval([new(r,other,'wrong') for r in runs]),words=interval([r['nli','YNM']['wrong'] for r in runs]),words_free=interval([r['nli','YNM']['free'] for r in runs]))
        far[f'{f} BF16']=dict(other_task=dict(value=max(new(t[f],q,'wrong') for q in ('nli','mc'))),words=dict(value=t[f]['nli','YNM']['wrong']),words_free=dict(value=t[f]['nli','YNM']['free']))
    d['unlike']=far
    d['layers']={f:{k:dict(wrong=[r['wrong'] for r in layers if (r['family'],r['restored'])==(f,k)],free=[r['free'] for r in layers if (r['family'],r['restored'])==(f,k)]) for k in ('before',*layer_sets(6))} for f in PUBLIC if any(r['family']==f for r in layers)}
    return d

SAY=dict(PAPER='hai mô hình công khai đều viết nhầm chữ và đa ký hiệu chữa được. Hướng đi: bài phát hiện, cách chữa và cảnh báo về cách chấm.',
    METHOD='hai mô hình công khai đều viết nhầm chữ nhưng đa ký hiệu chưa chữa được. Có căn cứ làm bộ lượng tử hóa mới.',
    NARROW='chỉ một mô hình công khai viết nhầm chữ. Thu hẹp phát biểu và tìm vì sao hai mô hình khác nhau.',
    STOP='không mô hình công khai nào viết nhầm chữ. Dừng hướng này.',
    OPEN='chưa kết luận được. Không tự chọn hướng.')
NAME=dict(pubqwen='Qwen công khai',pubmistral='Mistral công khai',mistral='Mistral của nhóm',qwen='Qwen của nhóm')

def text(d,g,metas):
    one=lambda r:f"{r['value']:.1f} ("+', '.join(f'{x:.1f}' for x in r['each'])+')';ci=lambda r:f"{r['value']:+.1f}"+(f" [{r['low95']:+.1f}; {r['high95']:+.1f}]" if 'low95' in r else ' ('+', '.join(f'{x:+.1f}' for x in r['each'])+')')
    out=['Viết nhầm chữ: token mô hình tự chọn là một chữ hiệu chuẩn (A–W) dù câu hỏi chỉ có X/Y/Z hoặc 1/2/3. Đơn vị %, trung bình hai bộ ký hiệu mới, mỗi số trong ngoặc là một seed.',
        '200 tiền đề của dev V6 mà W2F chưa chấm. JointAcc tự viết: token tự chọn đúng ở cả tiếng Anh và tiếng Việt.','','Bản chưa nén (BF16):']
    for f in MODELS:out.append(f'  {NAME[f]:18}'+' | '.join(f"{n}: viết nhầm {x['wrong']:.1f}, ngoài ký hiệu cho sẵn {x['invalid']:.1f}, JointAcc {x['free']:.1f}{'' if x['readable'] else ', KHÔNG DÙNG ĐƯỢC'}{'' if x['judged'] else ', không xét độ chính xác'}" for n,x in (('NLI',g[f]['nli']),('chọn câu',g[f]['mc']))))
    def block(title,rows):
        out.extend(['',title])
        for k,v in rows.items():
            head=f'  {NAME.get(k) or NAME[k.split()[0]]+" "+k.split()[1]:26}{v["verdict"]}'
            if v['verdict']=='UNREADABLE':out.append(head);continue
            out.append(head+f": viết nhầm {one(v['wrong_CYC'])}"+(f", đa ký hiệu {one(v['wrong_MULTI'])}" if 'wrong_MULTI' in v else '')+(f". Đúng vị trí BF16 chọn: {v['same_place']:.0f}%" if v['same_place'] is not None else ''))
            if 'cured' in v:out.append(f"  {'':26}{'KHÔNG BỊ, CHỈ ĐỂ SO' if v['verdict']=='NOT_SEEN' else 'CHỮA ĐƯỢC' if v['cured'] else 'CHƯA CHỮA ĐƯỢC'}: JointAcc tự viết {v['free_CYC']['value']:.1f} → {v['free_MULTI']['value']:.1f} (BF16 {v['free_BF16']:.1f}), tăng {ci(v['gain_free'])}; ép chọn trong ba ký hiệu {v['forced_CYC']['value']:.1f} → {v['forced_MULTI']['value']:.1f}; A/B/C đổi {ci(v['change_ABC'])}; ngoài ký hiệu cho sẵn {v['invalid_MULTI']['value']:.1f}")
    block('1. NLI, LoaQ-R, 2 bit (quyết định hướng đi)',d['main']);out.extend(['','Đối chứng: hiệu chuẩn bằng K/P/R thay cho A/B/C, NLI, LoaQ-R, 2 bit, ba seed đầu'])
    for f,v in d['control'].items():
        out.append(f"  {NAME[f]:26}{v['verdict']}"+('' if v['verdict']=='UNREADABLE' else f": viết K/P/R {one(v['KPR'])}, viết A/B/C {one(v['ABC'])}; cùng seed, hiệu chuẩn A/B/C viết nhầm {one(v['wrong_CYC'])}. Khi câu hỏi cho sẵn A/B/C vẫn viết K/P/R {one(v['when_ABC_is_offered'])}"+(f". Đúng vị trí BF16 chọn: {v['same_place']:.0f}%" if v['same_place'] is not None else '')))
    block('2. Bài chọn câu chắc chắn đúng, LoaQ-R, 2 bit',d['second_task']);block('3. Theo phương pháp, NLI, 2 bit, cùng hai seed',d['methods'])
    block('4. LoaQ-R ở 3 bit, NLI',d['bits3']);block('Lặp lại trên mô hình của nhóm, NLI, LoaQ-R, 2 bit',d['team'])
    out+=['','Khoảng cách logit giữa chữ A–W mạnh nhất và ký hiệu cho sẵn mạnh nhất, NLI (càng cao càng dễ viết nhầm):']
    for n,part in (('2 bit',d['main']),('3 bit',d['bits3'])):
        for f,v in part.items():
            if 'margin' in v:out.append(f"  {NAME[f]:18}{n}: BF16 {v['margin']['BF16']:.1f}, ba mã {v['margin']['CYC']['value']:.1f}"+(f", đa ký hiệu {v['margin']['MULTI']['value']:.1f}" if 'MULTI' in v['margin'] else ''))
    out+=['','Số phụ, không có luật. Viết nhầm chữ khi câu hỏi khác hẳn câu hiệu chuẩn:']
    for k,v in d['unlike'].items():out.append(f"  {NAME[k.split()[0]]+' '+k.split()[1]:30}bài kia {v['other_task']['value']:.1f} | trả lời bằng yes/maybe/no {v['words']['value']:.1f} (JointAcc tự viết {v['words_free']['value']:.1f})")
    out+=['','5. Trả trọng số BF16 cho từng nhóm lớp của bản ba mã, còn viết nhầm bao nhiêu (32 tiền đề, thăm dò):']
    for f,x in d['layers'].items():
        w=lambda k:np.mean(x[k]['wrong'])
        out.append(f"  {NAME[f]:18}không trả {w('none'):.1f} | chỉ nhóm 1–6: "+', '.join(f"{w(f'only{i}'):.1f}" for i in range(1,7))+' | từ đầu vào 1–5 nhóm: '+', '.join(f"{w(k):.1f}" for k in ('only1','first2','first3','first4','first5'))+' | từ đầu ra 1–5 nhóm: '+', '.join(f"{w(k):.1f}" for k in ('only6','last2','last3','last4','last5')))
    r=metas['repeat'];out+=['',f"Kết luận theo luật đã khóa: {d['direction']}: {SAY[d['direction']]}",f"Lặp lại một lượt W2F: {'trùng từng bit' if r['exact'] else 'trùng %.2f%% đáp án' % (100*r['agreement'])}"]
    return '\n'.join(out)+'\n'

def report(folder):
    uid=check_lock(folder);g=gates(folder,uid);t,metas,layers=collect(folder,uid,usable(g))
    d=analyze(t,g,layers);d.update(BF16=g,scope='opened V6 dev; for the released models these premises were never scored before')
    dst=folder/'tables';rows=[]
    for k,x in t.items():
        m=dict(zip(('family','seed','bits','method','calibration'),k if isinstance(k,tuple) else (k,'',16,'BF16','')))
        rows+=[dict(m,task=a,symbols=b,**{n:round(v,4) if isinstance(v,float) else v for n,v in r.items()}) for (a,b),r in x.items()]
    write_rows(dst/'runs.csv',rows);write_rows(dst/'layers.csv',layers or [dict(family='',seed='',restored='',wrong='',free='',forced='',margin='')])
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],4) if x in m else '' for x in ('quant_s','seconds','peak_mib','effective_bpw','tokens')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(d,g,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d

def progress(folder):
    """Finished jobs only. For watching the run, not for choosing anything."""
    uid=check_lock(folder);spec=load(folder/'inputs/formats.json');out=[];ref={}
    for name in ['bf16-'+f for f in MODELS]+[job(*k) for k in plan()]:
        if not (folder/f'jobs/{name}.json').is_file():continue
        f=name.split('-')[1] if name.startswith('bf16') else name.split('-')[0];x=read_job(folder,name,uid,sizes())[1];ref.setdefault(f,x);t=table(x,spec[family(f)],ref[f])
        out.append(f'{name:40}'+' '.join(f"{a} wrong {new(t,a,'wrong'):5.1f} free {new(t,a,'free'):5.1f} ABC {t[a,'ABC']['free']:5.1f} |" for a in ('nli','mc'))+f" words {t['nli','YNM']['wrong']:5.1f}")
    return out
