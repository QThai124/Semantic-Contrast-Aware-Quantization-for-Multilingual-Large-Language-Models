"""CPU only. Recomputes every table from the stored answers and applies the rules fixed in protocol.json.

Everything here is calibrated with shuffled letters unless a column says otherwise. The new runs are compared with stored runs on the same calibration sets.
1. Both against LoaQ-R: does tuning the scales with the ACBQ loss give more right answers, without strays?
2. LoaQ-R with three times as many shuffled questions against LoaQ-R with the usual number (Qwen3-4B only).
3. ACBQ-S against ACBQ-R and LoaQ-R: was ACBQ-R held back by its steps, and does that change the order of the methods?
Stop rule: after the first calibration set on Qwen3-4B, Both must be clean and ahead of LoaQ-R."""
import csv,io
import numpy as np
from common import save,atomic,log,load,require,sha
from design import C,FACTORS,MODELS,SEEDS,NEW,CODES,W2G,family,plan,first_stage,before,job,views,truth,reference,repeats,check_lock,read_job

FIRST=('first.json','first.txt')
TABLES=('decision.json','runs.csv','why.csv','cost.csv','summary.txt')
R=C['rules'];KIND3=('ABC',*NEW)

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

def like(z,ref):
    """Correlation with the uncompressed model of the three option scores, after removing any constant liking for one option. No label is used."""
    f=lambda a:(lambda y:y-y.mean(0,keepdims=True))(a-a.mean(-1,keepdims=True));a,b=(f(q[...,:3].astype(float)) for q in (z,ref))
    d=float(np.sqrt((a**2).sum()*(b**2).sum()));return float((a*b).sum())/d if d else 0.

def measure(z,top,view,spec,ref):
    """Percentages for one view of one run, as in W2G and W2I. ref: the uncompressed model on the same questions."""
    _,k,code=view.split('-');y=truth(view);lab=np.array(spec[k]['labels']);letters=np.array(spec['letters']);at=spots(code);joint=lambda ok:float(100*ok.all(1).mean())      # EN and VI both right
    said=z[...,:3].argmax(-1);return dict(wrong=float(100*(np.isin(top,letters)&~np.isin(top,lab)).mean()),stray=float(100*(~np.isin(top,lab)).mean()),free=joint(top==lab[at][y][:,None]),forced=joint(said==y[:,None]),neutral=float(100*(said==1).mean()),like=like(z,ref))

def table(x,spec,ref):
    """symbols -> averages over the label codes."""
    out={}
    for k in (*KIND3,'YNM'):
        rr=[measure(x[v],x[v+'-top'],v,spec,ref[v]) for v in views() if v.split('-')[1]==k];out[k]={n:float(np.mean([r[n] for r in rr])) for n in rr[0]}
    return out

def new(t,name):return float(np.mean([t[k][name] for k in NEW]))
def three(t,name):return float(np.mean([t[k][name] for k in KIND3]))

def collect(folder,uid,spec,runs=None):
    """Tables per run: (model, seed, method, calibration), or the model name for the uncompressed model."""
    t={};metas={};left={}
    for f in MODELS:
        s=spec[family(f)];ref=reference('bf16-'+f);t[f]=table(ref,s,ref)
        for key in before():
            if key[0]==f:t[key]=table(reference(job(*key)),s,ref)
        for key in runs or plan():
            if key[0]==f:
                metas[job(*key)],x=read_job(folder,job(*key),uid);left[key]={k:x['why|'+k] for k in FACTORS}
                if not repeats(key):t[key]=table(x,s,ref)
    return t,metas,left

def each(t,f,a,k,g,seeds=SEEDS):return [g(t[f,s,a,k]) for s in seeds]
wrong,stray,strayABC,free,abc,score=(lambda r:new(r,'wrong')),(lambda r:new(r,'stray')),(lambda r:r['ABC']['stray']),(lambda r:new(r,'free')),(lambda r:r['ABC']['free']),(lambda r:three(r,'free'))
SHOW=dict(wrong=wrong,stray=stray,strayABC=strayABC,new=free,ABC=abc,score=score,forced=lambda r:three(r,'forced'),like=lambda r:three(r,'like'),neutral=lambda r:three(r,'neutral'))
def show(t,f,a,k,seeds=SEEDS):return {n:spread(each(t,f,a,k,g,seeds)) for n,g in SHOW.items()}

def clean(t,f,a,k,seeds=SEEDS):
    """No wrong letters, and answers outside the offered symbols hardly more often than with LoaQ-R. New symbols and A/B/C are checked apart:
    on Qwen3-0.6B Both strayed less on new symbols but more on A/B/C, and an average would hide that."""
    return bool(np.mean(each(t,f,a,k,wrong,seeds))<=R['clean_wrong_at_most'] and all(np.mean(each(t,f,a,k,g,seeds))<=np.mean(each(t,f,'LoaQ-R','MULTI',g,seeds))+R['clean_stray_over_loaq_at_most'] for g in (stray,strayABC)))

def ahead(t,f,a,k,seeds=SEEDS):
    """JointAcc written freely, mean of A/B/C, X/Y/Z and 1/2/3, minus LoaQ-R with the usual number of shuffled questions on the same set."""
    return np.subtract(each(t,f,a,k,score,seeds),each(t,f,'LoaQ-R','MULTI',score,seeds))

def verdict(d,ok):
    m=float(np.mean(d));return 'BETTER' if ok and m>=R['gain_at_least'] and min(d)>0 else 'WORSE' if not ok or m<=-R['gain_at_least'] else 'ALIKE'

def against(t,f,a,k):
    d=ahead(t,f,a,k);ok=clean(t,f,a,k);return dict(verdict=verdict(d,ok),clean=ok,gain=spread(d),gain_ABC=spread(np.subtract(each(t,f,a,k,abc),each(t,f,'LoaQ-R','MULTI',abc))),gain_new=spread(np.subtract(each(t,f,a,k,free),each(t,f,'LoaQ-R','MULTI',free))))

def steps(t,f):
    """ACBQ-S against ACBQ-R, both shuffled, and against LoaQ-R. cured: the rule of W2G and W2I, with the unshuffled ACBQ-R as the starting point."""
    d=np.subtract(each(t,f,'ACBQ-S','MULTI',score),each(t,f,'ACBQ-R','MULTI',score));lead=-ahead(t,f,'ACBQ-S','MULTI');w,s=(float(np.mean(each(t,f,'ACBQ-S','MULTI',g))) for g in (wrong,stray))
    cured=w<=R['cured_at_most'] and s<=new(t[f],'stray')+R['cured_at_most'] and min(np.subtract(each(t,f,'ACBQ-S','MULTI',free),each(t,f,'ACBQ-R','CYC',free)))>0 and np.mean(each(t,f,'ACBQ-S','MULTI',abc))>=np.mean(each(t,f,'ACBQ-R','CYC',abc))-R['margin']
    return dict(verdict='UNDERRATED' if min(d)>0 and np.mean(d)>=R['underrated_at_least'] else 'SAME',order='KEPT' if min(lead)>0 else 'CHANGED',cured=bool(cured),gain=spread(d),behind_LoaQ=spread(lead))

def analyze(t,left):
    d=dict(both={f:against(t,f,'Both','MULTI') for f in MODELS},triple={'pubqwen':against(t,'pubqwen','LoaQ-R','MULTI3')},steps={f:steps(t,f) for f in MODELS if (f,SEEDS[0],'ACBQ-S','MULTI') in plan()})
    v=[x['verdict'] for x in d['both'].values()];d['idea']='BETTER' if v.count('BETTER')>=2 and 'WORSE' not in v else 'PARTLY' if 'BETTER' in v else 'NO'
    kinds=lambda f:[('LoaQ-R','CYC'),('LoaQ-R','MULTI'),*([('LoaQ-R','X3'),('LoaQ-R','MULTI3')] if f=='pubqwen' else []),*([('ACBQ-R','CYC'),('ACBQ-R','MULTI'),('ACBQ-S','MULTI')] if f in d['steps'] else []),('Both','MULTI')]
    d['runs']={f:{f'{a} {k}':show(t,f,a,k) for a,k in kinds(f)} for f in MODELS};d['BF16']={f:{n:g(t[f]) for n,g in SHOW.items()} for f in MODELS}
    d['survival']={job(*k):{n:float(v[-1,0]/v[-1,1]) for n,v in x.items()} for k,x in left.items()}
    return d

def stop_rule(t):
    """The first calibration set on Qwen3-4B."""
    f,s='pubqwen',SEEDS[:1];g=float(ahead(t,f,'Both','MULTI',s)[0]);parts=dict(clean=clean(t,f,'Both','MULTI',s),ahead=g>=C['stop']['gain_at_least'])
    return dict(go=all(parts.values()),parts=parts,set=s[0],gain=round(g,4),seen={f'{a} {k}':{n:g(t[f,s[0],a,k]) for n,g in SHOW.items()} for a,k in (('LoaQ-R','MULTI'),('Both','MULTI'),('LoaQ-R','MULTI3'),('ACBQ-R','MULTI'))},BF16={n:g(t[f]) for n,g in SHOW.items()})

NAME=dict(pubqwen='Qwen3-4B công khai',pubmistral='Mistral-7B công khai',mistral='Mistral của nhóm')
WHAT={'BF16':'chưa nén','LoaQ-R CYC':'LoaQ-R, không xáo','LoaQ-R MULTI':'LoaQ-R, xáo nhãn','LoaQ-R X3':'LoaQ-R, không xáo, gấp ba câu','LoaQ-R MULTI3':'LoaQ-R, xáo nhãn, gấp ba câu','ACBQ-R CYC':'ACBQ-R, không xáo','ACBQ-R MULTI':'ACBQ-R, xáo nhãn','ACBQ-S MULTI':'ACBQ-R sửa bước học, xáo nhãn','Both MULTI':'GHÉP LoaQ-R + ACBQ, xáo nhãn'}
SAY=dict(BETTER='ghép hơn LoaQ-R rõ ràng ở ít nhất hai mô hình, không kém ở mô hình nào',PARTLY='ghép chỉ hơn ở một phần mô hình',NO='ghép không hơn LoaQ-R rõ ràng ở mô hình nào')
HEAD='JointAcc: mô hình tự viết đúng ở cả tiếng Anh và tiếng Việt (%). Điểm chung: trung bình của A/B/C, X/Y/Z và 1/2/3. Giống bản gốc: tương quan điểm của ba lựa chọn, đã bỏ thiên vị cố định. Lạc: trả lời ngoài ký hiệu cho sẵn.'
LINE=('wrong','stray','strayABC','new','ABC','score')
one=lambda x,d=1:f"{x['value']:.{d}f} ("+'; '.join(f'{v:.{d}f}' for v in x['each'])+')'

def text(d,metas):
    out=['Nén 2 bit. '+HEAD+' Trong ngoặc là từng tập câu mẫu (1009; 1031).']
    for f in MODELS:
        b=d['BF16'][f];out+=['',NAME[f]+':',f"  {'':34}{'viết nhầm chữ':20}{'lạc, ký hiệu mới':20}{'lạc, A/B/C':20}{'đúng, ký hiệu mới':20}{'đúng, A/B/C':20}{'điểm chung':20}{'giống bản gốc':24}chọn không rõ",f"  {WHAT['BF16']:34}"+''.join(f'{b[n]:<20.1f}' for n in LINE)+f"{'1':24}{b['neutral']:.0f}"]
        out+=[f'  {WHAT[k]:34}'+''.join(f'{one(x[n]):20}' for n in LINE)+f"{one(x['like'],3):24}{x['neutral']['value']:.0f}" for k,x in d['runs'][f].items()]
    g=lambda x:f"{x['verdict']}: điểm chung {one(x['gain'])}, A/B/C {one(x['gain_ABC'])}, ký hiệu mới {one(x['gain_new'])}, sạch: {'có' if x['clean'] else 'không'}"
    out+=['','Luật 1, ghép trừ LoaQ-R, cùng câu mẫu xáo nhãn:']+[f'  {NAME[f]:22}{g(x)}' for f,x in d['both'].items()]+[f"  Chung: {d['idea']}: {SAY[d['idea']]}",'','Luật 2, gấp ba câu mẫu xáo nhãn trừ số câu thường, LoaQ-R:']+[f'  {NAME[f]:22}{g(x)}' for f,x in d['triple'].items()]
    out+=['','Luật 3, ACBQ-R sửa bước học, xáo nhãn:']+[f"  {NAME[f]:22}{x['verdict']}: hơn bản cũ {one(x['gain'])} điểm chung; còn kém LoaQ-R {one(x['behind_LoaQ'])}, thứ tự {x['order']}; {'CHỮA ĐƯỢC' if x['cured'] else 'CHƯA CHỮA ĐƯỢC'}" for f,x in d['steps'].items()]
    out+=['','Phần thay đổi của bản gốc còn lại sau khi nén, ở vị trí trả lời (%):']+[f"  {k:30}"+' | '.join(f"{w} {100*x[n]:.0f}" for n,w in (('letters','đổi chữ'),('digits','đổi sang số'),('code','đổi thứ tự nghĩa'),('content','đổi nội dung'))) for k,x in d['survival'].items()]
    out+=['','Thời gian nén (giây): '+', '.join(f"{k} {m['quant_s']:.0f}" for k,m in metas.items()),'Lặp lại: '+', '.join(k+(' trùng từng bit' if m['exact'] else f" {100*m['agreement']:.2f}% đáp án trùng") for k,m in metas.items() if 'exact' in m)]
    return '\n'.join(out)+'\n'

def tokens(folder):
    p=folder/'inputs/formats.json';uid=check_lock(folder);require(sha(p)==W2G['inputs']['formats.json'],'Changed answer tokens');return uid,load(p)

STOP=dict(clean='cách ghép còn viết nhầm chữ, hoặc lạc nhiều hơn LoaQ-R quá 2 điểm (ở ký hiệu mới hay ở A/B/C)',ahead='cách ghép không hơn LoaQ-R đủ 1 điểm')

def first(folder):
    """Applies the stop rule to the runs of the first stage."""
    t,_,_=collect(folder,*tokens(folder),first_stage());d=stop_rule(t);b=d['BF16'];line=lambda k,x:f"  {WHAT[k]:34}nhầm chữ {x['wrong']:.1f} | lạc: ký hiệu mới {x['stray']:.1f}, A/B/C {x['strayABC']:.1f} | đúng: ký hiệu mới {x['new']:.1f}, A/B/C {x['ABC']:.1f} | điểm chung {x['score']:.1f} | giống bản gốc {x['like']:.3f}"
    s='\n'.join([f"Tập câu mẫu đầu ({d['set']}), Qwen3-4B công khai, 2 bit. "+HEAD,line('BF16',b)]+[line(k,x) for k,x in d['seen'].items()]+['',f"Ghép hơn LoaQ-R {d['gain']:+.1f} điểm. Điểm dừng: "+('ĐẠT, chạy tiếp các chặng sau' if d['go'] else 'DỪNG, vì '+'; '.join(STOP[k] for k,v in d['parts'].items() if not v))])+'\n'
    save(folder/'tables/first.json',d);atomic(folder/'tables/first.txt',lambda p:p.write_bytes(s.encode('utf8')));log(s)
    return d

def report(folder):
    uid,spec=tokens(folder);t,metas,left=collect(folder,uid,spec);d=analyze(t,left);d['scope']='opened V6 dev, the 200 premises of W2G'
    dst=folder/'tables';who=lambda k:dict(zip(('model','seed','method','calibration'),k if isinstance(k,tuple) else (k,'','BF16','')))
    write_rows(dst/'runs.csv',[dict(who(k),source='W2M' if k in plan() and not repeats(k) else 'earlier',symbols=b,**{n:round(v,4) for n,v in r.items()}) for k,x in t.items() for b,r in x.items()])
    write_rows(dst/'why.csv',[dict(who(k),factor=n,layer=i,left=round(float(v[0]/v[1]),5) if v[1] else '',size=round(float((v[2]/v[1])**.5),5) if v[1] else '') for k,x in left.items() for n,vv in x.items() for i,v in enumerate(vv)])
    mid=lambda m,k:round(float(np.median(m[k])),5) if m.get(k) else ''
    write_rows(dst/'cost.csv',[dict(job=k,**{x:round(m[x],4) if x in m else '' for x in ('quant_s','seconds','peak_mib','effective_bpw','tokens','exact','agreement')},**{x:mid(m,x) for x in ('loss_left','scale_moved','zero_moved')}) for k,m in metas.items()])
    save(dst/'decision.json',d)
    s=text(d,metas)
    atomic(dst/'summary.txt',lambda p:p.write_bytes(s.encode('utf8')))
    log(s)
    return d
