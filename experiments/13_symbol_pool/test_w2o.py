"""CPU tests. They check the code, not the hypothesis. The tests on real files need the 5090 machine and are skipped elsewhere.
On a laptop, W2O_QWEN_TOKENIZER may name a folder with the Qwen3 vocabulary and W2O_V4 the folder that holds NLP-Quantization-V4."""
import copy,os,tempfile,unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,prepare,replay,report,run,worker
from common import BASE,sha,save,load,lines,digest,encode
from design import C,AZ,FAMILIES,MODELS,TASKS,BEFORE,plan,runs,first_stage,job,names,views,place,rows_of,shapes,reference,family,write_npz
from net import seed_all

torch.set_num_threads(2)
for module in (arms,prepare,replay,report,run,worker):module.log=lambda *a:None
MACHINE=all((Path.home()/C[k]['folder']).is_dir() for k in ('w2g','w2h'))
# Hashes from the W2B run lock: the quantizer is the one that produced every earlier result.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')
GO=dict.fromkeys(TASKS,True)

def spec():
    """Answer tokens without a tokenizer. X, Y and Z get their label token in both places."""
    s=prepare.answer_tokens()
    for f in FAMILIES:s[f]['pool']=s[f]['mc']['letters']+[[x,x] for x in s[f]['mc']['XYZ']['labels']]
    return s

def tokenizers():
    out={}
    for f in FAMILIES:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2O_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

def tiny(f,layers=2):
    seed_all(116+MODELS.index(f))
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if family(f)=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

class Plan(unittest.TestCase):
    def test_same_quantizer(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        self.assertEqual(C['arm'],dict(solver='LoaQ',clip=2.4,alpha=.4,beta=.15))

    def test_plan(self):
        design.validate();p=plan();self.assertEqual(p[:4],[('pubmistral',1277,'mc','MULTI'),('pubqwen',1,'bele','MULTI'),('pubmistral',1277,'mc',AZ),('pubmistral',1,'bele',AZ)]);self.assertEqual(first_stage(),p[2:4])
        self.assertEqual(set(p[2:]),{(f,s,t,AZ) for f in MODELS for t in TASKS for s in C['tasks'][t]['sets']});self.assertEqual([k[0] for k in p[2:]],['pubmistral']*6+['pubqwen']*6);self.assertEqual(len(names()),16)
        q=runs(dict(mc=False,bele=True));self.assertEqual(q,[k for k in p if k[2]=='bele' or k in p[:4]]);self.assertEqual(runs(dict.fromkeys(TASKS,False)),p[:4]);self.assertEqual(names(dict.fromkeys(TASKS,False)),names()[:6])
        self.assertEqual([design.tasks_of(n) for n in names()[:4]],[TASKS,TASKS,('mc',),('bele',)])

    def test_views(self):
        self.assertEqual([len(views(t)) for t in TASKS],[18,12]);self.assertEqual([place(v) for v in ('mc-XYZ-012','mc-XYZ-120','mc-123-201','bele-WXYZ-3')],[0,2,1,3]);self.assertEqual([rows_of(f'bele-ABCD-{i}') for i in range(4)],[179,178,179,178])
        for t in TASKS:      # every symbol is right equally often
            n=Counter()
            for v in views(t):n[v.split('-')[1],place(v)]+=rows_of(v)
            self.assertLessEqual(max(n.values())-min(n.values()),1)
        self.assertEqual(len(C['pool']),26)
        for x in C['tasks'].values():self.assertFalse(set(x['outside'])&set(x['old_pool']));self.assertTrue(set(x['outside'])<=set(C['pool']));self.assertFalse(set(x['other'])&set(C['pool']))

class Inputs(unittest.TestCase):
    def one(self,f):
        t=tokenizers().get(f);v4=os.environ.get('W2O_V4')
        if t is None or not(MACHINE or v4):self.skipTest(f'No {f} tokenizer or stored sentences on this machine')
        with patch.object(prepare,'outside',design.outside if MACHINE else lambda x:Path(v4)/x['path']):out=prepare.build(f,t)      # also proves that the old pool gives the files of W2G and W2H
        az=prepare.spellings(t,f);self.assertEqual(len(az),26);self.assertEqual({k for k in prepare.set_names() if k.startswith(f)},set(out))
        self.assertEqual([a[:22] for a in (az,design.formats('mc')[f]['letters'],design.formats('bele')[f]['letters'])],[az[:22]]*3)
        for task in TASKS:
            x=C['tasks'][task];n=len(x['usual'])
            for s in x['sets']:
                seen=Counter()
                for i,r in enumerate(out[prepare.set_name(f,s,task,AZ)]):
                    for j,ids in enumerate(r['ids']):
                        d=prepare.draw(task,s,i,j,C['pool']);self.assertEqual(len(set(d)),n);seen.update(d);u=t.decode(ids);self.assertIn(f"Answer with one letter only, {', '.join(d[:-1])} or {d[-1]}.",u);self.assertTrue(all(f'\n{a}. ' in u for a in d))
                self.assertEqual(set(seen),set(C['pool']));self.assertGreater(min(seen[a] for a in x['outside']),25)
    def test_qwen(self):self.one('qwen')
    def test_mistral(self):self.one('mistral')

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_real(self):
        for f in MODELS:
            for t in TASKS:self.assertEqual({v:len(x) for v,x in worker.questions(f,t).items()},{v:rows_of(v) for v in views(t)})

class Worker(unittest.TestCase):
    def ask(self,f,task,n=3):
        r=np.random.default_rng(4);s=spec()[family(f)][task];return {v:[dict(ids=[r.integers(5,20000,int(r.integers(5,14))).tolist()+s[v.split('-')[1]]['lead'] for _ in (0,1)]) for _ in range(n)] for v in views(task)}

    def test_scoring(self):
        """Every stored number again, one prompt at a time, straight from the model."""
        for f in MODELS:
            m=tiny(f);s=spec()[family(f)]
            for task in TASKS:
                ask=self.ask(f,task,2);out=worker.answers(m,dict(pad=0),s,task,ask);self.assertEqual({k:v.dtype for k,v in out.items() if k.startswith(views(task)[0])},{views(task)[0]:np.dtype('float32'),**{views(task)[0]+e:np.dtype('int32') for e in ('-top','-first')}})
                for v,rows in ask.items():
                    _,k,code=v.split('-');lab,lead=s[task][k]['labels'],s[task][k]['lead'];n=len(lab);lab=lab if task=='bele' else [lab[code.index(str(c))] for c in range(3)];letters=torch.tensor(s[task]['letters'])
                    for i,r in enumerate(rows):
                        for j,ids in enumerate(r['ids']):
                            h=m.model(input_ids=torch.tensor([ids])).last_hidden_state[0].float();z=h[-1]@m.lm_head.weight.float().T;u=h[-1-len(lead)]@m.lm_head.weight.float().T
                            np.testing.assert_allclose(out[v][i,j],[*(float(z[a]) for a in lab),*(float(z[letters[p]].max()) for p in range(n)),float(z[letters.flatten()].max()),float(z.logsumexp(0))],atol=.2)
                            self.assertGreaterEqual(float(z[out[v+'-top'][i,j]]),float(z.max())-.3);self.assertGreaterEqual(float(u[out[v+'-first'][i,j]]),float(u.max())-.3)      # BF16 padding noise only
                            if not lead:self.assertEqual(out[v+'-top'][i,j],out[v+'-first'][i,j])
        self.assertEqual({f:sum(len(x['lead']) for k in TASKS for q,x in spec()[f][k].items() if q in ('123','1234')) for f in FAMILIES},dict(mistral=2,qwen=0))

    def test_quantize(self):
        r=np.random.default_rng(1);cal=[dict(ids=[r.integers(5,20000,int(r.integers(6,14))).tolist() for _ in (0,1)]) for _ in range(12)]
        with patch.dict(C,group_size=32):
            for f in MODELS:
                m=tiny(f);before=copy.deepcopy(m.state_dict());info=worker.quantize(m,dict(pad=0),cal,False);self.assertTrue(2<info['effective_bpw']<3.5)
                for k,v in m.state_dict().items():
                    self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)
                    if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),4)

    def test_a_stored_run_must_come_back(self):
        old=reference('pubqwen','mc');new={**old,**{v+'-first':old[v+'-top'] for v in views('mc')}};r=worker.compare('x',new,old);self.assertEqual((r['exact'],r['agreement'],r['max_abs']),(True,1.,0.))
        k='mc-ABC-012-top';new[k]=new[k].copy();new[k][:2]+=1
        with self.assertRaisesRegex(ValueError,'does not come back'):worker.compare('x',new,old)

def cure(x,s,task,share,symbols,rng):
    """The stored answers, with this share of the strays on these symbols turned into the best offered symbol."""
    x=dict(x)
    for v in views(task):
        k=v.split('-')[1];top=x[v+'-top'].copy()
        if k in symbols:
            lab=np.array(s[task][k]['labels']);n=len(lab);lab=lab if task=='bele' else lab[np.argsort([int(c) for c in v.split('-')[2]])]
            fix=~np.isin(top,lab)&(rng.random(top.shape)<share);top[fix]=lab[x[v][...,:n].argmax(-1)][fix]
        x[v+'-top']=top;x[v+'-first']=np.where(top==top,s[task][k]['lead'][0],0).astype(np.int32) if s[task][k]['lead'] else top
    return x

class Rules(unittest.TestCase):
    def test_measure(self):
        s=spec()['mistral'];lab=s['bele']['WXYZ']['labels'];n=8;x=np.zeros((n,2,10),np.float32);x[...,2]=1;top=np.full((n,2),lab[2],np.int32);top[0,0]=1183;top[1]=s['pool'][0][0];top[2,1]=lab[0]
        r=report.measure({'bele-WXYZ-2':x,'bele-WXYZ-2-top':top},'bele-WXYZ-2',s);self.assertEqual({k:r[k] for k in ('free','forced','stray','wrong','stray_EN','stray_VI','start')},dict(free=62.5,forced=100,stray=18.75,wrong=12.5,stray_EN=25,stray_VI=12.5,start=18.75))
        lab=s['bele']['1234']['labels'];top=np.full((n,2),lab[1],np.int32);v='bele-1234-1';a={v:np.roll(x,-1,-1),v+'-top':top};self.assertIsNone(report.measure(a,v,s)['start'])
        a[v+'-first']=np.full((n,2),s['bele']['1234']['lead'][0],np.int32);a[v+'-first'][:2,0]=1183;r=report.measure(a,v,s);self.assertEqual((r['stray'],r['start'],r['free']),(0,12.5,100))
        v='mc-XYZ-201';lab=s['mc']['XYZ']['labels'];z=np.zeros((n,2,8),np.float32);z[...,0]=1;r=report.measure({v:z,v+'-top':np.full((n,2),lab[1],np.int32)},v,s);self.assertEqual((r['free'],r['forced']),(100,100))      # statement 0 stands at the second symbol

    def test_interval(self):r=report.interval([1.,2.,6.]);self.assertAlmostEqual(r['high95']-3,4.303*np.std([1,2,6],ddof=1)/3**.5,places=6)

    def test_pool_rule(self):
        row=lambda s,f=50:dict(XYZ=dict(stray=s,free=f));v=lambda b,m,n:report.pool_rule(row(b),[row(x) for x in m],[row(x) for x in n],'XYZ')['verdict']
        self.assertEqual(v(1.6,(22,39,27),(1,3,2)),'GONE');self.assertEqual(v(1.6,(22,39,27),(5,12,9)),'LESS');self.assertEqual(v(1.6,(22,39,27),(20,30,25)),'STAYS');self.assertEqual(v(.2,(.1,.1,1.4),(.3,0,1)),'NOTHING_TO_CURE');self.assertEqual(v(.2,(.1,.1,1.4),(9,9,9)),'WORSE')
        self.assertEqual(v(2.6,(1.7,7.4,8.7),(2.5,3,4)),'GONE')      # the first set had nothing to cure, a little more there is allowed
        self.assertEqual(v(2.6,(1.7,5.,20.),(1,6,1)),'STAYS')       # clean on average, but one faulty set got worse

    def test_side_rule(self):
        x=dict(usual='ABC',outside='XYZ',other='123');row=lambda s,f,a,w=0:dict(ABC=dict(free=a),XYZ=dict(stray=s,free=f,wrong=w),**{'123':dict(stray=s,free=f,wrong=w)})
        def v(new,usual=((20,40,70),(20,40,70),(.5,60,70))):r=report.side_rule(row(1,70,72),[row(*u) for u in usual],[row(*n) for n in new],x);return r['verdict'],[k for k,ok in r['parts'].items() if not ok]
        self.assertEqual(v(((1,60,70),(1,60,70),(1,58,68))),('CURED',[]));self.assertEqual(v(((1,60,70),(1,60,70),(1,56,68))),('NOT_CURED',['better']));self.assertEqual(v(((1,60,70),(1,39,70),(1,60,68))),('NOT_CURED',['better']))
        self.assertEqual(v(((4,60,70),(4,60,70),(4,60,68))),('NOT_CURED',['clean']));self.assertEqual(v(((1,60,66),(1,60,66),(1,60,66))),('NOT_CURED',['safe']));self.assertEqual(v(((1,60,70,5),(1,60,70,5),(1,60,68,5))),('NOT_CURED',['few_letters']))

class Whole(unittest.TestCase):
    """Whole reports on the real stored answers. The new runs are the stored shuffled runs with part of their strays removed."""
    def outcome(self,share,**per_task):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'work';s=spec();save(folder/'inputs/formats.json',s);save(folder/'inputs/receipt.json',{'formats.json':sha(folder/'inputs/formats.json')});rng=np.random.default_rng(0)
            payload=dict(files=design.identity(),protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={});uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
            def put(name,x,**info):p=folder/'jobs'/(name+'.npz');write_npz(p,x);save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,**info))
            ok=dict(exact=True,agreement=1.,max_abs=0.)
            for f in MODELS:put('bf16-'+f,{k:v for t in TASKS for k,v in cure(reference(f,t),s[family(f)],t,0,(),rng).items()},same={t:ok for t in TASKS})
            keys=plan()[:4]
            for step in (0,1):
                for f,n,t,c in keys:
                    x=C['tasks'][t];put(job(f,n,t,c),cure(reference(f,t,n,'MULTI'),s[family(f)],t,0 if c!=AZ else per_task.get(t,share),x['outside'],rng),**(dict(same={t:ok}) if c!=AZ else dict(quant_s=1.,tokens=1)))
                if step==0:go=report.first(folder)['go'];keys=[k for k in runs(go) if k not in plan()[:4]]
            run.export(folder);d=load(folder/'tables/decision.json');text=(folder/'tables/summary.txt').read_text(encoding='utf8');self.assertEqual(replay.replay(folder/run.ZIP,Path(tmp)/'again')['in_pool'],d['in_pool']);return d,text

    def test_cured(self):
        d,s=self.outcome(1.);self.assertEqual((d['go'],d['in_pool']),(GO,'YES'));self.assertEqual({k:v['verdict'] for k,v in d['pool'].items()},{'pubmistral mc':'GONE','pubmistral bele':'GONE','pubqwen mc':'GONE','pubqwen bele':'NOTHING_TO_CURE'})
        self.assertAlmostEqual(d['pool']['pubmistral mc']['old']['value'],29.4,delta=.1);self.assertAlmostEqual(d['side']['pubmistral bele']['usual']['value'],37.7,delta=.1);self.assertGreater(d['pool']['pubmistral mc']['gain']['low95'],0)      # the stored numbers of W2G and W2H
        self.assertEqual(d['side']['pubmistral mc']['verdict'],'CURED');self.assertEqual(d['cured'],4);self.assertIn('trùng ít nhất 100.00%',s);self.assertIn('GONE',s)

    def test_not_cured(self):
        d,s=self.outcome(0.);self.assertEqual((d['go'],d['in_pool'],d['cured']),(dict.fromkeys(TASKS,False),'NO',0));self.assertEqual(s.count('NOT_RUN'),8)

    def test_one_task(self):
        d,s=self.outcome(1.,bele=.2);self.assertEqual((d['go'],d['in_pool']),(dict(mc=True,bele=False),'PARTLY'));self.assertEqual([v['verdict'] for k,v in d['side'].items() if k.endswith('bele')],['NOT_RUN']*2);self.assertEqual(d['cured'],2)

if __name__=='__main__':unittest.main()
