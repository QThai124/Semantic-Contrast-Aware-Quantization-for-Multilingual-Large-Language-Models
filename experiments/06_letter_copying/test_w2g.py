"""CPU tests with random tiny models and made-up answers. They check the code, not the hypothesis."""
import copy,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines,records
from design import C,DATA,FAMILIES,PUBLIC,TEAM,MODELS,NLI,MC,CODES,NEW,plan,layer_plan,job,layer_job,views,places,truth,scored,hashed,family,arrays,validate,write_npz,sizes,layer_sizes,layer_views,layer_sets
from net import seed_all

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker,prepare):module.log=quiet
RNG=np.random.default_rng

# Hashes from the W2B run lock: the quantizers are the ones that produced every earlier result.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')

def spec(f):
    """Answer tokens without a tokenizer. A, B, C are the real ones, the rest are arbitrary."""
    abc=load(DATA/f/'meta.json')['labels'];letters=[[x,5000+i] for i,x in enumerate(abc)]+[[6000+2*i,6001+2*i] for i in range(20)]
    return dict(ABC=dict(lead=[],labels=abc),XYZ=dict(lead=[],labels=[7001,7002,7003]),**{'123':dict(lead=[],labels=[7101,7102,7103])},YNM=dict(lead=[],labels=[7201,7202,7203]),letters=letters)

def fake_inputs(folder):
    """Short random prompts in the layout that prepare.py writes."""
    d=folder/'inputs';r=RNG(4);ids=lambda:[r.integers(5,20000,int(r.integers(6,14))).tolist() for _ in range(2)];save(d/'formats.json',{f:spec(f) for f in FAMILIES});files=['formats.json']
    for f in FAMILIES:lines(d/f'eval/{f}.jsonl',[dict(view=v,ids=ids()) for v in views() for _ in truth(v)]);files.append(f'eval/{f}.jsonl')
    lines(d/'eval/repeat.jsonl',[dict(view='nli-'+v,ids=ids()) for v in design.REPEAT_VIEWS for _ in range(3*C['scored_premises'])]);files.append('eval/repeat.jsonl')
    for k in prepare.set_names():lines(d/'cal'/k,[dict(id=str(i),ids=ids()) for i in range(12)]);files.append('cal/'+k)
    save(d/'receipt.json',{k:sha(d/k) for k in files})

def tiny(f,layers=3):
    seed_all(116+MODELS.index(f))
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if family(f)=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def tokenizers():
    """The frozen tokenizers of this machine. On a laptop, W2G_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
    out={}
    for f in FAMILIES:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2G_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

class Plan(unittest.TestCase):
    def test_same_quantizers_and_plan(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        validate();p=plan();self.assertEqual((len(p),len(set(p)),len({job(*k) for k in p}),len(layer_plan())),(66,66,66,4));self.assertEqual(p[20:26],[(f,s,2,'LoaQ-R','nli-KPR') for s in NLI[:3] for f in PUBLIC])
        self.assertEqual([k[0] for k in p[:20]],['pubqwen']*12+['pubmistral']*8);self.assertEqual({(k[0],k[1]) for k in p if k[4].startswith('mc')},{(f,s) for f in PUBLIC for s in MC})
        n=lambda **q:sum(all(dict(zip(('f','s','b','a','c'),k))[x]==y for x,y in q.items()) for k in p)
        self.assertEqual([n(f=f,b=2,a=a,c='nli-'+c) for f in MODELS for a in ('LoaQ-R','GPTQ','GPTAQ-R') for c in ('CYC','MULTI')],[6,6,2,2,2,2, 4,4,0,0,0,0, 2,2,2,2,2,2, 2,2,0,0,0,0])
        self.assertEqual([k for k in p if k[2]==3],[(f,s,3,'LoaQ-R','nli-CYC') for s in NLI[:2] for f in PUBLIC]);self.assertFalse(set(NLI)&set(MC))
        self.assertEqual((design.arm('mistral','GPTQ')['clip'],design.arm('pubqwen','GPTQ')['clip'],design.arm('pubmistral','LoaQ-R')['alpha']),(0,2.4,.4))
        self.assertEqual({k[0] for k in plan(lambda f,t:(f,t)!=('pubmistral','nli')) if k[4].startswith('nli')},{'pubqwen',*TEAM});self.assertEqual(len(plan(lambda f,t:t=='nli')),54)

    def test_questions(self):
        o=scored();self.assertEqual((len(o),len(set(o)|set(hashed()[:200])),set(o)&set(hashed()[:200])),(200,400,set()))
        self.assertEqual((len(views()),sum(2*n for n in sizes().values())),(37,15600))
        for t,k in (('nli','ABC'),('mc','123')):
            asked={}
            for v in CODES:
                for i in places(f'{t}-{k}-{v}'):asked.setdefault(i,[]).append(v)
            self.assertEqual(set(asked),set(range(200)))
            for c in asked.values():self.assertTrue(len(c)==3 and all({x[i] for x in c}==set('012') for i in range(3)))      # one symbol for everything gives 33.3
        self.assertEqual(truth('mc-XYZ-201').tolist(),[0]*100);self.assertEqual(truth('nli-YNM-012').tolist(),[0,1,2]*200)
        for n in (32,36):
            g=layer_sets(n);self.assertEqual((len(g),g['none'],g['all'],sorted(sum((g[f'only{i}'] for i in range(1,7)),[]))),(16,[],list(range(n)),list(range(n))));self.assertEqual((g['first5']+g['only6'],g['only1']+g['last5']),(list(range(n)),)*2)

    def test_older_sets_are_checked(self):
        seeds=(*NLI,*MC);dev=sorted(design.premises()['dev'])[0];make=lambda s:[dict(id=f'n{i}',pid=f'{s}p{i//3}',y=i%3,ids=[[1],[2]]) for i in range(384)]
        with tempfile.TemporaryDirectory() as t,patch.object(Path,'home',lambda:Path(t)):
            box={s:C['older_sets']['qwen'][str(s)] for s in seeds}
            def put(rows):
                stack=[]
                for s in seeds:
                    r=rows(s);lines(Path(t)/box[s]['path'],r);stack.append(patch.dict(box[s],sha256=sha(Path(t)/box[s]['path'])))
                return stack
            def run_with(rows):
                stack=put(rows)
                for q in stack:q.start()
                try:return prepare.older('qwen')
                finally:
                    for q in stack:q.stop()
            with self.assertRaisesRegex(ValueError,'Missing'):prepare.older('qwen')
            self.assertEqual({k:len(v) for k,v in run_with(make).items()},dict.fromkeys(seeds,384))
            with self.assertRaisesRegex(ValueError,'Premise overlap qwen 1301'):run_with(lambda s:make(1009 if s==1301 else s))
            with self.assertRaisesRegex(ValueError,'Premise overlap qwen 1031'):run_with(lambda s:[dict(r,pid=dev if s==1031 and r['pid']=='1031p5' else r['pid']) for r in make(s)])
            with self.assertRaisesRegex(ValueError,'Premise blocks'):run_with(lambda s:make(s)[::-1])
            with self.assertRaisesRegex(ValueError,'Changed file'):prepare.older('qwen')

class Prompts(unittest.TestCase):
    def one(self,f):
        t=tokenizers().get(f)
        if t is None:self.skipTest(f'No {f} tokenizer on this machine')
        rows=arrays(f,'cal2609')
        with patch.dict(C,scored_premises=12),patch.object(prepare,'older',lambda f:dict.fromkeys((*NLI,*MC),rows)):
            s,out=prepare.build(f,t);ev=out[f'eval/{f}.jsonl'];dev=prepare.texts(t,arrays(f,'dev'));order=scored();show=lambda x:t.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            self.assertEqual(''.join(t.decode([x]).strip() for k in ('ABC','XYZ','123') for x in s[k]['labels']),'ABCXYZ123');self.assertEqual([t.decode([x]).strip() for x in s['YNM']['labels']],['yes','maybe','no']);self.assertEqual(np.shape(s['letters']),(23,2))
            self.assertEqual([r['view'] for r in ev],[v for v in views() for _ in truth(v)])
            for v in ('mc-XYZ-201','mc-ABC-021','nli-123-120','nli-YNM-012'):
                task,k,code=v.split('-');got=[r for r in ev if r['view']==v];sym=C['formats'][k]['symbols'];y=truth(v)
                for q,r in enumerate(got[:9]):
                    i=order[places(v)[q//3 if task=='nli' else q]]
                    for j in (0,1):
                        p,h=dev[i][j];w=show(r['ids'][j]);tail=w.split(f"only, {sym[0]}, {sym[1]} or {sym[2]}.")
                        self.assertEqual(len(tail),2);self.assertLess(len(tail[1]),40);self.assertFalse(any(x in tail[1] for x in C['formats'][k]['symbols']) and k!='123')      # the prompt ends before the answer
                        if task=='mc':      # the entailed statement stands next to the symbol that truth() marks as right
                            right=sym[code.index(str(y[q]))];self.assertIn(f'\n{right}. {h[0]}\n',w);self.assertEqual(sum(f'\n{x}. ' in w for x in sym),3)
                        else:self.assertIn(f'\nHypothesis: {h[q%3]}\n',w);self.assertIn(f"{sym[code.index(str(y[q]))]} = {prepare.MEANING[q%3]}\n",w)
            for task,seed in (('nli',1009),('mc',1277)):
                a,b=(out['cal/'+prepare.set_name(f,seed,f'{task}-{c}')] for c in ('CYC','MULTI'));seen=set();self.assertEqual((len(a),len(b)),(384,384))
                for n,(x,z) in enumerate(zip(a,b,strict=True)):
                    self.assertEqual(x['code'],z['code'])
                    for j in (0,1):
                        s3=prepare.triple(task,seed,n,j);seen|=set(s3);diff=[(t.decode([p]).strip(),t.decode([q]).strip()) for p,q in zip(x['ids'][j],z['ids'][j],strict=True) if p!=q]
                        self.assertEqual(diff,[(p,q) for p,q in 2*list(zip('ABC',s3)) if p!=q])      # six symbol tokens and nothing else
                self.assertEqual(seen,set('ABCDEFGHIJKLMNOPQRSTUVW'))
            for x,z in zip(out['cal/'+prepare.set_name(f,1031,'nli-CYC')],out['cal/'+prepare.set_name(f,1031,'nli-KPR')],strict=True):
                for j in (0,1):self.assertEqual([(t.decode([p]).strip(),t.decode([q]).strip()) for p,q in zip(x['ids'][j],z['ids'][j],strict=True) if p!=q],2*list(zip('ABC','KPR')))
            self.assertNotEqual([r['ids'] for r in out['cal/'+prepare.set_name(f,1009,'nli-MULTI')]],[r['ids'] for r in out['cal/'+prepare.set_name(f,1031,'nli-MULTI')]])

    def test_qwen(self):self.one('qwen')
    def test_mistral(self):self.one('mistral')

    def test_receipt(self):
        with patch.dict(C,scored_premises=4),tempfile.TemporaryDirectory() as t:
            folder=Path(t);fake_inputs(folder);self.assertEqual(len(prepare.check_inputs(folder)),4+len(prepare.set_names()));self.assertEqual(len(prepare.set_names()),15+6+11+6)
            self.assertEqual(len(worker.calibration(folder,'pubmistral',1277,'mc-MULTI')),12)
            q=folder/'inputs/cal/qwen-nli-CYC-1259.jsonl';q.write_bytes(q.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed inputs'):prepare.check_inputs(folder)
            with self.assertRaisesRegex(ValueError,'Changed calibration set'):worker.calibration(folder,'qwen',1259,'nli-CYC')

class Jobs(unittest.TestCase):
    def setUp(self):
        for q in (patch.dict(C,group_size=32,scored_premises=4,layer_premises=2,layer_groups=3),):q.start();self.addCleanup(q.stop)
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.folder=Path(t.name);fake_inputs(self.folder)
        self.spec=load(self.folder/'inputs/formats.json')

    def test_jobs(self):
        for f,s,bits,a,c in (('pubqwen',1009,2,'GPTQ','nli-MULTI'),('pubmistral',1277,2,'LoaQ-R','mc-CYC'),('mistral',1009,2,'GPTAQ-R','nli-CYC'),('mistral',1009,2,'GPTQ','nli-CYC'),('pubmistral',1031,3,'LoaQ-R','nli-CYC')):
            m=tiny(f);before=copy.deepcopy(m.state_dict());meta=load(DATA/family(f)/'meta.json')
            info=worker.quantize(m,meta,worker.calibration(self.folder,f,s,c),bits,design.arm(f,a),False);self.assertTrue(bits<info['effective_bpw']<bits+1.5)
            for k,v in m.state_dict().items():
                self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)
                if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),2**bits)
            out=worker.answers(m,meta,self.spec[family(f)],worker.questions(self.folder,f,views()));self.assertEqual({k for k in out},{k for v in views() for k in (v,v+'-top')})
            self.assertTrue(all(out[v].shape==(n,2,8) and out[v+'-top'].shape==(n,2) for v,n in sizes().items()))

    def test_scoring(self):
        f='pubqwen';m=tiny(f);s=self.spec['qwen'];ask=worker.questions(self.folder,f,['mc-XYZ-201','nli-123-120']);out=worker.answers(m,dict(pad=0),s,ask);letters=torch.tensor(s['letters'])
        for v,rows in ask.items():
            _,k,code=v.split('-')
            for i,r in enumerate(rows):
                for j,x in enumerate(r['ids']):
                    z=m.lm_head.weight.float()@m.model(input_ids=torch.tensor([x])).last_hidden_state[0,-1].float();got=out[v][i,j]
                    want=[z[s[k]['labels'][code.index(str(c))]] for c in range(3)]+[z[letters[p]].max() for p in range(3)]+[z[letters.flatten()].max(),z.logsumexp(0)]
                    np.testing.assert_allclose(got,[float(q) for q in want],atol=.15);self.assertGreaterEqual(float(z[out[v+'-top'][i,j]]),float(z.max())-.3)      # BF16 padding noise only

    def test_repeat(self):
        f='pubqwen';m=tiny(f);rows=[dict(ids=r['ids']) for r in records(self.folder/'inputs/eval/repeat.jsonl')][:7];s=self.spec['qwen'];z,top=worker.as_w2f(m,rows,s['ABC']['labels'],0)
        y,w=worker.read_answers(m,rows,[s['ABC']['labels']]*7,s['letters'],0,12);np.testing.assert_allclose(z,y[...,:3],atol=.15);self.assertEqual(z.shape,(7,2,3))
        x={'ABC-012':z,'ABC-012-top':top};self.assertTrue(worker.compare(x,x)['exact'])
        with self.assertRaisesRegex(ValueError,'does not come back'):worker.compare(x,{'ABC-012':z,'ABC-012-top':top+1})
        old=design.read_npz(design.OLD/(design.REPEAT+'.npz'));self.assertTrue(all(old[v].shape==(600,2,3) and old[v+'-top'].shape==(600,2) for v in design.REPEAT_VIEWS))

    def test_layer_study(self):
        f='pubmistral';m=tiny(f);meta=load(DATA/'mistral/meta.json');s=self.spec['mistral'];ask=worker.questions(self.folder,f,layer_views(),3);cal=worker.calibration(self.folder,f,1009,'nli-CYC');start=copy.deepcopy(m)
        out,info=worker.layer_study(m,meta,s,ask,cal,False);tags=layer_sets(3);self.assertEqual(set(out),{f'{t}|{v}{e}' for t in ('before',*tags) for v in ask for e in ('','-top')})
        q=copy.deepcopy(start);worker.quantize(q,meta,cal,2,design.arm(f,'LoaQ-R'),False)
        for tag in ('none','only2','last2'):      # rebuilt by hand
            h=copy.deepcopy(q)
            for i in tags[tag]:h.model.layers[i]=copy.deepcopy(start.model.layers[i])
            want=worker.answers(h,meta,s,ask);self.assertTrue(all(np.array_equal(out[f'{tag}|{k}'],x) for k,x in want.items()),tag)
        self.assertFalse(all(np.array_equal(out['none|'+v],out['before|'+v]) for v in ask))

class Reports(unittest.TestCase):
    def make(self,folder,want):
        """want(model,bits,method,calibration,task,symbols,seed) = (share of right answers, share of wrong letters[, which letters]). EN is always right, wrong letters keep the place."""
        fake_inputs(folder);payload=dict(files=design.identity(),protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload));formats=load(folder/'inputs/formats.json')
        def rows(f,bits,a,c,s,v,n):
            task,k,code=v.split('-');y=truth(v)[:n];u=RNG(sum(map(ord,v))).permutation(len(y))/len(y);acc,bad,own=(*want(f,bits,a,c,task,k,s),'ABC')[:3];own=[C['letters'].index(x) for x in own]
            said=np.stack((y,np.where(u<acc,y,(y+1)%3)),1);at=report.spots(code);lab=np.array(formats[family(f)][k]['labels']);z=np.zeros((len(y),2,8),np.float32);z[...,:3]=4*np.eye(3)[said];z[...,6]=2
            hit=RNG(7).permutation(2*len(y)).reshape(-1,2)<bad*2*len(y);top=np.where(hit,np.array(formats[family(f)]['letters'])[own,0][at[said]],lab[at][said]);return z,top.astype(np.int32)
        def put(name,x,**info):
            p=folder/'jobs'/(name+'.npz');write_npz(p,x);save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,tokens=1,**info))
        def full(f,bits=16,a='BF16',c='',s=0):
            out={}
            for v,n in sizes().items():out[v],out[v+'-top']=rows(f,bits,a,c,s,v,n)
            return out
        for f in MODELS:put('bf16-'+f,full(f))
        put('repeat',dict(x=np.zeros(1)),exact=True,agreement=1.);use=report.usable(report.gates(folder,uid))
        for f,s,bits,a,c in plan(use):put(job(f,s,bits,a,c),full(f,bits,a,c,s))
        for f,s in layer_plan(use):
            out={}
            for k,n in layer_sizes().items():tag,v=k.split('|');out[k],out[k+'-top']=rows(f,16 if tag in ('before','all','only6') else 2,'LoaQ-R','nli-CYC',s,v,n)
            put(layer_job(f,s),out)

    def outcome(self,want,**change):
        """Default: wrong letters in both released models, cured by many letters, also in the second task, not at 3 bits and not with GPTQ."""
        a=dict(BF16=.72,pubmistral=.42,CYC=.65,MULTI=.64,ABC=0.,leak=.2,leak_mistral=.4,leak_multi=0.,mc=.3,bits3=0.,GPTQ=.01,bf16_bad=0.,odd=None,own='KPR',kpr=.15);a.update(change)
        def rule(f,bits,m,c,task,k,s):
            low=(a['BF16']-a['pubmistral']) if f=='pubmistral' and task=='nli' else 0
            if bits==16:return a['BF16']-low,a['bf16_bad'] if f=='pubmistral' and k in NEW and task=='nli' else 0
            many=c.endswith('MULTI');acc=a['MULTI' if many else 'CYC']-low+(a['ABC'] if many and k=='ABC' else 0)
            if c.endswith('KPR'):return acc,a['kpr']/2 if k=='ABC' and a['own']=='KPR' else 0 if k=='ABC' else a['kpr'],a['own']
            if k=='ABC':return acc,0
            if many:return acc,.3 if s==a['odd'] else a['leak_multi']
            return acc,a['bits3'] if bits==3 else a['GPTQ'] if m=='GPTQ' else a['mc'] if c.startswith('mc') else a['leak_mistral' if f=='pubmistral' else 'leak']
        with tempfile.TemporaryDirectory() as t,patch.dict(C,scored_premises=40,layer_premises=8):
            folder=Path(t)/'work';self.make(folder,rule);run.export(folder);d=load(folder/'tables/decision.json')
            got=dict(direction=d['direction'],**{f'{p}-{k}':v['verdict'] for p in ('main','control','second_task','methods','bits3','team') for k,v in d[p].items()},**{f'cured-{k}':v.get('cured') for k,v in d['main'].items()},**{f'cured-mc-{k}':v.get('cured') for k,v in d['second_task'].items()})
            self.assertEqual({k:got[k] for k in want},want);self.assertEqual(replay.replay(folder/run.ZIP,Path(t)/'replay')['direction'],d['direction'])
            return d,(folder/'tables/summary.txt').read_text(encoding='utf8'),len(list((folder/'jobs').glob('*.npz')))

    def test_paper(self):
        d,s,n=self.outcome({'direction':'PAPER','main-pubqwen':'AFFECTED','main-pubmistral':'AFFECTED','cured-pubqwen':True,'cured-pubmistral':True,'second_task-pubqwen':'AFFECTED','cured-mc-pubqwen':True,'methods-pubqwen GPTQ':'NOT_SEEN','methods-mistral GPTAQ-R':'AFFECTED','bits3-pubqwen':'NOT_SEEN','team-qwen':'AFFECTED','control-pubqwen':'CALIBRATION_LETTERS','control-pubmistral':'CALIBRATION_LETTERS'})
        x=d['control']['pubqwen'];self.assertAlmostEqual(x['KPR']['value'],15,delta=.6);self.assertEqual(x['ABC']['value'],0);self.assertGreater(x['when_ABC_is_offered']['value'],6);self.assertGreater(x['same_place'],70)
        self.assertEqual(n,75);x=d['main']['pubqwen'];self.assertAlmostEqual(x['wrong_CYC']['value'],20,delta=.6);self.assertEqual(len(x['wrong_CYC']['each']),6);self.assertTrue(x['judged']);self.assertEqual(x['wrong_MULTI']['value'],0)
        self.assertGreater(x['gain_free']['low95'],0);self.assertGreater(x['same_place'],70);self.assertFalse(d['main']['pubmistral']['judged']);self.assertIsNone(d['main']['pubmistral']['better']);self.assertIn('PAPER',s);self.assertIn('trùng từng bit',s);self.assertEqual((s.count('KHÔNG BỊ, CHỈ ĐỂ SO'),s.count('CHƯA CHỮA ĐƯỢC')),(2,0))
        w={k:np.mean(v['wrong']) for k,v in d['layers']['pubqwen'].items()};self.assertEqual((w['before'],w['only6'],w['all']),(0,0,0));self.assertGreater(w['only1'],10);self.assertEqual(d['unlike']['pubqwen nli-MULTI']['words']['value'],0);self.assertGreater(d['unlike']['pubqwen mc-CYC']['other_task']['value'],20)

    def test_method(self):
        self.outcome({'direction':'METHOD','cured-pubqwen':False,'cured-pubmistral':False,'bits3-pubmistral':'AFFECTED','control-pubqwen':'USUAL_LETTERS'},leak_multi=.05,bits3=.1,own='ABC')      # many letters leave too many wrong letters
        self.outcome({'direction':'METHOD','cured-pubqwen':False,'cured-pubmistral':True},ABC=-.05)      # accuracy on A/B/C is judged only where BF16 can do the task
        self.outcome({'direction':'METHOD','cured-pubqwen':False,'cured-pubmistral':True,'control-pubqwen':'UNCLEAR'},MULTI=.40,kpr=.02)

    def test_narrow_and_stop(self):
        self.outcome({'direction':'NARROW','main-pubmistral':'NOT_SEEN'},leak_mistral=.03)
        self.outcome({'direction':'STOP','main-pubqwen':'NOT_SEEN'},leak=.01,leak_mistral=.03)

    def test_open(self):
        self.outcome({'direction':'OPEN','main-pubqwen':'UNCLEAR'},odd=1201)      # one seed where many letters are worse
        d,s,n=self.outcome({'direction':'OPEN','main-pubmistral':'UNREADABLE','bits3-pubmistral':'UNREADABLE','second_task-pubmistral':'AFFECTED','control-pubmistral':'UNREADABLE'},bf16_bad=.12);self.assertEqual(n,75-15);self.assertIn('KHÔNG DÙNG ĐƯỢC',s)

    def test_interval_is_a_t_test(self):
        r=report.interval([1.,2.,3.,6.]);self.assertAlmostEqual(r['value'],3);self.assertAlmostEqual(r['high95']-3,3.182*np.std([1,2,3,6],ddof=1)/2,places=6);self.assertNotIn('low95',report.interval([1.,2.]))
        self.assertEqual({len(NLI)-1,3,len(MC)-1}-set(report.T95),set())

    def test_measure(self):
        """Hand-made answers: one right, one wrong letter at the BF16 place, one wrong letter elsewhere, one other token."""
        s=spec('qwen');v='mc-XYZ-201';at=report.spots('201');n=4;L=np.array(s['letters']);lab=np.array(s['XYZ']['labels']);z=np.zeros((n,2,8),np.float32);z[...,0]=3;z[...,6]=1
        top=np.full((n,2),lab[at[0]],np.int32);top[1,0]=L[at[0],1];top[2,1]=L[at[1],0];top[3]=99
        r=report.measure(z,top,v,s,z,n);self.assertEqual((r['forced'],r['free'],r['wrong'],r['wrong_EN'],r['wrong_VI'],r['invalid'],r['n_own'],r['n_kept'],r['margin'],r['own'],r['abc']),(100,25,25,25,25,50,2,1,-2,25,25));r=report.measure(z,top,v,s,z,n,'KPR');self.assertEqual((r['own'],r['n_own'],r['abc'],r['wrong']),(0,0,25,25))

if __name__=='__main__':unittest.main()
