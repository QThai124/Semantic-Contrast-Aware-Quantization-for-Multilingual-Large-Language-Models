"""CPU tests with random tiny models and made-up answers. They check the code, not the hypothesis."""
import copy,os,random,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import acbq,arms,codec,design,joint,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines
from design import C,DATA,KINDS,FAMILIES,MODELS,SEEDS,CODES,NEW,plan,first_stage,before,job,names,views,truth,family,write_npz,sizes,set_names
from engine import hidden_batches,run_layer
from net import seed_all

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (acbq,arms,joint,report,run,replay,worker,prepare):module.log=quiet
RNG=np.random.default_rng

# The quantizers that produced every earlier result, with ACBQ-R as in V6.
KNOWN=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617',
    acbq='823ca8e4c326d14de574f443989c645dbd0929a8f3ecb8eb81a45312be18af40')

def spec(f):
    """Answer tokens without a tokenizer. A, B, C are the real ones, the rest are arbitrary."""
    abc=load(DATA/f/'meta.json')['labels'];letters=[[x,5000+i] for i,x in enumerate(abc)]+[[6000+2*i,6001+2*i] for i in range(20)]
    return dict(ABC=dict(labels=abc),XYZ=dict(labels=[7001,7002,7003]),**{'123':dict(labels=[7101,7102,7103])},YNM=dict(labels=[7201,7202,7203]),letters=letters)

def tiny(f,layers=3):
    seed_all(116+MODELS.index(f))
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if family(f)=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def prompts(n,seed=4,low=8,high=14):
    r=RNG(seed);return [dict(ids=[r.integers(5,20000,int(r.integers(low,high))).tolist() for _ in range(2)]) for _ in range(n)]

def tokenizers():
    """The frozen tokenizers of this machine. On a laptop, W2M_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
    out={}
    for f in FAMILIES:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2M_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

class Plan(unittest.TestCase):
    def test_same_quantizers(self):
        for k,v in KNOWN.items():self.assertEqual(sha(BASE/(k+'.py')),v)

    def test_plan(self):
        p=plan();design.validate();self.assertEqual((len(p),len(set(p)),len(set(names()))),(13,13,13));self.assertEqual([k for k in p if design.repeats(k)],[('pubqwen',1009,'LoaQ-R','MULTI')]);self.assertEqual(len(first_stage()),3)
        for f,s,a,k in p:self.assertTrue(f in MODELS and s in SEEDS and a in C['arms'] and k in KINDS)
        self.assertEqual(set_names(),['mistral-MULTI-1009.jsonl','mistral-MULTI-1031.jsonl','qwen-MULTI-1009.jsonl','qwen-MULTI-1031.jsonl','qwen-MULTI3-1009.jsonl','qwen-MULTI3-1031.jsonl'])
        self.assertEqual({(f,s) for f,s,a,_ in p if a=='Both'},{(f,s) for f in MODELS for s in SEEDS});self.assertEqual(sum(2*n for n in sizes().values()),12000)
        e=KINDS['MULTI3']['extra'];self.assertEqual(len({*e['1009'],*e['1031'],*SEEDS}),6);self.assertEqual(KINDS['MULTI3']['extra'],KINDS['X3']['extra'])

class Prompts(unittest.TestCase):
    def test_shuffled_sets(self):
        for f,t in tokenizers().items():
            rows=design.records(DATA/f/'cal2609-012.jsonl');first=prepare.texts(t,rows);show=lambda x:t.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            self.assertEqual([r['ids'] for r in prepare.one_set(t,first,'ABC',C['rotation'],2609)],[r['ids'] for r in design.records(DATA/f/'cal2609-CYC.jsonl')])      # the rotation of W2C-W2I
            blocks={1009:first,1201:first[:2],1213:first[2:5]};three=prepare.calibration(t,blocks,'MULTI3',1009);one=prepare.calibration(t,blocks,'MULTI',1009);base=prepare.one_set(t,first,'ABC',C['rotation'],1009)
            self.assertEqual(three[:len(one)],one);self.assertEqual([r['ids'] for r in three[len(one):]],[r['ids'] for s in (1201,1213) for r in prepare.one_set(t,blocks[s],'random',C['rotation'],s)]);self.assertEqual(len({r['id'] for r in three}),len(three))
            prepare.same_lengths(base,one)
            for n,(a,b) in enumerate(zip(base,one,strict=True)):
                for j,(x,y) in enumerate(zip(a['ids'],b['ids'],strict=True)):self.assertEqual([(show([p]).strip(),show([q]).strip()) for p,q in zip(x,y,strict=True) if p!=q],[(p,q) for p,q in 2*list(zip('ABC',prepare.triple(1009,n,j))) if p!=q])

    def test_older_sets_are_checked(self):
        seeds=[int(s) for s in C['older_sets']['qwen']];make=lambda s:[dict(id=f'n{i}',pid=f'{s}p{i//3}',y=i%3,ids=[[1],[2]]) for i in range(384)]
        with tempfile.TemporaryDirectory() as t,patch.object(Path,'home',lambda:Path(t)):
            box={s:C['older_sets']['qwen'][str(s)] for s in seeds}
            def run_with(rows):
                stack=[]
                for s in seeds:lines(Path(t)/box[s]['path'],rows(s));stack.append(patch.dict(box[s],sha256=sha(Path(t)/box[s]['path'])))
                for q in stack:q.start()
                try:return prepare.older('qwen')
                finally:
                    for q in stack:q.stop()
            self.assertEqual({k:len(v) for k,v in run_with(make).items()},dict.fromkeys(seeds,384))
            with self.assertRaisesRegex(ValueError,'Premise overlap qwen 1259'):run_with(lambda s:make(1009 if s==1259 else s))
            with self.assertRaisesRegex(ValueError,'Changed file'):prepare.older('qwen')

class Jobs(unittest.TestCase):
    def setUp(self):
        q=patch.dict(C,group_size=32,acbq=dict(C['acbq'],epochs=2));q.start();self.addCleanup(q.stop)

    def one(self,f,arm,**change):
        m=tiny(f);meta=load(DATA/family(f)/'meta.json')
        with patch.dict(C,acbq=dict(C['acbq'],**change)):info=worker.quantize(m,meta,prompts(12),C['arms'][arm],False)
        return m,info

    def proj(self,m):return {k:v.float() for k,v in m.state_dict().items() if k.endswith('_proj.weight')}

    def test_every_method_stays_at_two_bits(self):
        for f in MODELS:
            for a in C['arms']:
                m,info=self.one(f,a);old=tiny(f).state_dict();self.assertAlmostEqual(info['effective_bpw'],2+8*5/32,places=6)
                for k,v in m.state_dict().items():
                    self.assertEqual(torch.equal(v,old[k]),not k.endswith('_proj.weight'),k)
                    if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),4)
                self.assertIs(acbq.Affine,joint.PLAIN)

    def test_both_starts_at_loaq_and_keeps_its_codes(self):
        for f in ('pubqwen','pubmistral'):
            plain=self.proj(self.one(f,'LoaQ-R')[0])
            with patch.object(joint,'SCALE_STEP',0.):still,info=self.one(f,'Both')
            for k,v in self.proj(still).items():self.assertTrue(torch.equal(v,plain[k]),k)      # no step: LoaQ-R bit for bit
            self.assertEqual(set(info['scale_moved']+info['zero_moved']),{0.})
            m,info=self.one(f,'Both');self.assertGreater(min(info['scale_moved']),0.);self.assertEqual(set(info['zero_moved']),{0.})
            k='model.layers.0.self_attn.q_proj.weight';a,b=(x[k].reshape(-1,32) for x in (plain,self.proj(m)));ratio=torch.where(a!=0,b/a,torch.nan)      # first tuned group: one factor per 32 weights
            self.assertLess(float((torch.nan_to_num(ratio,-9.).amax(1)-torch.nan_to_num(ratio,9.).amin(1)).max()),.02)

    def test_the_loss_falls(self):
        # Not asked of ACBQ-S: on a random tiny model its zero points only add noise. On Qwen3-0.6B its loss fell by 39%.
        for f in ('pubqwen','pubmistral'):self.assertLess(max(self.one(f,'Both',epochs=6)[1]['loss_left']),1.)

    def test_zero_points_move_only_with_real_steps(self):
        self.assertGreater(max(self.one('pubqwen','ACBQ-S',epochs=40)[1]['zero_moved']),0.)
        with patch.object(joint,'ZERO_STEP',5e-5):self.assertEqual(max(self.one('pubqwen','ACBQ-S',epochs=40)[1]['zero_moved']),0.)

    def test_no_steps_is_the_start_of_acbq(self):
        with patch.object(joint,'SCALE_STEP',0.),patch.object(joint,'ZERO_STEP',0.):got=self.proj(self.one('pubqwen','ACBQ-S')[0])
        m=tiny('pubqwen');streams=hidden_batches(m,prompts(12),0,C['cal_batch']);block=m.model.layers[0]
        with torch.no_grad():
            p=acbq.begin([block],streams[:2],2,32,C['acbq'])[0];acbq.materialize(block,p,2,32)
        for n in acbq.NAMES:self.assertTrue(torch.equal(got[f'model.layers.0.{n}.weight'],block.get_submodule(n).weight.float()),n)

    def test_scoring(self):
        for f in ('pubqwen','pubmistral'):
            m=tiny(f);s=spec(family(f));rows=prompts(5);letters=torch.tensor(s['letters']);z,top=worker.read_answers(m,rows,[s['XYZ']['labels']]*5,s['letters'],0,4)
            for i,x in enumerate(rows):
                for j,ids in enumerate(x['ids']):
                    y=m.lm_head.weight.float()@m.model(input_ids=torch.tensor([ids])).last_hidden_state[0,-1].float();want=[y[k] for k in s['XYZ']['labels']]+[y[letters[p]].max() for p in range(3)]+[y[letters.flatten()].max(),y.logsumexp(0)]
                    np.testing.assert_allclose(z[i,j],[float(q) for q in want],atol=.15);self.assertGreaterEqual(float(y[top[i,j]]),float(y.max())-.3)      # BF16 padding noise only

    def test_survival_and_repeat(self):
        m=tiny('pubqwen');n=C['why_premises'];ask={k:prompts(3*n,i,8,12) for i,k in enumerate(('nli-ABC-012','nli-XYZ-012','nli-123-012','nli-ABC-120'))}
        with patch.dict(C,why_premises=2):d=worker.changes(m,dict(pad=0),ask)
        s=worker.survival(d,{k:v/2 for k,v in d.items()});self.assertEqual(set(s),{'why|'+k for k in design.FACTORS})
        for v in s.values():self.assertEqual(v.shape,(4,3));np.testing.assert_allclose(v[:,0]/v[:,1],.5,rtol=1e-5)
        x={'v':np.zeros((3,2,8),np.float32),'v-top':np.arange(6).reshape(3,2)};self.assertTrue(worker.compare('',x,x)['exact'])
        with self.assertRaisesRegex(ValueError,'does not come back'):worker.compare('',x,{'v':x['v'],'v-top':x['v-top']+1})

class Reports(unittest.TestCase):
    def outcome(self,want,go=True,**change):
        """LoaQ, Both, ...: share of questions right per run. bad: share of wrong letters on new symbols. lost: share of answers like "The" on A/B/C."""
        a=dict(LoaQ=.46,Both=.52,MULTI3=.49,ACBQS=.42,ACBQR=.36,bad={},lost={},spoil={});a.update(change);FORMATS={f:spec(f) for f in FAMILIES}
        def full(key):
            f=key if isinstance(key,str) else key[0];s=0 if isinstance(key,str) else key[1];name='BF16' if isinstance(key,str) else 'MULTI3' if key[3]=='MULTI3' else {'Both':'Both','ACBQ-S':'ACBQS','ACBQ-R':'ACBQR'}.get(key[2],'LoaQ');out={}
            for v in views():
                n=design.rows_of(v);sym,code=v.split('-')[1:];y=truth(v);u=RNG(sum(map(ord,v+str(s)))).permutation(n)/n;acc=.6 if name=='BF16' else a['spoil'].get((f,name),a[name]);said=np.stack((np.where(u<acc,y,(y+1)%3),y),1);at=report.spots(code)
                L=FORMATS[family(f)];lab=np.array(L[sym]['labels']);z=np.zeros((n,2,8),np.float32);z[...,:3]=4*np.eye(3)[said];hit=RNG(7).permutation(2*n).reshape(-1,2)<(a['bad'].get((f,name),0) if sym in NEW else 0)*2*n
                top=np.where(hit,np.array(L['letters'])[[0,1,2],0][at[said]],lab[at][said]);astray=RNG(8).permutation(2*n).reshape(-1,2)<(a['lost'].get((f,name),0) if sym=='ABC' else 0)*2*n;out[v],out[v+'-top']=z,np.where(astray,9001,top).astype(np.int32)
            return out
        with tempfile.TemporaryDirectory() as t,patch.object(design,'OLD',Path(t)/'old'),patch.object(design,'validate',quiet),patch.object(replay,'validate',quiet):
            folder=Path(t)/'work';receipts={}
            for key in (*MODELS,*before()):
                name='bf16-'+key if isinstance(key,str) else job(*key);write_npz(Path(t)/'old'/(name+'.npz'),full(key));receipts[name]=sha(Path(t)/'old'/(name+'.npz'))
            save(Path(t)/'old/receipts.json',receipts);save(folder/'inputs/formats.json',FORMATS);h=sha(folder/'inputs/formats.json');save(folder/'inputs/receipt.json',{'formats.json':h});same=dict(code='made up')
            with patch.object(design,'identity',lambda:same),patch.object(run,'identity',lambda:same),patch.dict(C['w2g']['inputs'],{'formats.json':h}):
                for k in run.META:
                    q=Path(t)/'meta'/k;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(((Path(t)/k) if k.startswith('old/') else BASE/k).read_bytes())
                done=[]
                def work(cmd,**_):
                    """Stands in for the GPU process that run.py starts."""
                    k=next(k for k in plan() if job(*k)==cmd[-1]);done.append(k);p=folder/'jobs'/(job(*k)+'.npz');write_npz(p,{**full(k),**{'why|'+n:np.tile(np.array([[.6,1,1]],np.float32),(4,1)) for n in design.FACTORS}})
                    if len(done)==2 and cut:done.pop();p.unlink();cut.clear();raise KeyboardInterrupt
                    save(p.with_suffix('.json'),dict(uid=design.check_lock(folder),job=job(*k),sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,tokens=1,loss_left=[.7,.8],scale_moved=[.1,.1],zero_moved=[0.,0.],**(dict(exact=True,agreement=1.) if design.repeats(k) else {})))
                cut=['once']
                with patch.object(run,'BASE',Path(t)/'meta'),patch.object(replay,'BASE',Path(t)/'meta'),patch.object(run,'WORK',folder),patch.object(run,'validate',quiet),patch.object(run,'check_weights',quiet),patch.object(run,'env',dict),patch.object(prepare,'check_w2g',quiet),patch.object(prepare,'check_inputs',lambda f:load(f/'inputs/receipt.json')),patch.object(run.subprocess,'run',work),patch('sys.argv',['run.py','run']):
                    with self.assertRaises(KeyboardInterrupt):run.main()
                    self.assertEqual(load(folder/'state.json')['stage'],'interrupted')
                    for _ in range(2):run.main();self.assertEqual(done,plan() if go else first_stage())      # goes on where it stopped, and a finished package runs nothing again
                    self.assertEqual(load(folder/'state.json')['stage'],'complete run' if go else 'stopped after the first stage')
                    e=load(folder/'tables/first.json');self.assertEqual(e['go'],go,e['parts']);r=replay.replay(folder/run.ZIP,Path(t)/'replay')
                    if not go:self.assertFalse((folder/'tables/decision.json').exists());return e,(folder/'tables/first.txt').read_text(encoding='utf8')
                    d=load(folder/'tables/decision.json');got=dict(idea=d['idea'],triple=d['triple']['pubqwen']['verdict'],**{f:x['verdict'] for f,x in d['both'].items()},**{'steps-'+f:(x['verdict'],x['order'],x['cured']) for f,x in d['steps'].items()})
                    self.assertEqual({k:got[k] for k in want},want);self.assertEqual(r['idea'],d['idea']);return d,(folder/'tables/summary.txt').read_text(encoding='utf8')

    def test_better(self):
        d,s=self.outcome({'idea':'BETTER','triple':'BETTER','pubqwen':'BETTER','mistral':'BETTER','steps-pubqwen':('UNDERRATED','KEPT',True)});x=d['runs']['pubqwen']['Both MULTI'];self.assertAlmostEqual(x['score']['value'],52,delta=.4);self.assertAlmostEqual(d['both']['pubqwen']['gain']['value'],6,delta=.5);self.assertEqual((x['wrong']['value'],x['strayABC']['value']),(0,0));self.assertIn('GHÉP',s);self.assertIn('lạc, A/B/C',s);self.assertAlmostEqual(d['BF16']['pubqwen']['like'],1)

    def test_other_ends(self):
        self.outcome({'idea':'PARTLY','triple':'ALIKE','pubqwen':'BETTER','pubmistral':'ALIKE','mistral':'WORSE','steps-mistral':('SAME','KEPT',False)},MULTI3=.47,ACBQS=.35,spoil={('pubmistral','Both'):.47,('mistral','Both'):.42})
        self.outcome({'idea':'PARTLY','pubqwen':'BETTER','mistral':'WORSE','pubmistral':'BETTER'},bad={('mistral','Both'):.1})
        self.outcome({'idea':'PARTLY','pubqwen':'BETTER','mistral':'WORSE','pubmistral':'BETTER'},Both=.6,lost={('mistral','Both'):.06})
        self.outcome({'idea':'NO','pubqwen':'ALIKE','steps-pubqwen':('UNDERRATED','CHANGED',True)},Both=.475,ACBQS=.5)

    def test_stop(self):
        e,s=self.outcome({},go=False,Both=.465);self.assertEqual(e['parts'],dict(clean=True,ahead=False));self.assertIn('DỪNG',s)
        self.assertEqual(self.outcome({},go=False,bad={('pubqwen','Both'):.1})[0]['parts']['clean'],False)
        e,_=self.outcome({},go=False,Both=.6,lost={('pubqwen','Both'):.06});self.assertEqual(e['parts'],dict(clean=False,ahead=True))      # only A/B/C goes astray, the score still rises

    def test_like(self):
        r=RNG(0).normal(size=(30,2,8));self.assertAlmostEqual(report.like(r,r),1);self.assertAlmostEqual(report.like(3*r+np.array([5,0,-5,0,0,0,0,0]),r),1);self.assertAlmostEqual(report.like(-r,r),-1);self.assertEqual(report.like(0*r,r),0)

if __name__=='__main__':unittest.main()
