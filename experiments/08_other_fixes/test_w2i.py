"""CPU tests with random tiny models and made-up answers. They check the code, not the hypothesis."""
import copy,gzip,json,os,random,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import acbq,arms,design,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines,records
from design import C,DATA,KINDS,FAMILIES,PUBLIC,MODELS,SEEDS,CODES,NEW,plan,job,views,truth,family,arrays,write_npz,sizes,probe_sizes,references,used_models,set_names,old_name
from net import seed_all

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (acbq,arms,report,run,replay,worker,prepare):module.log=quiet
RNG=np.random.default_rng

# Hashes from the W2B run lock, and of ACBQ-R in V6: the quantizers are the ones that produced every earlier result.
KNOWN=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617',
    acbq='823ca8e4c326d14de574f443989c645dbd0929a8f3ecb8eb81a45312be18af40')

def spec(f):
    """Answer tokens without a tokenizer. A, B, C are the real ones, the rest are arbitrary."""
    abc=load(DATA/f/'meta.json')['labels'];letters=[[x,5000+i] for i,x in enumerate(abc)]+[[6000+2*i,6001+2*i] for i in range(20)]
    return dict(ABC=dict(lead=[],labels=abc),XYZ=dict(lead=[],labels=[7001,7002,7003]),**{'123':dict(lead=[],labels=[7101,7102,7103])},YNM=dict(lead=[],labels=[7201,7202,7203]),letters=letters)

def tiny(f,layers=3):
    seed_all(116+MODELS.index(f))
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if family(f)=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def tokenizers():
    """The frozen tokenizers of this machine. On a laptop, W2I_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
    out={}
    for f in FAMILIES:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2I_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

def prompts(n,seed=4,low=8,high=14):
    r=RNG(seed);return [dict(ids=[r.integers(5,20000,int(r.integers(low,high))).tolist() for _ in range(2)]) for _ in range(n)]

class Plan(unittest.TestCase):
    def test_same_quantizers(self):
        for k,v in KNOWN.items():self.assertEqual(sha(BASE/(k+'.py')),v)

    def test_plan(self):
        p=plan();self.assertEqual((len(set(p)),len({job(*k) for k in p})),(len(p),len(p)));self.assertTrue(all(design.part_of(k) in C['parts'] for k in p))
        self.assertEqual(sum(2*n for n in sizes().values()),12000);self.assertEqual(len(views()),19);self.assertEqual(truth('nli-YNM-012').tolist(),[0,1,2]*200)
        for f,s,a,k in p:self.assertTrue(f in MODELS and s in SEEDS and a in C['arms'] and k in KINDS)
        self.assertEqual({design.data_kind(k) for k in ('DAMP10','DAMP100','CYC3','CYC')},{'CYC'});self.assertFalse(any('DAMP' in n for n in set_names()))
        for f in used_models():self.assertIn('bf16-'+f,references())
        for s,e in KINDS['X3']['extra'].items():self.assertFalse(set(e)&{int(s)})
        self.assertFalse(set(KINDS['X3']['extra']['1009'])&set(KINDS['X3']['extra']['1031']));self.assertEqual([sum(prepare.picked(i,k,128) for i in range(128)) for k in (0,4,16,64)],[0,4,16,64])

class Prompts(unittest.TestCase):
    def one(self,f):
        t=tokenizers().get(f)
        if t is None:self.skipTest(f'No {f} tokenizer on this machine')
        rows=arrays(f,'cal2609');first=prepare.texts(t,rows);blocks={1009:first,1201:first[:2],1213:first[2:5]};show=lambda x:t.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        self.assertEqual([r['ids'] for r in prepare.calibration(f,t,{2609:first},'CYC',2609)],[r['ids'] for r in arrays(f,'cal2609','CYC')])      # the rotation of W2C-W2G
        self.assertEqual([r['ids'] for r in prepare.calibration(f,t,{2609:first},'K012',2609)],[r['ids'] for r in rows])                       # the code-012 set of V6
        make=lambda k,docs=None:prepare.calibration(f,t,blocks,k,1009,docs);base=make('CYC')
        differ=lambda a,b:[[(show([p]).strip(),show([q]).strip()) for p,q in zip(u,v,strict=True) if p!=q] for u,v in zip(a['ids'],b['ids'],strict=True)]
        many=make('MULTI');seen=set()
        for n,(x,z) in enumerate(zip(base,many,strict=True)):
            for j,d in enumerate(differ(x,z)):s3=prepare.triple(1009,n,j);seen|=set(s3);self.assertEqual(d,[(p,q) for p,q in 2*list(zip('ABC',s3)) if p!=q])
        self.assertEqual(seen,set(C['letters']))
        for k,n in (('MIX4',4),('MIX16',16)):
            got=make(k);changed={i//3 for i,(a,b) in enumerate(zip(base,got,strict=True)) if a['ids']!=b['ids']};self.assertEqual(len(changed),n);self.assertEqual({i%3 for i in changed},{0,1,2})
            for i in changed:self.assertEqual(got[3*i:3*i+3],many[3*i:3*i+3])
        for x,z in zip(base,make('KPR'),strict=True):self.assertEqual(differ(x,z),[2*list(zip('ABC','KPR'))]*2)
        for i,(x,z) in enumerate(zip(base,make('TWO'),strict=True)):self.assertEqual(differ(x,z),[2*list(zip('ABC','KPR')) if i//3%2 else []]*2)
        three=make('X3');self.assertEqual(len(three),3*(128+2+3));self.assertEqual([r['ids'] for r in three],[r['ids'] for r in base+prepare.calibration(f,t,blocks,'CYC',1201)+prepare.calibration(f,t,blocks,'CYC',1213)])
        w=show(make('K210')[4]['ids'][1]);p,h=first[1][1];self.assertIn('\nA = contradicted by the premise\nB = neither entailed nor contradicted\nC = entailed by the premise\n',w);self.assertIn(f'\nPremise: {p}\nHypothesis: {h[1]}\n',w)
        r=random.Random(1);words=['nhà','the','cat','trên','đường','house','and','một'];docs={k:[' '.join(r.choice(words) for _ in range(900)) for _ in range(5)] for k in ('en','vi')};docs.update({k+'-order':list(range(5))*800 for k in ('en','vi')})
        plain=make('TEXT',docs);prepare.same_lengths(base,plain);self.assertEqual([a['ids']==b['ids'] for a,b in zip(base,plain,strict=True)],[i//3%2==0 for i in range(384)])
        self.assertTrue(all('Premise' not in show(x) for r in plain[3:6] for x in r['ids']));self.assertEqual(plain[3]['ids'][0][0]==t.bos_token_id,f=='mistral')
        with patch.dict(docs,{'en-order':[0]}),self.assertRaisesRegex(ValueError,'Too few long en'):make('TEXT',docs)

    def test_qwen(self):self.one('qwen')
    def test_mistral(self):self.one('mistral')

    def test_older_sets_are_checked(self):
        seeds=[int(s) for s in C['older_sets']['qwen']];dev=sorted(design.premises()['dev'])[0];make=lambda s:[dict(id=f'n{i}',pid=f'{s}p{i//3}',y=i%3,ids=[[1],[2]]) for i in range(384)]
        with tempfile.TemporaryDirectory() as t,patch.object(Path,'home',lambda:Path(t)):
            box={s:C['older_sets']['qwen'][str(s)] for s in seeds}
            def run_with(rows):
                stack=[]
                for s in seeds:lines(Path(t)/box[s]['path'],rows(s));stack.append(patch.dict(box[s],sha256=sha(Path(t)/box[s]['path'])))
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

    def test_documents(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json.gz'
            with gzip.open(p,'wt',encoding='utf8') as h:h.write(''.join(json.dumps(dict(text=x))+'\n' for x in ('short','một  hai\n'*800)))
            self.assertEqual(prepare.documents(p),[('một hai '*800).strip()])

class Jobs(unittest.TestCase):
    def setUp(self):
        q=patch.dict(C,group_size=32,acbq=dict(C['acbq'],epochs=1));q.start();self.addCleanup(q.stop)

    def test_methods(self):
        for f,a,damping in (('pubqwen','LoaQ-R',.01),('pubmistral','LoaQ-R',1.),('mistral','GPTQ',.01),('qwen','ACBQ-R',.01),('pubmistral','ACBQ-R',.01)):
            m=tiny(f);before=copy.deepcopy(m.state_dict());meta=load(DATA/family(f)/'meta.json');info=worker.quantize(m,meta,prompts(12),design.arm(f,a),damping,False)
            self.assertTrue(2<info['effective_bpw']<3.5);self.assertEqual(info['damping'],damping)
            for k,v in m.state_dict().items():
                self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)
                if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),4)

    def test_damping_pulls_towards_the_original(self):
        f='pubqwen';drift=[]
        for damping in (.01,1.,100.):
            m=tiny(f);w={k:v.float() for k,v in copy.deepcopy(m.state_dict()).items()};worker.quantize(m,load(DATA/'qwen/meta.json'),prompts(12),design.arm(f,'LoaQ-R'),damping,False)
            drift.append(sum(float((v.float()-w[k]).square().sum()) for k,v in m.state_dict().items() if k.endswith('_proj.weight')))
        self.assertGreater(drift[0],drift[1]);self.assertGreater(drift[1],drift[2])

    def test_scoring_and_blur(self):
        for f in ('pubqwen','pubmistral'):
            m=tiny(f);s=spec(family(f));rows=prompts(5);letters=torch.tensor(s['letters']);r=RNG(3);blur=[[(sorted(r.choice(8,6,replace=False).tolist()),r.integers(0,2,6).tolist()) for _ in range(2)] for _ in rows]
            for b in (None,blur):
                z,top=worker.read_answers(m,rows,[s['XYZ']['labels']]*5,s['letters'],0,4,b)
                for i,x in enumerate(rows):
                    for j,ids in enumerate(x['ids']):
                        e=m.get_input_embeddings()(torch.tensor([ids])).clone()
                        if b:
                            for at,kind in zip(*b[i][j]):e[0,at]=m.get_input_embeddings().weight[letters[:,kind]].float().mean(0).to(e.dtype)
                        y=m.lm_head.weight.float()@m.model(inputs_embeds=e).last_hidden_state[0,-1].float()
                        want=[y[k] for k in s['XYZ']['labels']]+[y[letters[p]].max() for p in range(3)]+[y[letters.flatten()].max(),y.logsumexp(0)]
                        np.testing.assert_allclose(z[i,j],[float(q) for q in want],atol=.15);self.assertGreaterEqual(float(y[top[i,j]]),float(y.max())-.3)      # BF16 padding noise only
        self.assertEqual(worker.symbol_spots([9,1,8,2,3,4,5,6,7],[9,11,8,12,13,14,15,16,7],[[1,2],[3,4],[5,6]]),([1,3,4,5,6,7],[0,1,0,1,0,1]))
        with self.assertRaisesRegex(ValueError,'Expected six'):worker.symbol_spots([1,2],[1,3],[[2,3]])

    def test_probe(self):
        f='pubqwen';m=tiny(f);s=spec('qwen');r=RNG(5);abc=[x for p in s['letters'][:3] for x in p]
        def pair(n):
            a=prompts(n,int(r.integers(99)),10,14);b=copy.deepcopy(a)
            for x,y in zip(a,b):
                for u,v in zip(x['ids'],y['ids']):u[1:7]=abc;v[1:7]=range(9000,9006)
            return a,b
        ask={}
        for c in CODES:ask[f'nli-ABC-{c}'],ask[f'nli-XYZ-{c}']=pair(3)
        cyc,kpr=pair(6);out=worker.probe(m,dict(pad=0),s,ask,dict(CYC=cyc,KPR=kpr,MULTI=cyc))
        self.assertEqual({k for k in out if not k.endswith('-top')},set(probe_sizes()))
        for c in CODES:np.testing.assert_allclose(out[f'blur|nli-ABC-{c}'][...,3:],out[f'blur|nli-XYZ-{c}'][...,3:],atol=1e-6)      # blurred prompts are the same prompt
        self.assertTrue(np.array_equal(out['blur|CYC-top'],out['blur|KPR-top']));self.assertTrue(np.array_equal(out['clear|CYC'],out['clear|MULTI']));self.assertFalse(np.array_equal(out['clear|CYC'],out['clear|KPR']))

    def test_survival(self):
        for f in ('pubqwen','pubmistral'):
            m=tiny(f);n=C['why_premises'];ask={k:prompts(3*n,i,8,12) for i,k in enumerate(('nli-ABC-012','nli-XYZ-012','nli-123-012','nli-ABC-120'))}
            with patch.dict(C,why_premises=2):
                self.assertEqual({k:(len(a),len(b)) for k,(a,b) in worker.pairs(ask).items()},dict(letters=(6,6),digits=(6,6),code=(6,6),content=(2,2)))
                z=worker.last_states(m,ask['nli-ABC-012'][:6],0);self.assertEqual(z.shape,(6,2,4,32))
                for i in (0,5):
                    for j in (0,1):
                        hs=m.model(input_ids=torch.tensor([ask['nli-ABC-012'][i]['ids'][j]]),output_hidden_states=True).hidden_states;np.testing.assert_allclose(z[i,j].numpy(),torch.stack([h[0,-1] for h in hs]).float().numpy(),atol=.06)
                d=worker.changes(m,dict(pad=0),ask);s=worker.survival(d,d);self.assertEqual(set(s),{'why|'+k for k in design.FACTORS})
                for v in s.values():self.assertEqual(v.shape,(4,3));np.testing.assert_allclose(v[:,0],v[:,1]);np.testing.assert_allclose(v[:,2],v[:,1])
                h=worker.survival(d,{k:v/2 for k,v in d.items()})['why|letters'];np.testing.assert_allclose(h[:,0]/h[:,1],.5,rtol=1e-5);np.testing.assert_allclose(h[:,2]/h[:,1],.25,rtol=1e-5)

    def test_repeat(self):
        x={'v':np.zeros((3,2,8),np.float32),'v-top':np.arange(6).reshape(3,2)};self.assertTrue(worker.compare('',x,x)['exact'])
        with self.assertRaisesRegex(ValueError,'does not come back'):worker.compare('',x,{'v':x['v'],'v-top':x['v-top']+1})
        self.assertTrue(design.repeats(('pubqwen',1009,'LoaQ-R','KPR')));self.assertFalse(design.repeats(('pubqwen',1009,'ACBQ-R','CYC')) or design.repeats(('pubqwen',1009,'LoaQ-R','CYC3')))

class Reports(unittest.TestCase):
    def outcome(self,want,**change):
        """share of wrong letters per calibration, share of right answers on A/B/C per calibration."""
        a=dict(X3=.2,DAMP10=.2,DAMP100=.15,TEXT=.2,MIX4=.05,MIX16=.01,MULTI=0.,CYC=.2,KPR=0.,K012=.3,K210=.02,ABC={'K012':.45},teacher=(.2,0.));a.update(change)
        def rows(f,a_,k,s,v):
            n=design.rows_of(v);sym,code=v.split('-')[1:];y=truth(v);u=RNG(sum(map(ord,v+str(s)))).permutation(n)/n
            bad=0 if k=='BF16' or sym not in NEW else a['teacher'][k=='MULTI'] if a_=='ACBQ-R' else a.get(k,.2);acc=.7 if k=='BF16' else a['ABC'].get(k,.6) if sym=='ABC' else .6
            said=np.stack((y,np.where(u<acc,y,(y+1)%3)),1);at=report.spots(code);lab=np.array(FORMATS[family(f)][sym]['labels']);z=np.zeros((n,2,8),np.float32);z[...,:3]=4*np.eye(3)[said];z[...,6]=2
            hit=RNG(7).permutation(2*n).reshape(-1,2)<bad*2*n;return z,np.where(hit,np.array(FORMATS[family(f)]['letters'])[[0,1,2],0][at[said]],lab[at][said]).astype(np.int32)
        FORMATS={f:spec(f) for f in FAMILIES}
        def full(f,a_,k,s):
            out={}
            for v in views():out[v],out[v+'-top']=rows(f,a_,k,s,v)
            return out
        with tempfile.TemporaryDirectory() as t,patch.object(design,'OLD',Path(t)/'old'),patch.object(design,'validate',quiet),patch.object(replay,'validate',quiet):
            folder=Path(t)/'work';receipts={}
            for name in references():
                f=name.split('-')[1] if name.startswith('bf16') else name.split('-')[0];k='BF16' if name.startswith('bf16') else name.rsplit('-',1)[1];p=Path(t)/'old'/(name+'.npz');write_npz(p,full(f,'LoaQ-R',k,0 if k=='BF16' else int(name.split('-')[1])));receipts[name]=sha(p)
            save(Path(t)/'old/receipts.json',receipts);save(folder/'inputs/formats.json',FORMATS);save(folder/'inputs/receipt.json',{'formats.json':sha(folder/'inputs/formats.json')})
            same=dict(code='made up');q=patch.object(design,'identity',lambda:same);q.start();self.addCleanup(q.stop)
            payload=dict(files=same,protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={});uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
            def put(name,x,**info):
                p=folder/'jobs'/(name+'.npz');write_npz(p,x);save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,tokens=1,damping=.01,**info))
            for k in plan():
                left=1-3*a.get(k[3],.2);why={'why|'+n:np.tile(np.array([[left,1,1]],np.float32),(4,1)) for n in design.FACTORS}
                put(job(*k),{**full(k[0],k[2],k[3],k[1]),**why},**(dict(exact=True,agreement=1.) if design.repeats(k) else {}))
            for f in used_models():
                L=np.array(FORMATS[family(f)]['letters']);out={}
                for v,n in probe_sizes().items():
                    out[v]=np.zeros((n,2,8),np.float32);tag,k=v.split('|');place=truth('nli-YNM-012')[:n]%3;top=np.stack((L[place,0],L[place,1]),1)
                    if k in ('KPR','MULTI') and tag=='clear':top=np.full((n,2),L[10,0])
                    out[v+'-top']=top.astype(np.int32)
                put('probe-'+f,out)
            box={k:(folder.parent/k if k.startswith('old/') else BASE/k) for k in run.META}
            for k,p in box.items():
                if k.startswith('old/'):(Path(t)/'meta'/k).parent.mkdir(parents=True,exist_ok=True)
                q=Path(t)/'meta'/k;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
            with patch.object(run,'BASE',Path(t)/'meta'),patch.object(replay,'BASE',Path(t)/'meta'):
                run.export(folder);d=load(folder/'tables/decision.json');got=dict(idea=d['idea'],**{f'{f}-{k}':r['verdict'] for f,x in d['remedies'].items() for k,r in x.items()},**{'codes-'+f:x['verdict'] for f,x in d['codes'].items()},**{'enough-'+f:k for f,k in d['enough'].items()},**{k:(x['verdict'],x['cured']) for k,x in d['methods'].items()})
                self.assertEqual({k:got.get(k) for k in want},want);r=replay.replay(folder/run.ZIP,Path(t)/'replay');self.assertEqual(r['idea'],d['idea'])
            return d,(folder/'tables/summary.txt').read_text(encoding='utf8')

    def test_best(self):
        d,s=self.outcome({'idea':'BEST','pubqwen-X3':'NO','pubqwen-DAMP100':'NO','pubqwen-MIX4':'PARTLY','pubqwen-MIX16':'CURED','pubmistral-MULTI':'CURED','pubqwen-KPR':'CURED','codes-pubqwen':'HABIT','enough-pubqwen':'MIX16','pubqwen ACBQ-R':('AFFECTED',True),'pubmistral GPTQ':('AFFECTED',True)})
        r=d['remedies']['pubqwen'];self.assertAlmostEqual(r['CYC']['wrong']['value'],20,delta=.6);self.assertEqual(len(r['X3']['wrong']['each']),2);self.assertEqual(d['blurred']['pubqwen']['same'],dict(CYC=100,KPR=0,MULTI=0));self.assertEqual(d['blurred']['pubqwen']['writes_ABC'],100);self.assertIn('BEST',s);self.assertIn('Lặp lại 6 lượt W2G: 6 lượt trùng từng bit',s);self.assertAlmostEqual(d['survival']['runs']['pubqwen-1009-LoaQ-R-MULTI']['letters'],1);self.assertLess(d['survival']['rank_correlation']['pubqwen']['value'],-.8);self.assertEqual(d['survival']['forecast'],'GOOD')

    def test_others(self):
        self.outcome({'idea':'EQUAL','pubqwen-DAMP100':'CURED','codes-pubqwen':'CONSTANT','enough-pubqwen':'MIX4'},DAMP100=0.,MIX4=0.,ABC={'K012':.45,'K210':.45})
        self.outcome({'idea':'NOT_CURED','pubqwen-MULTI':'NO','codes-pubqwen':'UNCLEAR','qwen ACBQ-R':('UNCLEAR',False)},MULTI=.15,MIX16=.15,ABC={'K012':.6,'K210':.6},teacher=(.1,.1))
        self.outcome({'idea':'NOT_SEEN','pubqwen-X3':'NOT_SEEN','pubqwen ACBQ-R':('NOT_SEEN',False)},CYC=.01,teacher=(.01,.01))

    def test_letters(self):
        s=spec('qwen');top=np.array([[s['letters'][0][1],s['letters'][22][0]],[99,s['XYZ']['labels'][0]]]);self.assertEqual(report.letter(top,s).tolist(),[[0,22],[-1,-1]])

if __name__=='__main__':unittest.main()
