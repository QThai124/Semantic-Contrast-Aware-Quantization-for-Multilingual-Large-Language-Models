"""CPU tests with random tiny models and made-up text. They check the code, not the hypothesis."""
import copy,gzip,itertools,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines
from design import C,DATA,FAMS,ARMS,SEEDS,plan,job,job_views,new_views,arrays,labels,validate,write_npz,read_old
from net import seed_all

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker,prepare):module.log=quiet

# Hashes from the W2B run lock: the quantizers are the ones that produced the K012 and CYC references.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')

def fake_spec(f):
    """Prompt parts read back from the stored prompts. The new symbols are arbitrary tokens."""
    n,m=(45,15) if f=='mistral' else (41,17)
    rows={c:arrays(f,'dev',c)[0]['ids'][0] for c in C['codes']}
    old=load(DATA/f/'meta.json')['labels']
    both=(29509,29528,29511,1098,1133,1102) if f=='mistral' else (32,33,34,362,425,356)     # A, B, C at line start and after a space
    abc=dict(prefix={c:x[:n] for c,x in rows.items()},suffix=rows['012'][-m:],labels=old)
    shift=lambda k:dict(prefix={c:[t+k if t in both else t for t in x] for c,x in abc['prefix'].items()},suffix=[t+k if t in both else t for t in abc['suffix']],labels=[t+k for t in old])
    return dict(ABC=abc,XYZ=shift(100),**{'123':shift(200)})

def fake_inputs(folder,text=True):
    rng=np.random.default_rng(1)
    save(folder/'inputs/formats.json',{f:fake_spec(f) for f in FAMS})
    for f in FAMS:
        for s in SEEDS if text else ():lines(folder/'inputs/text'/prepare.text_name(f,s),[dict(id=r['id'],ids=[rng.integers(5,20000,len(x)).tolist() for x in r['ids']]) for r in arrays(f,f'cal{s}')])
    d=folder/'inputs';save(d/'receipt.json',{'formats.json':sha(d/'formats.json')})
    if text:save(d/'text/receipt.json',{p.name:sha(p) for p in sorted((d/'text').iterdir())})

def tiny(f):
    seed_all(116)
    cls,conf,v=(Qwen3ForCausalLM,Qwen3Config,151936) if f=='qwen' else (MistralForCausalLM,MistralConfig,32768)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def qwen_tokenizer():
    p=os.environ.get('W2E_QWEN_TOKENIZER')
    if not p:
        try:p=prepare.find_tokenizer('qwen')
        except ValueError:return None
    t=prepare.open_tokenizer('qwen',p)
    t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return t

class Chars:
    """One token per character."""
    bos_token_id=1
    def encode(self,x,add_special_tokens=False):return [ord(c)+10 for c in x]

class Inputs(unittest.TestCase):
    def test_same_quantizers(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        validate();self.assertEqual(len(set(plan())),16);self.assertTrue(all(k[3]!='TEXT' for k in plan()[:8]))
        self.assertEqual({k:sum(x[3]==k for x in plan()) for k in ('TEXT','K012','CYC')},dict(TEXT=8,K012=4,CYC=4))

    def test_rebuild_matches_stored_prompts(self):
        for f in FAMS:
            spec=fake_spec(f);base=arrays(f,'dev')
            for c in C['codes']:self.assertEqual([x['ids'] for x in prepare.rebuild(base,spec['ABC'],spec['ABC'],c)],[x['ids'] for x in arrays(f,'dev',c)])
            for x,r in zip(prepare.rebuild(base,spec['ABC'],spec['XYZ'],'120'),arrays(f,'dev','120')):
                for a,b in zip(x['ids'],r['ids']):
                    d=[(p,q) for p,q in zip(a,b,strict=True) if p!=q];self.assertEqual([p-q for p,q in d],[100]*6)

    def test_qwen_formats(self):
        t=qwen_tokenizer()
        if t is None:self.skipTest('Qwen tokenizer not on this machine')
        s=prepare.formats('qwen',t)
        self.assertEqual(t.decode(s['XYZ']['labels']),'XYZ');self.assertEqual(t.decode(s['123']['labels']),'123')
        for k in ('XYZ','123'):
            for c in C['codes']:
                x=prepare.rebuild(arrays('qwen','dev')[:40],s['ABC'],s[k],c)
                for r in x:
                    for i in r['ids']:
                        w=t.decode(i);self.assertEqual(t.encode(w,add_special_tokens=False),i)
                        a=C['formats'][k]['symbols'];self.assertIn(''.join(f'{q} = {prepare.MEANING[int(z)]}\n' for q,z in zip(a,c)),w)

    def test_text_windows(self):
        docs={l:[f'{l}{i:05d}'*600 for i in range(3*C['cal_premises']*2+5)] for l in ('en','vi')}
        for f in FAMS:
            out=prepare.text_sets(f,Chars(),docs);used=[]
            for s in SEEDS:
                for r,o in zip(out[s],arrays(f,f'cal{s}'),strict=True):
                    self.assertEqual([len(x) for x in r['ids']],[len(x) for x in o['ids']])
                    for j,x in enumerate(r['ids']):
                        if f=='mistral':self.assertEqual(x[0],1);x=x[1:]
                        w=''.join(chr(t-10) for t in x);self.assertIn('en' if j==0 else 'vi',w)
                        used.append(w[w.index('en' if j==0 else 'vi'):][:7])
            self.assertEqual(len(set(used)),len(used))     # every window has its own document, also across seeds
        self.assertEqual(prepare.text_sets('qwen',Chars(),docs),prepare.text_sets('qwen',Chars(),docs))

    def test_text_files_are_checked(self):
        with tempfile.TemporaryDirectory() as t,patch.object(prepare,'TEXT',Path(t)):
            with self.assertRaisesRegex(ValueError,'Missing'):prepare.source_files()
            for x in C['text']['files'].values():(Path(t)/Path(x['path']).name).write_bytes(b'x')
            with self.assertRaisesRegex(ValueError,'Changed text file'):prepare.source_files()

    def test_prepare_and_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.gz'
            with gzip.open(p,'wt',encoding='utf8') as h:
                for i in range(3*C['cal_premises']*2+3):h.write(json.dumps(dict(text=f'{i:05d} '*700))+'\n')
                h.write(json.dumps(dict(text='short'))+'\n')
            self.assertEqual(len(prepare.documents(p,3000)),3*C['cal_premises']*2+3)
            with patch.object(prepare,'open_tokenizer',lambda f,x:Chars()),patch.object(prepare,'formats',lambda f,x:fake_spec(f)):
                self.assertEqual(set(prepare.prepare_labels(Path(t)/'work',paths=dict.fromkeys(FAMS,t))),{'formats.json'})
                got=prepare.prepare_text(Path(t)/'work',paths=dict.fromkeys(FAMS,t),files=dict(en=p,vi=p))
            self.assertEqual(len(got),4);self.assertEqual(prepare.check_text(Path(t)/'work'),got)
            for q,name,check in (('text/qwen-text2609.jsonl','text',prepare.check_text),('formats.json','label',prepare.check_labels)):
                q=Path(t)/'work/inputs'/q;q.write_bytes(q.read_bytes()+b' ')
                with self.assertRaisesRegex(ValueError,f'Changed {name} inputs'):check(Path(t)/'work')

class EndToEnd(unittest.TestCase):
    def test_jobs(self):
        with patch.dict(C,group_size=32),tempfile.TemporaryDirectory() as t:
            folder=Path(t);fake_inputs(folder)
            for f in FAMS:
                meta=load(DATA/f/'meta.json');view={}
                for v in ('210','XYZ-210'):
                    rows,k=worker.dev(folder,f,v,meta);view[v]=(rows[:2],k)
                self.assertEqual(view['XYZ-210'][1]['labels'],[x+100 for x in meta['labels']]);self.assertEqual(view['210'][1],meta)
                for a,c in (('GPTAQ-R','TEXT'),('LoaQ-R','TEXT'),('LoaQ-R','CYC')):
                    m=tiny(f);before=copy.deepcopy(m.state_dict())
                    out,info=worker.execute(m,meta,worker.calibration(folder,f,2609,c)[:9],view,a,False)
                    self.assertEqual({k:x.shape for k,x in out.items()},{'210':(2,2,3),'XYZ-210':(2,2,3)});self.assertTrue(2<info['effective_bpw']<3.5)
                    for k,v in m.state_dict().items():self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)

    def test_scores_use_the_new_symbols(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);fake_inputs(folder);f='qwen';m=tiny(f);meta=load(DATA/f/'meta.json')
            rows,k=worker.dev(folder,f,'XYZ-201',meta);rows=rows[:3]
            got=worker.evaluate(m,rows,'XYZ-201',k)
            for i,r in enumerate(rows):
                for j,x in enumerate(r['ids']):
                    h=m.model(input_ids=torch.tensor([x])).last_hidden_state[0,-1].float()
                    want=[float(h@m.lm_head.weight[k['labels']['201'.index(str(c))]].float()) for c in range(3)]
                    np.testing.assert_allclose(got[i,j],want,atol=.15)     # BF16 padding noise only

    def test_repeat_check(self):
        x={v:np.random.default_rng(0).normal(size=(50,2,3)).astype(np.float32) for v in ('012','210')}
        self.assertTrue(worker.repeat('a',x,x)['exact'])
        with self.assertRaisesRegex(ValueError,'no longer matches'):worker.repeat('a',x,{k:-v for k,v in x.items()})

class Reports(unittest.TestCase):
    def make(self,folder,text,new,bf16={'XYZ':1.,'123':1.}):
        """Fake logits. text = weight of BF16 in the TEXT runs, new = weight of BF16 on the new labels, bf16 = how readable each format is."""
        rng=np.random.default_rng(3);fake_inputs(folder)
        payload=dict(files=design.identity(),protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
        def put(name,values,**k):
            p=folder/'jobs'/(name+'.npz');write_npz(p,values)
            save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,exact=True,agreement=1.,max_abs=0.,**k))
        mix=lambda b,g,w:(w*b+(1-w)*g).astype(np.float32)
        noise=lambda:(8*rng.normal(size=(1200,2,3))).astype(np.float32)
        used=None
        for fmt in C['formats']:
            top={f:{c:mix(read_old(f)[c],noise(),bf16[fmt]) for c in C['codes']} for f in FAMS}
            for f in FAMS:put(f'bf16-{f}-{fmt}',{**{v:read_old(f)[v] for v in ('012','210')},**{f'{fmt}-{c}':top[f][c] for c in C['codes']}})
            used=report.choose_format(folder,uid)[0]
            if used:break
        if not used:return uid,None
        for f,s,a,c in plan():
            g=read_old(f,s,a,'K012');b=read_old(f)
            old={v:mix(b[v],g[v],text) for v in C['views']} if c=='TEXT' else {v:read_old(f,s,a,c)[v] for v in ('012','210')}
            put(job(f,s,a,c),{**old,**{f'{used}-{k}':mix(top[f][k],noise(),new) for k in C['codes']}},format=used,**(dict(text_sha=load(folder/'inputs/text/receipt.json')[prepare.text_name(f,s)]) if c=='TEXT' else {}))
        return uid,used

    def test_outcomes_and_replay(self):
        for text,new,want in ((.97,.97,'NARROW_FINDING'),(0.,1.,'FINDING_PAPER'),(0.,.3,'BOTH_GOALS')):
            with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=300):
                folder=Path(t)/'work';_,used=self.make(folder,text,new);self.assertEqual(used,'XYZ')
                run.export(folder);d=load(folder/'tables/decision.json')
                self.assertEqual(d['decision'],want)
                self.assertEqual(replay.replay(folder/run.ZIP,Path(t)/'replay')['decision'],want)

    def test_format_choice(self):
        with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=300):
            folder=Path(t)/'work';_,used=self.make(folder,0.,.97,{'XYZ':0.,'123':1.});self.assertEqual(used,'123')
            run.export(folder);self.assertEqual(load(folder/'tables/decision.json')['format'],'123')
        with tempfile.TemporaryDirectory() as t:
            uid,used=self.make(Path(t)/'work',0.,.9,{'XYZ':0.,'123':0.});self.assertIsNone(used)
            self.assertEqual(set(report.choose_format(Path(t)/'work',uid)[1]),{'XYZ','123'})

    def test_rule(self):
        d=lambda t,h,r:report.decide(*(dict(zip(FAMS,x)) for x in (t,h,r)))[2]
        T,N=(1,1),(0,0)
        self.assertEqual([d(T,T,N),d(T,N,T),d(N,T,N),d(N,N,T),d((1,0),T,N),d(N,(1,0),(0,1)),d(N,N,N)],
            ['NARROW_FINDING','NARROW_FINDING','FINDING_PAPER','BOTH_GOALS','UNCLEAR','UNCLEAR','UNCLEAR'])

    def test_thresholds(self):
        """Fixed before the run from stored logits: best CYC minus 2, and the CYC loss on A/B/C plus 3 and plus 5."""
        y=labels();j=lambda x:np.mean([100*report.hits(x[v],y).mean() for v in C['codes']])
        for f in FAMS:
            cyc={a:np.mean([j(read_old(f,s,a,'CYC')) for s in SEEDS]) for a in ARMS};loss=j(read_old(f))-cyc['LoaQ-R']
            self.assertEqual(max(cyc,key=cyc.get),'LoaQ-R')
            self.assertAlmostEqual(C['text_enough_at_least'][f],max(cyc.values())-2,delta=.051)
            self.assertAlmostEqual(C['labels_hold_loss_at_most'][f],loss+3,delta=.051)
            self.assertAlmostEqual(C['labels_room_loss_at_least'][f],loss+5,delta=.051)

if __name__=='__main__':unittest.main()
