"""CPU tests with random tiny models and made-up text. They check the code, not the hypothesis."""
import copy,gzip,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines
from design import C,DATA,TEAM,MODELS,CODES,FORMATS,SEEDS,FROZEN,plan,job,views,family,arrays,labels,validate,write_npz,read_old,scored,rows_of
from net import seed_all,score

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker,prepare):module.log=quiet

# Hashes from the W2B run lock: the quantizers are the ones that produced every earlier LoaQ-R result.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')

def fake_spec(f):
    """Prompt parts read back from the stored prompts. The new symbols are arbitrary tokens."""
    n,m=(45,15) if f=='mistral' else (41,17)
    rows={c:arrays(f,'dev',c)[0]['ids'][0] for c in CODES}
    old=load(DATA/f/'meta.json')['labels']
    both=(29509,29528,29511,1098,1133,1102) if f=='mistral' else (32,33,34,362,425,356)     # A, B, C at line start and after a space
    abc=dict(prefix={c:x[:n] for c,x in rows.items()},suffix=rows['012'][-m:],labels=old,lead=[])
    shift=lambda k:dict(prefix={c:[t+k if t in both else t for t in x] for c,x in abc['prefix'].items()},suffix=[t+k if t in both else t for t in abc['suffix']],labels=[t+k for t in old],lead=[])
    return dict(ABC=abc,XYZ=shift(100),**{'123':shift(200)})

def fake_sets(f,window=256):
    """Stand-ins for the sets that need the tokenizers or files of other packages."""
    rng=np.random.default_rng(1);spec=fake_spec(f);plain=lambda rows:[dict(id=r['id'],ids=r['ids']) for r in rows];out={}
    noise=lambda rows:[dict(id='t',ids=[rng.integers(5,20000,len(x)).tolist() for x in r['ids']]) for r in rows]
    for k,s in enumerate(SEEDS):
        one=plain(arrays(f,f'cal{FROZEN[k%2]}'));cyc=prepare.rotate(one,spec['ABC'])
        out.update({prepare.set_name(f,s,'K012'):one,prepare.set_name(f,s,'CYC'):cyc})
        out[prepare.set_name(f,s,'MULTI')]=[dict(r,ids=prepare.rebuild([o],spec['ABC'],spec['XYZ'],r['code'])[0]['ids']) for r,o in zip(cyc,one)]
        if s in FROZEN:out[prepare.set_name(f,s,'MIX')]=prepare.mix(one,noise(one))
    out[prepare.set_name(f,SEEDS[0],'LONG')]=[dict(id=str(i),ids=rng.integers(5,20000,(2,window)).tolist()) for i in range(C['long']['windows'])]
    return out

def fake_inputs(folder,window=256):
    d=folder/'inputs';save(d/'formats.json',{f:fake_spec(f) for f in TEAM})
    for f in TEAM:
        for k,rows in fake_sets(f,window).items():lines(d/'cal'/k,rows)
    save(d/'receipt.json',{'formats.json':sha(d/'formats.json'),**{'cal/'+k:sha(d/'cal'/k) for k in prepare.set_names()}})

def tiny(f):
    seed_all(116)
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if f=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def tokenizers():
    """The frozen tokenizers of this machine. On a laptop, W2F_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
    out={}
    for f in TEAM:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2F_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

class Chars:
    """One token per character."""
    bos_token_id=1
    def encode(self,x,add_special_tokens=False):return [ord(c)+10 for c in x]

class Inputs(unittest.TestCase):
    def test_same_quantizers_and_plan(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        validate();p=plan();self.assertEqual((len(p),len(set(p)),len(plan(False))),(38,38,26))
        self.assertEqual({k[1] for k in p[:14]},set(FROZEN));self.assertEqual({k[1] for k in p[14:28]},set(SEEDS[2:]))
        self.assertEqual([sum(k[0]==f and k[2]==2 and k[3]==c for k in p) for f in MODELS for c in ('K012','CYC','MULTI','MIX','LONG')],[0,4,4,2,1, 0,4,4,2,1, 4,4,4,0,0])
        self.assertEqual({k[3] for k in p if k[2]==3},{'K012'});self.assertEqual(sum(design.stored(*k) for k in p),4)
        o=scored();self.assertEqual((len(o),len(set(o)),max(o)<400),(200,200,True));self.assertTrue(np.array_equal(labels()[rows_of(o)],np.tile([0,1,2],200)))

    def test_rotation_is_the_frozen_set(self):
        for f in TEAM:
            for s in FROZEN:self.assertEqual([(r['id'],r['code'],r['ids']) for r in prepare.rotate(arrays(f,f'cal{s}'),fake_spec(f)['ABC'])],[(r['id'],r['code'],r['ids']) for r in arrays(f,f'cal{s}','CYC')])

    def test_many_symbols(self):
        found=tokenizers()
        if not found:self.skipTest('No frozen tokenizer on this machine')
        for f,t in found.items():
            spec=prepare.formats(f,t);base=arrays(f,'cal2609');cyc=arrays(f,'cal2609','CYC');got=prepare.many(base,t,spec,2609);seen={}
            self.assertEqual(''.join(t.decode([x]).strip() for x in spec['XYZ']['labels']+spec['123']['labels']),'XYZ123')
            for i,(r,c) in enumerate(zip(got,cyc,strict=True)):
                self.assertEqual((r['id'],r['code']),(c['id'],c['code']))
                for j,(a,b) in enumerate(zip(r['ids'],c['ids'],strict=True)):
                    s=prepare.letters(2609,i,j);diff=[(t.decode([p]).strip(),t.decode([q]).strip()) for p,q in zip(a,b,strict=True) if p!=q]
                    self.assertEqual(diff,[(x,y) for x,y in 2*list(zip(s,'ABC')) if x!=y])      # the six symbol tokens and nothing else
                    self.assertEqual(len(set(s)),3)
                    for k,x in enumerate(s):seen[k,x]=seen.get((k,x),0)+1
                if i%40==0:
                    w=t.decode(r['ids'][1]);s=prepare.letters(2609,i,1);rows=''.join(f'{q} = {prepare.MEANING[int(z)]}\n' for q,z in zip(s,r['code']))
                    self.assertIn(rows+'Premise:',w);self.assertIn(f'Answer with one letter only, {s[0]}, {s[1]} or {s[2]}.',w)
            self.assertEqual({x for _,x in seen},set('ABCDEFGHIJKLMNOPQRSTUVW'));self.assertEqual(len(seen),69);self.assertGreater(min(seen.values()),12)
            self.assertNotEqual([prepare.letters(2609,i,0) for i in range(9)],[prepare.letters(2621,i,0) for i in range(9)])

    def test_mix(self):
        for f in TEAM:
            a=[dict(id=r['id'],ids=r['ids']) for r in arrays(f,'cal2621')];b=[dict(id='t',ids=[[7]*len(x) for x in r['ids']]) for r in a];m=prepare.mix(a,b)
            task=[r['id']!='t' for r in m];self.assertEqual(sum(task),3*49);self.assertTrue(all(len(set(task[i:i+3]))==1 for i in range(0,384,3)))
            self.assertTrue(all(sum(task[i:i+96]) in (36,39) for i in range(0,384,96)));self.assertEqual([[len(x) for x in r['ids']] for r in m],[[len(x) for x in r['ids']] for r in a])
            with self.assertRaisesRegex(ValueError,'Token counts'):prepare.mix(a,[dict(id='t',ids=[[7]]*2)]*384)

    def test_long_windows(self):
        docs={l:['short']*5+[f'{l}{i:04d}'*400 for i in range(90)] for l in ('en','vi')}
        for f in TEAM:
            r=prepare.long_windows(f,Chars(),docs);self.assertEqual((len(r),{len(x) for q in r for x in q['ids']}),(64,{2048}))
            for j,l in enumerate(('en','vi')):
                w=[''.join(chr(t-10) for t in q['ids'][j][f=='mistral':]) for q in r];self.assertEqual(len({x[x.index(l):][:6] for x in w}),64)
            self.assertEqual({q['ids'][0][0]==1 for q in r},{f=='mistral'})
        with self.assertRaisesRegex(ValueError,'Too few long vi'):prepare.long_windows('qwen',Chars(),dict(docs,vi=docs['vi'][:40]))

    def test_older_sets_are_checked(self):
        rows=[dict(id=f'n{i}',pid=f'p{i//3}',y=i%3,ids=[[1],[2]]) for i in range(384)];dev=sorted(design.premises()['dev'])[0]
        with tempfile.TemporaryDirectory() as t,patch.object(Path,'home',lambda:Path(t)):
            def put(s,r):
                x=C['older_sets']['qwen'][s];lines(Path(t)/x['path'],r);return patch.dict(x,sha256=sha(Path(t)/x['path']))
            with self.assertRaisesRegex(ValueError,'Missing'):prepare.one_code('qwen')
            other=[dict(r,pid='q'+r['pid']) for r in rows]
            with put('1709',rows),put('1721',other):self.assertEqual({k:len(v) for k,v in prepare.one_code('qwen').items()},dict.fromkeys(SEEDS,384))
            with put('1709',rows),put('1721',rows),self.assertRaisesRegex(ValueError,'Premise overlap qwen 1721'):prepare.one_code('qwen')
            with put('1709',[dict(r,pid=dev if r['pid']=='p5' else r['pid']) for r in rows]),self.assertRaisesRegex(ValueError,'Premise overlap qwen 1709'):prepare.one_code('qwen')
            with put('1709',rows[::-1]),self.assertRaisesRegex(ValueError,'Premise blocks'):prepare.one_code('qwen')
            lines(Path(t)/C['older_sets']['qwen']['1709']['path'],rows)
            with self.assertRaisesRegex(ValueError,'Changed file'):prepare.one_code('qwen')

    def test_prepare_and_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.gz';folder=Path(t)/'work'
            with gzip.open(p,'wt',encoding='utf8') as h:
                for i in range(80):h.write(json.dumps(dict(text=f'{i:05d} '*1200))+'\n')
                h.write(json.dumps(dict(text='short'))+'\n')
            self.assertEqual(len(prepare.documents(p,6000)),80);text=Path(t)/'text.jsonl'
            def outside(x):
                if 'text' in x['path'] and x['path'].endswith('jsonl'):lines(text,[dict(id='t',ids=[[7]*len(y) for y in r['ids']]) for r in arrays('mistral' if 'mistral' in x['path'] else 'qwen','cal2609' if '2609' in x['path'] else 'cal2621')]);return text
                return p
            base=lambda f:{s:[dict(id=r['id'],ids=r['ids']) for r in arrays(f,f'cal{FROZEN[k%2]}')] for k,s in enumerate(SEEDS)}
            with patch.object(prepare,'open_tokenizer',lambda f,x:Chars()),patch.object(prepare,'formats',lambda f,x:fake_spec(f)),patch.object(prepare,'outside',outside),patch.object(prepare,'one_code',base),patch.object(prepare,'many',lambda rows,t,spec,s:rows):
                got=prepare.prepare(folder,paths=dict.fromkeys(TEAM,t))
            self.assertEqual(len(got),31);self.assertEqual(prepare.check_inputs(folder),got)
            self.assertEqual(len(worker.calibration(folder,'public',1709,'K012')),384)
            q=folder/'inputs/cal/qwen-K012-1709.jsonl';q.write_bytes(q.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed inputs'):prepare.check_inputs(folder)
            with self.assertRaisesRegex(ValueError,'Changed calibration set'):worker.calibration(folder,'public',1709,'K012')

class EndToEnd(unittest.TestCase):
    def test_jobs(self):
        with patch.dict(C,group_size=32),tempfile.TemporaryDirectory() as t:
            folder=Path(t);fake_inputs(folder)
            for f,s,bits,c in (('mistral',2609,2,'MULTI'),('mistral',2621,3,'K012'),('qwen',2609,2,'MIX'),('qwen',2609,2,'LONG'),('public',1709,2,'CYC')):
                m=tiny(f);before=copy.deepcopy(m.state_dict());meta=load(DATA/family(f)/'meta.json')
                info=worker.quantize(m,meta,worker.calibration(folder,f,s,c)[:7],bits,False);self.assertTrue(bits<info['effective_bpw']<bits+1.5)
                for k,v in m.state_dict().items():self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)
                for k,v in m.state_dict().items():      # at most 2^bits levels per group and row
                    if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),2**bits)
                names=views(c)[::5];out=worker.answers(folder,f,m,meta,names,limit=4)
                self.assertEqual({k:x.shape for k,x in out.items()},{k:q for v in names for k,q in ((v,(4,2,3)),(v+'-top',(4,2)))})

    def test_scoring(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);fake_inputs(folder);f='qwen';m=tiny(f);meta=load(DATA/f/'meta.json');spec=fake_spec(f)
            rows=[arrays(f,'dev')[i] for i in rows_of(scored())][:5]
            a,top=worker.read_answers(m,[dict(ids=r['ids']) for r in rows],meta['labels'],meta['pad'],3);self.assertTrue(np.array_equal(a,score(m,rows,meta,3)[0]))
            out=worker.answers(folder,f,m,meta,['XYZ-201','ABC-012'],limit=5);self.assertTrue(np.array_equal(out['ABC-012-top'].shape,(5,2)))
            for i,r in enumerate(prepare.rebuild(rows,spec['ABC'],spec['XYZ'],'201')):
                for j,x in enumerate(r['ids']):
                    z=m.lm_head.weight.float()@m.model(input_ids=torch.tensor([x])).last_hidden_state[0,-1].float()
                    np.testing.assert_allclose(out['XYZ-201'][i,j],[float(z[spec['XYZ']['labels']['201'.index(str(c))]]) for c in range(3)],atol=.15)     # BF16 padding noise only
                    self.assertGreaterEqual(float(z[out['XYZ-201-top'][i,j]]),float(z.max())-.3)

    def test_repeat_check(self):
        x={v:np.random.default_rng(0).normal(size=(50,2,3)).astype(np.float32) for v in ('012','210')}
        self.assertTrue(worker.compare('a',x,x)['exact'])
        with self.assertRaisesRegex(ValueError,'no longer matches'):worker.compare('a',x,{k:-v for k,v in x.items()})
        for f in TEAM:
            for x in (read_old(f),read_old(f,2609,'K012'),read_old(f,2621,'CYC')):self.assertLessEqual(set(C['views']),set(x))

class Reports(unittest.TestCase):
    def make(self,folder,acc):
        """Fake logits. acc(model,bits,set,format,code) is the wanted JointAcc. The same rows are easy in every run."""
        fake_inputs(folder,8);spec=load(folder/'inputs/formats.json')
        payload=dict(files=design.identity(),protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload));y=report.answers_y();u=np.random.default_rng(3).permutation(len(y))/len(y)
        def put(name,f,s,bits,c):
            x={}
            for v in views(c):
                fmt,code=v.split('-');right=u<acc(f,bits,c,fmt,code)+.004*(SEEDS.index(s) if s else 0);said=np.stack((y,np.where(right,y,(y+1)%3)),1)
                x[v]=(4*np.eye(3)[said]).astype(np.float32);x[v+'-top']=np.array(spec[family(f)][fmt]['labels'])[report.spots(code)][said].astype(np.int32)
            p=folder/'jobs'/(name+'.npz');write_npz(p,x)
            save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,tokens=1,**(dict(exact=True,agreement=1.,max_abs=0.) if c=='CYC' else {})))
        for f in MODELS:put('bf16-'+f,f,0,16,'BF16')
        for k in plan(report.readable(report.gates(folder,uid))):put(job(*k),*k)
        return uid

    def outcome(self,want,**change):
        """Numbers are JointAcc. Default: a public model that is damaged, and many symbols that work."""
        a=dict(BF16=.76,public_BF16=.60,K012_seen=.55,K012_other=.45,ABC=.72,public_ABC=.55,CYC_new=.62,MULTI_new=.72,public_CYC_new=.45,public_MULTI_new=.56,MULTI_ABC=0.,MIX=.45,W3=.74,W3_other=.74,LONG=.34);a.update(change)
        def acc(f,bits,c,fmt,code):
            p='public_' if f=='public' else ''
            if c=='BF16':return a[p+'BF16']
            if bits==3:return a['W3'] if code=='012' else a['W3_other']
            if c in ('MIX','LONG'):return a[c]
            if c=='K012':return a['K012_seen'] if code=='012' else a['K012_other']
            return a[p+'ABC']+(a['MULTI_ABC'] if c=='MULTI' else 0) if fmt=='ABC' else a[f'{p}{c}_new']
        with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=200):
            folder=Path(t)/'work';self.make(folder,acc);run.export(folder);d=load(folder/'tables/decision.json')
            got=dict(direction=d['direction'],**{k:d[k]['verdict'] for k in ('public','many','mix','bits3','long')})
            self.assertEqual({k:got[k] for k in want},want)
            self.assertEqual(replay.replay(folder/run.ZIP,Path(t)/'replay')['direction'],d['direction'])
            return d,(folder/'tables/summary.txt').read_text(encoding='utf8'),len(list((folder/'jobs').glob('*.npz')))

    def test_recipe(self):
        d,s,n=self.outcome(dict(direction='RECIPE',public='AFFECTED',many='WORKS',mix='NOT_ENOUGH',bits3='NOT_SEEN_AT_3_BITS',long='NOT_ENOUGH'))
        self.assertEqual(n,41);self.assertAlmostEqual(d['public']['effect']['value'],10,delta=.5);self.assertEqual(len(d['many']['pooled_gain']['each']),12);self.assertIn('RECIPE',s)

    def test_method_and_scope(self):
        self.outcome(dict(direction='METHOD',public='AFFECTED',many='PARTLY',mix='ENOUGH',bits3='ALSO_AT_3_BITS',long='ENOUGH'),MULTI_new=.65,MIX=.71,W3_other=.70,LONG=.71)
        self.outcome(dict(direction='METHOD',many='NO_GAIN'),MULTI_new=.61,public_MULTI_new=.45)
        self.outcome(dict(direction='METHOD',many='PARTLY'),MULTI_ABC=-.05)

    def test_narrow_and_unreadable(self):
        self.outcome(dict(direction='NARROW',public='NOT_SEEN'),K012_other=.55)
        d,s,n=self.outcome(dict(direction='OPEN',public='UNREADABLE',many='WORKS'),public_BF16=.42);self.assertEqual((n,len(d['many']['pooled_gain']['each'])),(29,8));self.assertIn('Đã bỏ 12 lượt',s)

    def test_interval_is_a_t_test(self):
        r=report.interval([1.,2.,3.,6.]);self.assertAlmostEqual(r['value'],3);self.assertAlmostEqual(r['high95']-3,3.182*np.std([1,2,3,6],ddof=1)/2,places=6)
        self.assertEqual({len(SEEDS)-1,2*len(SEEDS)-1,3*len(SEEDS)-1}-set(report.T95),set())

    def test_shift_removes_a_constant_preference(self):
        rng=np.random.default_rng(5);y=report.answers_y();b={};q={};bias=np.array([2.,-1.,.5])
        for c in CODES:
            z=(3*np.eye(3)[y][:,None]+rng.normal(size=(len(y),2,3))).astype(np.float32);b['XYZ-'+c]=z;q['XYZ-'+c]=(z+bias[report.spots(c)]).astype(np.float32)
        np.testing.assert_allclose(report.shift(q,b,'XYZ',np.arange(96)),bias-bias.mean(),atol=1e-5)
        r=report.shift_rows({('qwen',0,16,'BF16'):b,('qwen',2609,2,'CYC'):q},y);self.assertEqual(len(r),1);self.assertAlmostEqual(r[0]['shifted'],r[0]['BF16'],places=6);self.assertLess(r[0]['raw'],r[0]['BF16']-5)

    def test_loss_limits_come_from_w2d(self):
        """The CYC loss on A/B/C over seeds 2609 and 2621 plus 3 points, as fixed for W2E."""
        y=labels();j=lambda x:np.mean([report.joint(x[v],y).mean() for v in CODES])
        for f in TEAM:self.assertAlmostEqual(C['rules']['hold_loss_at_most'][f],j(read_old(f))-np.mean([j(read_old(f,s,'CYC')) for s in FROZEN])+3,delta=.051)

if __name__=='__main__':unittest.main()
