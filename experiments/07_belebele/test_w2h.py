"""CPU tests with random tiny models and made-up answers. They check the code, not the hypothesis."""
import copy,os,re,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,prepare,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load,lines,records
from design import C,W2G,DATA,FAMILIES,MODELS,SETS,SEED,NEW,plan,job,views,asked,shapes,split,questions,w2g_views,nli_views,w2g_rows,family,validate,write_npz,read_npz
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
    """Answer tokens without a tokenizer: the ones of W2G, plus D, W and 4 at arbitrary places."""
    old=load(DATA/'w2g-formats.json')[f];letters=old['letters'][:22]
    return dict(ABCD=dict(lead=[],labels=old['ABC']['labels']+letters[3][:1]),WXYZ=dict(lead=[],labels=[7000]+old['XYZ']['labels']),**{'1234':dict(lead=[],labels=old['123']['labels']+[7100])},letters=letters)

def fake_inputs(folder):
    """Short random prompts in the layout that prepare.py writes."""
    d=folder/'inputs';r=RNG(4);ids=lambda:[r.integers(5,20000,int(r.integers(6,14))).tolist() for _ in range(2)];save(d/'formats.json',{f:spec(f) for f in FAMILIES});files=['formats.json']
    for f in FAMILIES:lines(d/f'eval/{f}.jsonl',[dict(view=v,ids=ids()) for v in views() for _ in asked(v)]);files.append(f'eval/{f}.jsonl')
    for k in prepare.set_names():lines(d/'cal'/k,[dict(id=str(i),ids=ids()) for i in range(12)]);files.append('cal/'+k)
    save(d/'receipt.json',{k:sha(d/k) for k in files})

def fake_w2g(home):
    """A stand-in for the finished W2G package: prompts and answer tokens. The hashes go into a patched protocol."""
    d=home/W2G['folder']/'inputs';r=RNG(5);ids=lambda:[r.integers(5,20000,int(r.integers(6,14))).tolist() for _ in range(2)];(d/'eval').mkdir(parents=True)
    (d/'formats.json').write_bytes((DATA/'w2g-formats.json').read_bytes())
    for f in FAMILIES:
        lines(d/f'eval/{f}.jsonl',[dict(view=v,ids=ids()) for v in w2g_views() for _ in range(w2g_rows(v))])
        for c in ('CYC','MULTI'):lines(d/f'cal/{f}-nli-{c}-{SEED}.jsonl',[dict(id=str(i),ids=ids()) for i in range(12)])
    return {k:sha(d/k) for k in W2G['inputs']}

def tiny(f,layers=3):
    seed_all(116+MODELS.index(f))
    cls,conf,v=(MistralForCausalLM,MistralConfig,32768) if family(f)=='mistral' else (Qwen3ForCausalLM,Qwen3Config,151936)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

def tokenizers():
    """The frozen tokenizers of this machine. On a laptop, W2H_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
    out={}
    for f in FAMILIES:
        try:out[f]=prepare.open_tokenizer(f,prepare.find_tokenizer(f))
        except ValueError:pass
    p=os.environ.get('W2H_QWEN_TOKENIZER')
    if 'qwen' not in out and p:
        t=out['qwen']=prepare.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    return out

class Plan(unittest.TestCase):
    def test_same_quantizers_and_plan(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        self.assertEqual(C['arm'],dict(solver='LoaQ',clip=2.4,alpha=.4,beta=.15));p=plan();self.assertEqual((len(p),len({job(*k) for k in p})),(16,16));self.assertEqual(p[0],('pubqwen',1009,'nli-CYC'))
        self.assertEqual(sorted(p[1:13]),sorted((f,s,'bele-'+c) for f in MODELS for s in SETS for c in ('CYC','MULTI')));self.assertEqual(sorted(p[13:]),[('pubmistral',1009,'nli-CYC'),('pubmistral',1009,'nli-MULTI'),('pubqwen',1009,'nli-MULTI')])
        self.assertEqual({k[0] for k in plan(lambda f:f!='pubqwen')},{'pubmistral'});self.assertEqual(job(*p[0]),'pubqwen-1009-w2-LoaQ-R-nli-CYC')

    def test_split(self):
        validate();s=split();q=questions();self.assertEqual(sorted(s),['1','2','3','test']);self.assertEqual(sum(map(len,s.values())),len(q));self.assertGreater(len(q),880)
        links={k:{x[0] for x in v} for k,v in s.items()};self.assertEqual([len(links[k]) for k in '123'],[96]*3);self.assertGreater(len(links['test']),190)
        self.assertFalse(any(links[a]&links[b] for a in links for b in links if a<b));text=lambda k:{x['passage'] for key in s[k] for x in q[key]['pair']};self.assertFalse(text('test')&(text('1')|text('2')|text('3')))
        raw={(r['link'],r['question_number']):r for r in records(DATA/'belebele/vie_Latn.jsonl')}
        for key in s['test'][:50]:
            x=q[key];self.assertEqual(x['pair'][1]['options'][x['right']],' '.join(raw[key][f"mc_answer{raw[key]['correct_answer_num']}"].split()))
        gone=[k for k in raw if k not in q];self.assertEqual(len(gone),900-len(q))
        for k in gone:o=[raw[k][f'mc_answer{i}'].strip() for i in range(1,5)];self.assertTrue(len({a.lower() for a in o})<4 or any(len(a)==1 for a in o),o)
        with patch.dict(design.B,questions={'1':1}),self.assertRaisesRegex(ValueError,'Unexpected split'):validate()

    def test_views(self):
        n=len(split()['test']);self.assertEqual((len(views()),len(w2g_views()),len(nli_views())),(12,37,12));self.assertEqual(sum(w2g_rows(v) for v in w2g_views()),7800)
        seen={}
        for p in range(4):
            for i in asked(f'bele-WXYZ-{p}'):seen.setdefault(i,[]).append(p)
        self.assertEqual(set(seen),set(range(n)));self.assertTrue(all(b-a==2 and len(v)==2 for v in seen.values() for a,b in [v]));self.assertLessEqual(abs(len(asked('bele-ABCD-0'))-len(asked('bele-ABCD-1'))),1)
        self.assertEqual([prepare.turn(2,p) for p in range(4)],[[2,3,0,1],[1,2,3,0],[0,1,2,3],[3,0,1,2]]);self.assertTrue(all(prepare.turn(r,p)[p]==r for r in range(4) for p in range(4)))
        self.assertEqual({k:v for k,v in shapes().items() if k in ('bele-ABCD-0','nli-123-012')},{'bele-ABCD-0':(len(asked('bele-ABCD-0')),10),'nli-123-012':(300,8)})

class Prompts(unittest.TestCase):
    def one(self,f):
        t=tokenizers().get(f)
        if t is None:self.skipTest(f'No {f} tokenizer on this machine')
        q=questions();keep={k:v[:24] for k,v in split().items()}
        with patch.object(design,'split',lambda:keep),patch.object(prepare,'split',lambda:keep):
            s,out=prepare.build(f,t);ev=out[f'eval/{f}.jsonl'];show=lambda x:t.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            self.assertEqual(''.join(t.decode([x]).strip() for k in ('ABCD','WXYZ','1234') for x in s[k]['labels']),'ABCDWXYZ1234');self.assertEqual(np.shape(s['letters']),(22,2));self.assertEqual([r['view'] for r in ev],[v for v in views() for _ in asked(v)])
            for v in views():
                _,k,p=v.split('-');sym=C['formats'][k]['symbols']
                for i,r in list(zip(asked(v),(r for r in ev if r['view']==v),strict=True))[:4]:
                    x=q[keep['test'][i]]
                    for j in (0,1):
                        w=show(r['ids'][j]);head,tail=w.split(f" only, {sym[0]}, {sym[1]}, {sym[2]} or {sym[3]}.");self.assertLess(len(tail),40);self.assertFalse(re.search('[A-Z0-9]',tail.replace('INST','')),tail)      # the prompt ends before the answer
                        self.assertIn(f"\n{sym[int(p)]}. {x['pair'][j]['options'][x['right']]}\n",head);self.assertIn(f"Passage: {x['pair'][j]['passage']}\nQuestion: {x['pair'][j]['question']}\n{sym[0]}. ",head)      # the right option stands at the place in the view name
                        self.assertEqual([head.count(f'\n{a}. ') for a in sym],[1]*4)
            seen=set()
            for n in SETS:
                a,b=(out['cal/'+prepare.set_name(f,n,'bele-'+c)] for c in ('CYC','MULTI'));self.assertEqual((len(a),len(b)),(24,24))
                for i,(x,z) in enumerate(zip(a,b,strict=True)):
                    for j in (0,1):
                        y=prepare.four(n,i,j);seen|=set(y);self.assertEqual(len(set(y)),4);diff=[(t.decode([p]).strip(),t.decode([r]).strip()) for p,r in zip(x['ids'][j],z['ids'][j],strict=True) if p!=r]
                        self.assertEqual(diff,[(p,r) for p,r in 2*list(zip('ABCD',y)) if p!=r])      # eight symbol tokens and nothing else
                        self.assertIn(q[keep[str(n)][i]]['pair'][j]['passage'],show(x['ids'][j]));self.assertIn('Answer with one letter only, A, B, C or D.',show(x['ids'][j]))
            self.assertEqual(seen,set(C['letters']))
        with patch.object(prepare,'split',split):      # every letter keeps the token count in all calibration questions
            for n in SETS:
                a,b=(prepare.calibration(t,n,c) for c in ('CYC','MULTI'));self.assertEqual([[len(x) for x in r['ids']] for r in a],[[len(x) for x in r['ids']] for r in b])

    def test_qwen(self):self.one('qwen')
    def test_mistral(self):self.one('mistral')

class Box(unittest.TestCase):
    """A throwaway home folder with a finished W2G, and a work folder of this package."""
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.home=Path(t.name)/'home';self.folder=Path(t.name)/'work';test=dict(split(),test=split()['test'][:self.n])
        for q in (patch.object(Path,'home',lambda:self.home),patch.object(design,'split',lambda:test),patch.dict(W2G,rows=12,words_rows=12),patch.dict(design.B,questions={k:len(v) for k,v in test.items()})):q.start();self.addCleanup(q.stop)
        q=patch.dict(W2G,inputs=fake_w2g(self.home));q.start();self.addCleanup(q.stop);fake_inputs(self.folder)

class Jobs(Box):
    n=8
    def setUp(self):
        super().setUp();q=patch.dict(C,group_size=32);q.start();self.addCleanup(q.stop);self.specs=load(self.folder/'inputs/formats.json')

    def test_inputs(self):
        r=prepare.check_inputs(self.folder);self.assertEqual(len(r),3+12);self.assertEqual(len(worker.calibration(self.folder,'pubqwen',SEED,'nli-MULTI')),12);self.assertEqual(len(worker.calibration(self.folder,'pubmistral',2,'bele-CYC')),12)
        p=self.folder/'inputs/cal/qwen-bele-CYC-3.jsonl';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Changed inputs'):prepare.check_inputs(self.folder)
        with self.assertRaisesRegex(ValueError,'Changed calibration set'):worker.calibration(self.folder,'pubqwen',3,'bele-CYC')
        p=self.home/W2G['folder']/'inputs/eval/qwen.jsonl';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Changed W2G file'):worker.older('pubqwen',nli_views())

    def test_quantized_jobs(self):
        for f,s,c in (('pubqwen',1,'bele-MULTI'),('pubmistral',SEED,'nli-CYC')):
            m=tiny(f);before=copy.deepcopy(m.state_dict());meta=load(DATA/'meta.json')[family(f)]
            info=worker.quantize(m,meta,worker.calibration(self.folder,f,s,c),False);self.assertTrue(2<info['effective_bpw']<3.5)
            for k,v in m.state_dict().items():
                self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)
                if k.endswith('_proj.weight'):self.assertLessEqual(max(len(g.unique()) for g in v.float().reshape(-1,32)),4)
            out={**worker.answers(m,meta,self.specs[family(f)],worker.bele(self.folder,f)),**worker.answers(m,meta,load(DATA/'w2g-formats.json')[family(f)],worker.older(f,nli_views()))}
            self.assertEqual({k:x.shape for k,x in out.items() if not k.endswith('-top')},{v:(n,2,w) for v,(n,w) in shapes().items()})

    def test_scoring(self):
        f='pubqwen';m=tiny(f);new,old=self.specs['qwen'],load(DATA/'w2g-formats.json')['qwen']
        for s,ask in ((new,{v:x for v,x in worker.bele(self.folder,f).items() if v in ('bele-WXYZ-3','bele-1234-0')}),(old,worker.older(f,['nli-123-120','mc-XYZ-201']))):
            out=worker.answers(m,dict(pad=0),s,ask);letters=torch.tensor(s['letters'])
            for v,rows in ask.items():
                task,k,code=v.split('-');lab=s[k]['labels'];n=len(lab);lab=lab if task=='bele' else [lab[code.index(str(c))] for c in range(3)]
                for i,r in enumerate(rows):
                    for j,x in enumerate(r['ids']):
                        z=m.lm_head.weight.float()@m.model(input_ids=torch.tensor([x])).last_hidden_state[0,-1].float();want=[z[a] for a in lab]+[z[letters[p]].max() for p in range(n)]+[z[letters.flatten()].max(),z.logsumexp(0)]
                        np.testing.assert_allclose(out[v][i,j],[float(q) for q in want],atol=.15);self.assertGreaterEqual(float(z[out[v+'-top'][i,j]]),float(z.max())-.3)      # BF16 padding noise only

    def test_w2g_must_come_back(self):
        f='pubqwen';m=tiny(f);old=load(DATA/'w2g-formats.json')['qwen'];name='bf16-pubqwen';full=worker.answers(m,dict(pad=0),old,worker.older(f,w2g_views()));p=self.home/W2G['folder']/'jobs'/(name+'.npz')
        with self.assertRaisesRegex(ValueError,'W2G has to finish first'):worker.again(m,dict(pad=0),old,f,name)
        def put(x,uid=W2G['lock']):write_npz(p,x);save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p)))
        put(full);nli,r=worker.again(m,dict(pad=0),old,f,name);self.assertTrue(r['exact']);self.assertEqual((set(nli),r['agreement'],r['max_abs']),({k for v in nli_views() for k in (v,v+'-top')},1.,0.))
        put(full,'another lock')
        with self.assertRaisesRegex(ValueError,'Receipt mismatch in W2G'):worker.again(m,dict(pad=0),old,f,name)
        put({k:x+1 if k=='mc-ABC-012-top' else x for k,x in full.items()})
        with self.assertRaisesRegex(ValueError,'does not come back'):worker.again(m,dict(pad=0),old,f,name)

class Reports(Box):
    n=80
    def make(self,want):
        """want(model,set,calibration,task,symbols) = (share of right answers, share of wrong letters, share of right answers when the last symbol is right). EN is always right, wrong letters keep the place."""
        folder=self.folder;payload=dict(files=design.identity(),protocol=C,teachers=design.T,inputs=load(folder/'inputs/receipt.json'),env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
        def rows(f,s,c,v,n,w):
            task,k,code=v.split('-');sp=report.specs(folder,f)[task];lab=np.array(sp[k]['labels']);m=len(lab);acc,bad,last=want(f,s,c,task,k)
            right=np.full(n,int(code)) if task=='bele' else np.tile(report.np.argsort([int(x) for x in code]),n//3);u=RNG(sum(map(ord,v))).permutation(n)/n
            said=np.stack((right,np.where(u<np.where(right==m-1,last,acc),right,(right+1)%m)),1);z=np.zeros((n,2,w),np.float32);z[...,:m]=4*np.eye(m)[said];z[...,-2]=2
            if task!='bele':z[...,:3]=z[...,np.argsort([int(x) for x in code])]
            hit=RNG(7).permutation(2*n).reshape(-1,2)<bad*2*n;return z,np.where(hit,np.array(sp['letters'])[:m,0][said],lab[said]).astype(np.int32)
        def put(name,f,s,c,**info):
            x={}
            for v,(n,w) in shapes().items():x[v],x[v+'-top']=rows(f,s,c,v,n,w)
            p=folder/'jobs'/(name+'.npz');write_npz(p,x);save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,**info))
        for f in MODELS:put('bf16-'+f,f,0,'BF16',exact=True,agreement=1.)
        for f,s,c in plan(report.usable(report.gates(folder,uid))):put(job(f,s,c),f,s,c,quant_s=1.,effective_bpw=2.3,tokens=1,**(dict(exact=True,agreement=1.) if c.startswith('nli') else {}))

    def outcome(self,want,**change):
        """Default: wrong letters in both models, cured by random letters, and D left out after calibration with A/B/C questions."""
        a=dict(BF16=.75,pubmistral=.40,CYC=.60,MULTI=.70,same=0.,leak=.2,leak_mistral=.4,leak_multi=0.,bf16_bad=0.,odd=None);a.update(change)
        def rule(f,s,c,task,k):
            new=k not in ('ABCD','ABC');low=a['BF16']-a['pubmistral'] if f=='pubmistral' else 0
            if c=='BF16':return a['BF16']-low,a['bf16_bad'] if f=='pubmistral' and new else 0,a['BF16']-low
            many=c.endswith('MULTI');acc=a['MULTI' if many else 'CYC']-low+(a['same'] if many and not new else 0)
            return acc,0 if not new else (.5 if s==a['odd'] else a['leak_multi']) if many else a['leak_mistral' if f=='pubmistral' else 'leak'],.1 if c=='nli-CYC' and k=='ABCD' else acc
        self.make(rule);run.export(self.folder);d=load(self.folder/'tables/decision.json')
        got=dict(scope=d['scope'],cure=d['cure'],**{k:v['verdict'] for k,v in d['main'].items()},**{'cured-'+k:v.get('cured') for k,v in d['main'].items()});self.assertEqual({k:got[k] for k in want},want)
        dest=self.home.parent/'replay';self.assertEqual(replay.replay(self.folder/run.ZIP,dest)['scope'],d['scope'])
        return d,(self.folder/'tables/summary.txt').read_text(encoding='utf8'),len(list((self.folder/'jobs').glob('*.npz')))

    def test_both(self):
        d,s,n=self.outcome(dict(scope='BOTH',cure='YES',pubqwen='AFFECTED',pubmistral='AFFECTED'));self.assertEqual(n,18);x=d['main']['pubqwen'];self.assertAlmostEqual(x['wrong_CYC']['value'],20,delta=1.5);self.assertEqual(x['wrong_MULTI']['value'],0)
        self.assertTrue(x['judged'] and x['better'] and x['safe']);self.assertFalse(d['main']['pubmistral']['judged']);self.assertIsNone(d['main']['pubmistral']['better']);self.assertGreater(x['same_place'],60);self.assertGreater(x['gain_free']['low95'],0)
        c=d['cross']['pubqwen'];self.assertGreater(c['nli-CYC']['hit_rest_ABCD']['value'],c['nli-CYC']['hit_last_ABCD']['value']+20);self.assertLess(abs(c['nli-MULTI']['hit_rest_ABCD']['value']-c['nli-MULTI']['hit_last_ABCD']['value']),6)
        self.assertLess(c['nli-CYC']['last_ABCD']['value'],c['BF16']['last_ABCD']['value']);self.assertGreater(c['bele-CYC']['wrong_nli']['value'],15);self.assertEqual(c['bele-MULTI']['wrong_nli']['value'],0)
        for w in ('BOTH','Lặp lại 6 lượt của W2G: 6 lượt trùng từng bit','CHỮA ĐƯỢC','không xét độ chính xác'):self.assertIn(w,s)
    def test_one(self):self.outcome(dict(scope='ONE',cure='YES',pubqwen='NOT_SEEN'),leak=.02)
    def test_none(self):self.outcome(dict(scope='NONE',cure=None),leak=.02,leak_mistral=.03)
    def test_not_cured(self):self.outcome({'scope':'BOTH','cure':'NO','cured-pubqwen':False,'cured-pubmistral':False},leak_multi=.06)
    def test_accuracy_is_judged_where_it_can_be(self):self.outcome({'scope':'BOTH','cure':'PARTLY','cured-pubqwen':False,'cured-pubmistral':True},same=-.15)
    def test_no_gain(self):self.outcome({'cure':'PARTLY','cured-pubqwen':False},MULTI=.40)
    def test_unclear(self):self.outcome(dict(scope='OPEN',pubqwen='UNCLEAR',pubmistral='UNCLEAR'),odd=2)      # one set where random letters are worse
    def test_gate(self):
        d,s,n=self.outcome(dict(scope='OPEN',pubmistral='UNREADABLE',pubqwen='AFFECTED'),bf16_bad=.12);self.assertEqual(n,2+8);self.assertIn('KHÔNG DÙNG ĐƯỢC',s);self.assertEqual(set(d['cross']),{'pubqwen'})

    def test_interval_is_a_t_test(self):
        r=report.interval([1.,2.,6.]);self.assertAlmostEqual(r['value'],3);self.assertAlmostEqual(r['high95']-3,4.303*np.std([1,2,6],ddof=1)/3**.5,places=6)

    def test_measure(self):
        """Hand-made answers: one right, one wrong letter at the BF16 place, one wrong letter elsewhere, one other token."""
        s=report.specs(self.folder,'pubqwen');L=np.array(s['bele']['letters'])
        for v,right in (('bele-WXYZ-2',2),('nli-XYZ-201',1)):      # code 201: E stands at the second symbol
            t=v.split('-')[0];lab=np.array(s[t][v.split('-')[1]]['labels']);m=len(lab);z=np.zeros((4 if t=='bele' else 3,2,2*m+2),np.float32);z[...,right if t=='bele' else 0]=3;z[...,-2]=1;top=np.full(z.shape[:2],lab[right],np.int32)
            top[1,0],top[2,1]=L[right,1],L[0,0]
            if t=='bele':top[3]=99
            r=report.measure({v:z,v+'-top':top},v,s[t],{v:z},'ABCD')
            if t=='bele':self.assertEqual([r[k] for k in ('forced','free','wrong','wrong_EN','wrong_VI','invalid','n_own','n_kept','margin','own','hit','last')],[100,25,25,25,25,50,2,1,-2,25,50,0])
            else:self.assertEqual((r['n_own'],r['n_kept'],round(r['forced'],3),round(r['free'],3)),(2,1,33.333,33.333))      # rows are E, N, C: only the first is right in both languages

if __name__=='__main__':unittest.main()
