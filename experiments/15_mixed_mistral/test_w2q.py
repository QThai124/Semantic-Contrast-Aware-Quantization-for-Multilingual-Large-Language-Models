"""CPU tests. The AutoRound tests need the prepared environment on the 5090 and are skipped elsewhere.
On a laptop, W2Q_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary, and W2Q_MISTRAL_TOKENIZER a folder with the frozen Mistral tokenizer files."""
import gzip,importlib.util,json,math,os,tempfile,unittest,zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design,prepare,report,tokenizer,worker
from common import sha,save,lines,load,records
from design import C,B,SEEDS,NEW,FOUR,FACTORS,LANGS,BASIC,GROUPS,plan,group_runs,job,names,nli_views,four_views,truth,asked,fresh,opened,questions,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=(Path.home()/C['four']['path']).is_file()
SPEC=dict(ABC=dict(labels=[65,66,67]),XYZ=dict(labels=[88,89,90]),YNM=dict(labels=[200,201,202]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(labels=[49,50,51])})
TOK=dict(ABCD=dict(lead=[],labels=[65,66,67,68]),WXYZ=dict(lead=[],labels=[87,88,89,90]),**{'1234':dict(lead=[29473],labels=[49,50,51,52])})
M=C['mixture']
quiet=lambda *_:None

def pairs_of_languages(p,n,rng):return np.repeat(rng.random(n)<p,2).reshape(n,2)

def fake_nli(view,stray,right,rng):
    y=truth(view);n=len(y);_,k,code=view.split('-');lab=np.array(SPEC[k]['labels']);at=report.spots(code);z=np.zeros((n,2,8),np.float32)
    pick=np.where(pairs_of_languages(right,n,rng),y[:,None],(y[:,None]+1)%3);np.put_along_axis(z,pick[...,None],1.,-1);top=lab[at][pick].astype(np.int32)
    if k!='ABC':bad=rng.random((n,2))<stray;top[bad]=np.array([65,66,67])[at[pick]][bad]
    return z,top

def fake_four(view,stray,right,no_d,rng):
    """no_d: the share of the D answers that become A, B or C."""
    _,k,p=view.split('-');p=int(p);n=len(asked(view,len(fresh())));lab=np.array(TOK[k]['labels']);z=np.zeros((n,2,10),np.float32)
    pick=np.where(pairs_of_languages(right,n,rng),p,(p+rng.integers(1,4,(n,1)))%4)
    if k=='ABCD':gone=(pick==3)&(rng.random((n,2))<no_d);pick=np.where(gone,rng.integers(0,3,(n,2)),pick)
    np.put_along_axis(z,pick[...,None],1.,-1);top=lab[pick].astype(np.int32)
    if k!='ABCD':bad=rng.random((n,2))<stray;top[bad]=np.array([65,66,67,65])[pick][bad]
    return z,top

def answers(seed,stray,right,no_d,read,loss,read_stray=None):
    """loss: the mean loss on plain text, None for a run of W2N."""
    rng=np.random.default_rng(seed);out={}
    for v in nli_views():out[v],out[v+'-top']=fake_nli(v,stray,right,rng)
    for v in four_views():out[v],out[v+'-top']=fake_four(v,stray if read_stray is None else read_stray,read,no_d,rng)
    if loss is not None:
        for l in LANGS:out['text|'+l]=np.linspace(loss-.5,loss+.5,C['text']['blocks'],dtype=np.float32)
    return out

# stray answers, NLI right, lost D, reading right, loss on plain text, stray answers on the reading questions (left out: the same)
WORLD={'BF16':(0,.65,0,.72,2.1),'K012':(1.,.6,1.,.55,None),'WIDE':(0,.64,0,.55,None),'MIXFIX':(.9,.62,0,.66,3.),'MIX':(0,.64,0,.66,3.01)}

def tables(keys=None,**change):
    w=dict(WORLD);w.update({dict(bf='BF16').get(k,k.upper()):v for k,v in change.items()});t={'BF16':report.table(answers(1,*w['BF16']),SPEC,TOK)}
    for i,k in enumerate([(k,s) for k in ('K012','WIDE') for s in SEEDS]+list(plan() if keys is None else keys)):t[k]=report.table(answers(10+i,*w[k[0]]),SPEC,TOK)
    return t

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();p=plan();self.assertEqual(len(p),6);self.assertEqual([g['name'] for g in GROUPS],['first','rest']);self.assertEqual((len(plan(dict(better=False))),len(plan(dict(better=True)))),(2,6))
        self.assertEqual(p[:2],[('MIXFIX',1009),('MIX',1009)]);self.assertEqual(names()[0],BASIC);self.assertEqual(len(set(names())),7);self.assertEqual(BASIC,'bf16-pubmistral')

    def test_old(self):
        """The stored answers of W2N are complete, and they are not the runs of this package."""
        for k in ('K012','WIDE'):
            for s in SEEDS:x=design.check_answers(design.old_answers(job(k,s)),job(k,s),False);self.assertEqual(x['why|letters'].shape,(33,3))
        x=design.old_answers(BASIC);self.assertEqual({k for k in x if '|' in k},set());design.check_answers(x,BASIC,False)
        with self.assertRaisesRegex(ValueError,'text losses'):design.check_answers(x,BASIC)
        self.assertFalse({job(*k) for k in plan()}&set(load(design.OLD/'receipts.json')))

    def test_questions(self):
        """The asked questions are those of W2N. The reading prompts for calibration come from other passages."""
        a,b=set(fresh()),set(opened());self.assertEqual((len(a),len(b),len(a&b)),(531,357,0));self.assertFalse({k[0] for k in a}&{k[0] for k in b})
        n=Counter()
        for p in range(4):
            for i in asked(f'bele-ABCD-{p}',531):n[i]+=1
        self.assertEqual(set(n.values()),{2});self.assertEqual(len(n),531)
        for r in range(4):
            for p in range(4):self.assertEqual(prepare.turn(r,p)[p],r);self.assertEqual(sorted(prepare.turn(r,p)),[0,1,2,3])

class Inputs(unittest.TestCase):
    def tokenizer(self,f):
        try:return tokenizer.open_tokenizer(f)
        except ValueError:pass
        p=os.environ.get(f'W2Q_{f.upper()}_TOKENIZER')
        if not p:self.skipTest('no tokenizer '+f)
        t=tokenizer.open_tokenizer(f,p)
        if f=='qwen':t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
        return t

    def test_writer(self):
        """The writer gives back the prompt files that W2H and W2N asked Mistral-7B, byte for byte."""
        t=self.tokenizer('mistral');spec={k:dict(lead=[29473] if k=='1234' else []) for k in FOUR}
        if MACHINE:self.assertEqual({k:v['lead'] for k,v in load(design.outside(B['tokens']))['mistral'].items() if k in FOUR},{k:v['lead'] for k,v in spec.items()})
        with tempfile.TemporaryDirectory() as tmp:
            for keys,x in ((opened(),B['eval']),(fresh(),C['four'])):
                p=Path(tmp)/'x.jsonl';lines(p,[r for v in four_views() for r in prepare.ask(t,v,spec,keys)]);self.assertEqual(sha(p),x['sha256'])

    def test_mixed(self):
        """Both mixed sets hold the same questions in the same order, for both models. Only the symbols differ between the sets, only the token numbers between the models."""
        q,t=self.tokenizer('qwen'),self.tokenizer('mistral');short=prepare.short(q);self.assertEqual(len(short),334);part=prepare.shares(short);used=[k for s in SEEDS for k in part[s]];self.assertEqual((len(used),len(set(used))),(324,324));self.assertFalse({k[0] for k in used}&{k[0] for k in fresh()})
        at=[{k[0] for k in part[s]} for s in SEEDS];self.assertEqual(len(set().union(*at)),sum(map(len,at)))      # no passage in two sets
        nli=[dict(id=str(i),ids=[[i,l,7] for l in (0,1)]) for i in range(384)];plain=lambda tok,x:tok.decode(x,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        strip=dict(qwen=lambda s:s.removeprefix('user\n').removesuffix('\nassistant\n'),mistral=lambda s:s.strip())
        with patch.object(prepare,'outside',lambda x:x),patch.object(prepare,'records',lambda x:nli):got={(f,k):prepare.mixed(tok,f,SEEDS[0],part[SEEDS[0]],k) for f,tok in (('qwen',q),('mistral',t)) for k in design.MIXED}
        a,b=got['mistral','MIXFIX'],got['mistral','MIX'];ids=[r['id'] for r in a]
        for x in got.values():self.assertEqual([r['id'] for r in x],ids)
        self.assertEqual(len(a),384);self.assertEqual(sum(i.startswith('read') for i in ids),M['questions']);self.assertEqual(sorted(int(i.split('-')[2]) for i in ids if i.startswith('nli')),list(range(3*M['premises'])))
        self.assertLess(max(len(x) for r in a+b for x in r['ids']),760);place,kinds=Counter(),Counter();first=[i.startswith('read') for i in ids];self.assertTrue(20<=sum(first[:96])<=34 and 20<=sum(first[-96:])<=34)      # the two tasks are spread evenly
        for n,i in enumerate(ids):
            if i.startswith('nli'):self.assertEqual(a[n],b[n]);continue
            z=questions()[part[SEEDS[0]][int(i.split('-')[2])]]
            for l in (0,1):
                same={(f,k):strip[f](plain(tok,got[f,k][n]['ids'][l])) for f,tok in (('qwen',q),('mistral',t)) for k in design.MIXED}
                squeeze=lambda s:' '.join(s.replace('[INST]','').replace('[/INST]','').split())
                for k in design.MIXED:self.assertEqual(squeeze(same['qwen',k]),squeeze(same['mistral',k]))      # one text, two tokenizers
                u,v=(same['qwen',k] for k in design.MIXED);su,sv=u.split('\n'),v.split('\n');options=[w[3:] for w in su if w[:3] in ('A. ','B. ','C. ','D. ')][-4:];self.assertEqual(len(su),len(sv));self.assertIn(' only, A, B, C or D.',u)
                said=v.split(' only, ')[-1].split('.')[0].replace(' or ',', ').split(', ');self.assertEqual(len(set(said)),4);place[options.index(z['pair'][l]['options'][z['right']])]+=1
                kinds[next(m for m,k in M['wide'].items() if all(s in k['symbols'] for s in said))]+=1
                for s,o in zip(said,options):self.assertIn(f'{s}. {o}',sv)
        self.assertEqual(set(place.values()),{54});self.assertEqual(set(kinds),set(M['wide']))
        for k in M['wide'].values():self.assertFalse(set(k['symbols'])&set('XYZxyz0123'))

    def test_plain_text(self):
        """The text comes from the end of the hash order, only whole blocks, and starts with the mark that begins every text."""
        t=self.tokenizer('mistral')
        with tempfile.TemporaryDirectory() as tmp:
            files={}
            for l in LANGS:
                p=Path(tmp)/f'{l}.gz'
                with gzip.open(p,'wt',encoding='utf8') as h:
                    for i in range(40):h.write(json.dumps(dict(text=f'{l} {i} '+'word  number\n'*(400 if i%4 else 20)))+'\n')
                files[l]=dict(p=p)
            text=dict(C['text'],files=files,blocks=5,tokens=60)
            with patch.dict(C,text=text),patch.object(prepare,'outside',lambda x:x['p']):x=prepare.plain_text(t)
            self.assertEqual([r['lang'] for r in x],[l for l in LANGS for _ in range(5)]);self.assertTrue(all(len(r['ids'])==60 and r['ids'][0]==1 for r in x))
            long=[i for i in range(40) if i%4];want=sorted(range(30),key=lambda j:prepare.digest(f'w2e-en-{j}'))[-5:][::-1]
            self.assertEqual([int(t.decode(r['ids'][1:8]).split()[1]) for r in x[:5]],[long[j] for j in want])
            with patch.dict(C,text=dict(text,blocks=31)),patch.object(prepare,'outside',lambda x:x['p']),self.assertRaisesRegex(ValueError,'Too few'):prepare.plain_text(t)

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_real_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=prepare.prepare(Path(tmp));self.assertEqual(set(r),set(prepare.files()));self.assertEqual(prepare.prepare(Path(tmp)),r);self.assertEqual(set(worker.four_questions()),set(four_views()));self.assertEqual(set(worker.nli_questions()),set(nli_views()))
            t=tokenizer.open_tokenizer('mistral');said=lambda k:Counter(t.decode(x).split(' only, ')[-1].split('.')[0] for s in SEEDS for x in worker.calibration(Path(tmp),k,s))
            self.assertEqual(said('MIXFIX'),{'A, B or C':3*6*M['premises'],'A, B, C or D':3*2*M['questions']});a=said('MIX');self.assertGreater(len(a),1000);self.assertEqual(Counter(len(v.replace(' or ',', ').split(', ')) for v in a.elements()),{3:3*6*M['premises'],4:3*2*M['questions']})
            x=worker.plain_text(Path(tmp));self.assertEqual({l:len(v) for l,v in x.items()},{l:C['text']['blocks'] for l in LANGS});self.assertTrue(all(b[0]==1 for v in x.values() for b in v));self.assertEqual(len({str(b) for v in x.values() for b in v}),2*C['text']['blocks'])
            p=Path(tmp)/'inputs/cal/mistral-MIX-1009.jsonl';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed'):prepare.prepare(Path(tmp))
            with self.assertRaisesRegex(ValueError,'Changed'):worker.calibration(Path(tmp),'MIX',1009)

class Rules(unittest.TestCase):
    def test_counts(self):
        """The numbers of one table, checked on answers that are known."""
        x=answers(3,0,1.,0,1.,2.);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['free'],r['forced'],r['invalid'],r['wrong']),(100,100,0,0));self.assertAlmostEqual(r['chosen4'],25,delta=.1);self.assertAlmostEqual(report.table(x,SPEC,TOK)['text']['vi'],2,places=5)
        x=answers(3,1.,.7,1.,1.,None);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['chosen4'],r['right4'],r['right_abc']),(0,0,100));t=report.table(x,SPEC,TOK);self.assertEqual((t['new']['invalid'],t['YNM']['invalid'],t['other']['invalid'],t['ABC']['invalid'],t['text']),(100,100,100,0,{}));self.assertAlmostEqual(t['nli']['free'],t['ABC']['free']/3)

    def test_mixed(self):
        d=lambda **k:(report.rule1(t:=tables(**k)),report.rule2(t))
        a,b=d();self.assertEqual((a['verdict'],b['verdict']),('STILL_FAULTY','ALL_HOLD'));self.assertGreater(b['reading_gain']['value'],8)
        self.assertEqual(d(mixfix=(0,.64,0,.66,3.))[0]['verdict'],'NO_FAULT');a=d(mixfix=(.9,.62,0,.66,3.,0))[0];self.assertEqual((a['verdict'],a['where']),('ONE_PLACE',['new']));self.assertEqual(d(mixfix=(.05,.62,0,.66,3.))[0]['verdict'],'UNCLEAR')
        v=lambda **k:[n for n,x in d(**k)[1]['parts'].items() if not x]
        self.assertEqual(v(mix=(.1,.78,0,.8,3.)),['clean_symbols']);self.assertEqual(v(mix=(0,.64,.9,.72,3.)),['d_in_place','reads_better']);self.assertEqual(v(mix=(0,.64,0,.56,3.)),['reads_better']);self.assertEqual(v(mix=(0,.54,0,.66,3.)),['nli_kept'])

    def test_plain_text(self):
        t=tables();r=report.rule3(t);self.assertEqual(r['verdict'],'NO_HARM');self.assertAlmostEqual(r['loss_change']['en']['value'],.01,places=5);self.assertEqual(report.rule3(tables(mix=(0,.64,0,.66,3.06)))['verdict'],'HARM');self.assertEqual(report.rule3(tables(mix=(0,.64,0,.66,2.5)))['verdict'],'NO_HARM')
        t=tables();
        for s in SEEDS:t['MIX',s]['text']['vi']+=.1      # one language is enough
        self.assertEqual(report.rule3(t)['verdict'],'HARM')

    def test_conditions(self):
        first=group_runs(GROUPS[0]);t=tables(first);self.assertTrue(report.go_on(t));self.assertEqual({report.rule1(t)['verdict'],report.rule2(t)['verdict'],report.rule3(t)['verdict']},{'ONE_SET'})
        self.assertFalse(report.go_on(tables(first,mix=(0,.64,0,.55,3.))));self.assertTrue(report.go_on(tables(first,mixfix=(0,.64,0,.66,3.))))      # only the reading score of MIX decides

    def test_interval(self):
        x=report.spread([1,2,3]);self.assertAlmostEqual(x['ci'][0],2-4.302653/3**.5,places=3);self.assertAlmostEqual(x['value'],2)

class Whole(unittest.TestCase):
    def test_run_and_replay(self):
        """The real main loop with made-up jobs: the condition switches exactly its own runs, nothing starts twice, and the archive replays."""
        import replay,run
        for change,go in (({},True),({'MIX':(0,.64,0,.54,3.)},False)):
            w={**WORLD,**change}
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'work';i=folder/'inputs';save(i/'formats.json',{'mistral':SPEC});save(i/'four-formats.json',{'mistral':TOK});inputs={n:sha(i/n) for n in ('formats.json','four-formats.json')};save(i/'receipt.json',inputs);began=[]
                why={'why|'+k:np.ones((33,3),np.float32) for k in FACTORS}
                def job_done(cmd,**_):
                    n=cmd[-1];began.append(n);bf=n==BASIC;x=answers(20+names().index(n),*w['BF16' if bf else next(k for k in plan() if job(*k)==n)[0]])
                    if not bf:x.update(why)
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=load(folder/'lock.json')['id'],job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,packed_sha='x'))))
                def before(n):return {**answers(5+SEEDS.index(int(n.split('-')[1])),*w[n.split('-')[3].split('@')[0]]),**why}
                with patch.dict(C,formats=dict(C['formats'],sha256=inputs['formats.json'])),patch.dict(B,tokens=dict(B['tokens'],sha256=inputs['four-formats.json'])),patch.multiple(run,WORK=folder,validate=quiet,check_weights=quiet,env=lambda:{},prepare=lambda f:inputs,log=quiet),patch.multiple(report,log=quiet,old_answers=before),patch.object(run.subprocess,'run',job_done),patch('sys.argv',['run.py','run']):
                    run.main();run.main();want=names(dict(better=go));self.assertEqual(began,want);self.assertEqual(load(folder/'state.json')['stage'],'complete run')
                    d=load(folder/'tables/decision.json');self.assertEqual(d['flags'],dict(better=go));self.assertEqual([d[k]['verdict'] for k in ('mixed_usual','mixed_shuffled','plain_text')],['STILL_FAULTY','ALL_HOLD','NO_HARM'] if go else ['ONE_SET']*3);self.assertAlmostEqual(d['perplexity']['BF16']['en'],math.exp(2.1),places=3)
                    with zipfile.ZipFile(folder/run.ZIP) as z:self.assertEqual(sum(x.endswith('.npz') for x in z.namelist()),len(want));self.assertFalse(any('text.jsonl' in x or 'cal/' in x or 'nen/' in x for x in z.namelist()))      # prompts, text and weights stay on the machine
                    first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
                    with patch.multiple(replay,validate=quiet,log=quiet,META=()),patch.object(run,'META',()):run.export(folder);r=replay.replay(folder/run.ZIP,Path(tmp)/'again')
                    self.assertEqual(r['flags'],d['flags']);save(i/'receipt.json',dict(inputs,x='1'))
                    with self.assertRaisesRegex(ValueError,'Stale'):report.report(folder)

LINEAR=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')

def tiny(folder,layers=2):
    """A random two-layer model with the real vocabulary size, saved like a real one."""
    from transformers import MistralConfig,MistralForCausalLM
    torch.manual_seed(0);c=MistralConfig(vocab_size=32768,hidden_size=128,intermediate_size=256,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=32,max_position_embeddings=4096,sliding_window=None,tie_word_embeddings=False)
    c._attn_implementation='sdpa';m=MistralForCausalLM(c).to(torch.bfloat16).eval();m.save_pretrained(folder,safe_serialization=True);return m

def rounded(m,half=2):
    """At most 2*half values everywhere."""
    with torch.no_grad():
        for n,p in m.named_parameters():
            if n.split('.')[-2] in LINEAR:p.copy_((p/p.abs().max()*half).round().clamp(-half,half-1)*.01)
    return m

class Worker(unittest.TestCase):
    def test_answers(self):
        """The fast reader gives the numbers of one plain forward pass per prompt, for three and for four symbols."""
        rng=np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rows=[dict(ids=[rng.integers(0,1000,int(n)).tolist() for n in rng.integers(3,20,2)]) for _ in range(5)]
        for labels in ([SPEC['XYZ']['labels']]*3+[SPEC['123']['labels']]*2,[TOK['WXYZ']['labels']]*3+[TOK['1234']['labels']]*2):
            z,top=worker.read_answers(m,rows,labels,SPEC['letters'],0,4);k=len(labels[0]);self.assertEqual(z.shape,(5,2,2*k+2))
            for i,r in enumerate(rows):
                for l,x in enumerate(r['ids']):
                    with torch.no_grad():w=m(input_ids=torch.tensor([x])).logits[0,-1].float()
                    self.assertEqual(int(top[i,l]),int(w.argmax()));said=w[torch.tensor(SPEC['letters'])].amax(-1)
                    want=torch.cat((w[torch.tensor(labels[i])],said[:k],said.max()[None],w.logsumexp(0)[None])).numpy();np.testing.assert_allclose(z[i,l],want,rtol=2e-3,atol=2e-3)

    def test_text_loss(self):
        """The loss per block is the loss that the model itself reports."""
        rng=np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        x=[rng.integers(0,1000,50).tolist() for _ in range(5)];got=worker.read_text(m,x,2);self.assertEqual((got.shape,got.dtype),((5,),np.float32))
        with torch.no_grad():want=[m(input_ids=torch.tensor([y]),labels=torch.tensor([y])).loss.item() for y in x]
        np.testing.assert_allclose(got,want,rtol=1e-4)

    def test_order(self):
        """NLI scores are stored in E,N,C order, four-option scores in the order of the symbols."""
        rng=np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        ids=[rng.integers(0,1000,9).tolist() for _ in range(2)];meta=dict(pad=0,spec=SPEC,four=TOK);a=worker.answers(m,meta,{'nli-ABC-012':[dict(ids=ids)],'nli-ABC-120':[dict(ids=ids)]},SPEC);b=worker.answers(m,meta,{'bele-ABCD-2':[dict(ids=ids)]},TOK)
        np.testing.assert_allclose(a['nli-ABC-120'][0,0,:3],a['nli-ABC-012'][0,0,[2,0,1]],rtol=1e-3);np.testing.assert_allclose(b['bele-ABCD-2'][0,0,:3],a['nli-ABC-012'][0,0,:3],rtol=1e-3);self.assertEqual(b['bele-ABCD-2'].shape,(1,2,10))

    def test_compare(self):
        old={'nli-ABC-012':np.zeros((4,2,8),np.float32),'nli-ABC-012-top':np.zeros((4,2),np.int32)};new={k:v.copy() for k,v in old.items()};new['nli-ABC-012-top'][0,0]=1;new['text|en']=np.ones(3)
        with patch.object(worker,'old_answers',lambda n:old),patch.object(worker,'log',quiet):self.assertEqual(worker.compare('x',{**old,'text|en':1}),dict(exact=True,agreement=1.));self.assertEqual(worker.compare('x',new),dict(exact=False,agreement=.875))

    def test_pack(self):
        """Packed weights come back exactly, with one to four values per group, negative zero and values of very different size. Five values are refused."""
        g=torch.Generator().manual_seed(3)
        for dtype in (torch.bfloat16,torch.float32):
            v=torch.randn(64,4,generator=g)*10.**torch.randint(-6,3,(64,1),generator=g);v[0]=v[0,0];v[1,1:]=v[1,1];v[2]=torch.tensor([-.5,-0.,0.,.5]);v[3,2:]=v[3,2];w=v.to(dtype).gather(1,torch.randint(0,4,(64,128),generator=g)).reshape(32,256)
            x=worker.pack(w,128);self.assertTrue(torch.equal(worker.unpack(x),w));self.assertEqual((x['values'].dtype,x['codes'].dtype,x['codes'].numel(),tuple(x['values'].shape)),(dtype,torch.uint8,w.numel()//4,(64,4)))
        w=w.clone();w[0,:5]=torch.arange(5.)
        with self.assertRaisesRegex(ValueError,'packed weight differs'):worker.pack(w,128)

    def test_levels_and_put(self):
        x=torch.randn(4,256);self.assertEqual(worker.levels(torch.round(x).clamp(-2,1),128),4);self.assertGreater(worker.levels(x,128),4)
        with tempfile.TemporaryDirectory() as tmp:
            new=lambda:tiny(Path(tmp)/'m');m,q=new(),rounded(new());most,packed=worker.put(m,dict(q.named_parameters()));self.assertTrue(2<most<=4);self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),q.parameters())));self.assertEqual(len(packed),14)
            worker.atomic(Path(tmp)/'nen/x.pt',lambda t:torch.save(packed,t));back=torch.load(Path(tmp)/'nen/x.pt',weights_only=True);self.assertTrue(all(torch.equal(worker.unpack(back[k]),dict(q.named_parameters())[k]) for k in back))      # what is kept is the model that was asked
            good={k:x.clone() for k,x in q.named_parameters()};name='model.layers.1.mlp.up_proj.weight'
            with self.assertRaisesRegex(ValueError,'values in one group'):worker.put(new(),{k:x.clone() for k,x in rounded(new(),8).named_parameters()})
            with self.assertRaisesRegex(ValueError,'changed'):worker.put(new(),dict(good,**{'lm_head.weight':good['lm_head.weight']+1}))
            x=good[name].clone();x[0,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'Non-finite'):worker.put(new(),dict(good,**{name:x}))
            with self.assertRaisesRegex(ValueError,'values in one group|Not compressed'):worker.put(new(),dict(new().named_parameters()))
        x=torch.zeros(10,4);self.assertEqual(worker.own(x).data_ptr(),x.data_ptr());self.assertEqual(worker.own(x[2:3]).untyped_storage().nbytes(),16)

    @unittest.skipUnless(HERE and MACHINE,'needs the AutoRound environment on the 5090')
    def test_released_tool(self):
        """A tiny random model through the real tool: at most four values per group, nothing else changed, and really the recommended recipe."""
        with tempfile.TemporaryDirectory() as tmp:
            old=tiny(Path(tmp));rng=np.random.default_rng(0);rows=[rng.integers(3,1000,int(n)).tolist() for n in rng.integers(40,60,64)]
            q,used=worker.compress(Path(tmp),tokenizer.open_tokenizer('mistral'),rows,C['pad'],'cpu');m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most,packed=worker.put(m,dict(q.named_parameters()));self.assertEqual((most,len(packed)),(4,14))
            self.assertEqual((used['algorithm'],used['iters'],used['lr'],used['batch'],used['samples'],used['seed']),('SignRoundV2Config',1000,.002,8,64,42));print(used,most)

    def test_survival(self):
        """An untouched model keeps everything."""
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rng=np.random.default_rng(0);ask={v:[dict(ids=[rng.integers(0,1000,6).tolist() for _ in range(2)]) for _ in range(12)] for v in nli_views()}
        with patch.dict(C,why_premises=4):
            a=worker.changes(m,dict(pad=0),ask);s=worker.survival(a,a);self.assertEqual(set(s),{'why|'+k for k in FACTORS})
            for v in s.values():self.assertEqual(v.shape,(3,3));np.testing.assert_allclose(v[:,0]/v[:,1],1,rtol=1e-4)

if __name__=='__main__':unittest.main()
