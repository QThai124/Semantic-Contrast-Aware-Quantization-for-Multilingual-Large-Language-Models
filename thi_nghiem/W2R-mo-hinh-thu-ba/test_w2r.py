"""CPU tests. The AutoRound test needs the prepared environment on the 5090, the writer tests need the files of the earlier packages under the home folder. Both are skipped elsewhere."""
import gzip,importlib.util,json,math,tempfile,unittest,zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design,prepare,report,tokenizer,worker
from common import sha,save,load,records
from design import C,B,SEEDS,NEW,FOUR,FACTORS,LANGS,BASIC,GROUPS,plan,group_runs,job,names,nli_views,four_views,truth,places,asked,fresh,opened,questions,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=all((Path.home()/x['path']).is_file() for x in C['questions'].values())
TEXT=all((Path.home()/x['path']).is_file() for x in C['text']['files'].values())
SPEC=dict(ABC=dict(lead=[],labels=[65,66,67]),XYZ=dict(lead=[],labels=[88,89,90]),YNM=dict(lead=[],labels=[200,201,202]),ABCD=dict(lead=[],labels=[65,66,67,68]),WXYZ=dict(lead=[],labels=[87,88,89,90]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(lead=[],labels=[49,50,51]),'1234':dict(lead=[],labels=[49,50,51,52])})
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
    _,k,p=view.split('-');p=int(p);n=len(asked(view,len(fresh())));lab=np.array(SPEC[k]['labels']);z=np.zeros((n,2,10),np.float32)
    pick=np.where(pairs_of_languages(right,n,rng),p,(p+rng.integers(1,4,(n,1)))%4)
    if k=='ABCD':gone=(pick==3)&(rng.random((n,2))<no_d);pick=np.where(gone,rng.integers(0,3,(n,2)),pick)
    np.put_along_axis(z,pick[...,None],1.,-1);top=lab[pick].astype(np.int32)
    if k!='ABCD':bad=rng.random((n,2))<stray;top[bad]=np.array([65,66,67,65])[pick][bad]
    return z,top

def answers(seed,stray,right,no_d,read,loss,read_stray=None):
    rng=np.random.default_rng(seed);out={}
    for v in nli_views():out[v],out[v+'-top']=fake_nli(v,stray,right,rng)
    for v in four_views():out[v],out[v+'-top']=fake_four(v,stray if read_stray is None else read_stray,read,no_d,rng)
    for l in LANGS:out['text|'+l]=np.linspace(loss-.5,loss+.5,C['text']['blocks'],dtype=np.float32)
    return out

# stray answers, NLI right, lost D, reading right, loss on plain text, stray answers on the reading questions (left out: the same)
WORLD={'BF16':(0,.65,0,.72,2.1),'K012':(1.,.6,1.,.55,3.),'WIDE':(0,.64,0,.55,3.01),'MIX':(0,.64,0,.66,3.)}

def tables(keys=None,**change):
    w=dict(WORLD);w.update({dict(bf='BF16').get(k,k.upper()):v for k,v in change.items()});t={'BF16':report.table(answers(1,*w['BF16']),SPEC)}
    for i,k in enumerate(plan() if keys is None else keys):t[k]=report.table(answers(10+i,*w[k[0]]),SPEC)
    return t

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();p=plan();f=lambda *v:len(plan(dict(zip(design.FLAGS,v))));self.assertEqual(len(p),9);self.assertEqual([g['name'] for g in GROUPS],['first','rest','mixed']);self.assertEqual((f(0,0,0),f(1,0,0),f(1,1,0),f(1,1,1)),(0,2,6,9))
        self.assertEqual(p[:2],[('K012',1009),('WIDE',1009)]);self.assertEqual({k for k,_ in p[:6]},{'K012','WIDE'});self.assertEqual({k for k,_ in p[6:]},{'MIX'});self.assertEqual(names()[0],BASIC);self.assertEqual(len(set(names())),10)

    def test_questions(self):
        """The asked questions are those of W2N. The reading prompts for calibration come from other passages."""
        a,b=set(fresh()),set(opened());self.assertEqual((len(a),len(b),len(a&b)),(531,357,0));self.assertFalse({k[0] for k in a}&{k[0] for k in b});n=Counter()
        for p in range(4):
            for i in asked(f'bele-ABCD-{p}',531):n[i]+=1
        self.assertEqual(set(n.values()),{2});self.assertEqual(len(n),531);n=Counter()
        for v in nli_views()[:6]:
            for i in places(v):n[i]+=1
        self.assertEqual(set(n.values()),{3});self.assertEqual(len(n),200)      # three codes per premise
        for r in range(4):
            for p in range(4):self.assertEqual(prepare.turn(r,p)[p],r);self.assertEqual(sorted(prepare.turn(r,p)),[0,1,2,3])

class Inputs(unittest.TestCase):
    @unittest.skipUnless(MACHINE,'needs the files of the earlier packages')
    def test_real_inputs(self):
        """The whole preparation. It stops unless every file of both older models comes back. Then: the new prompts hold the same text as those of Qwen, row by row."""
        with tempfile.TemporaryDirectory() as tmp,patch.object(prepare,'plain_text',prepare.plain_text if TEXT else lambda t:[dict(lang=l,ids=[t.bos_token_id]*C['text']['tokens']) for l in LANGS for _ in range(C['text']['blocks'])]):
            f=Path(tmp);r=prepare.prepare(f);self.assertEqual(set(r),set(prepare.files()));self.assertEqual(prepare.prepare(f),r);self.assertEqual(set(worker.four_questions(f)),set(four_views()));self.assertEqual(set(worker.nli_questions(f)),set(nli_views()))
            t,q=(tokenizer.open_tokenizer(k) for k in ('llama','qwen'));head='<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n';tail='<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
            def text(tok,x):
                s=tok.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False);a,b=(head,tail) if tok is t else ('<|im_start|>user\n','<|im_end|>\n<|im_start|>assistant\n');self.assertTrue(s.startswith(a) and s.endswith(b),s);return s[len(a):-len(b)]
            old={'nli.jsonl':C['questions']['qwen'],'four.jsonl':C['four']['qwen'],**{f'cal/llama-{k}-{s}.jsonl':(C['mixed_before'] if k=='MIX' else C['calibration'])[f'qwen-{k}-{s}'] for k in design.KINDS for s in SEEDS}}
            for n,x in old.items():
                a,b=records(f/'inputs'/n),[r for r in records(design.outside(x)) if r.get('view','nli').split('-')[0] in ('nli','bele')];self.assertEqual(len(a),len(b));step=1 if n.startswith('cal') else 11
                for u,v in list(zip(a,b))[::step]:self.assertEqual([text(t,i) for i in u['ids']],[text(q,i) for i in v['ids']]);self.assertEqual(u.get('view'),v.get('view'))
            said=lambda k:Counter(text(t,x).split(' only, ')[-1].split('.')[0] for s in SEEDS for x in worker.calibration(f,k,s));self.assertEqual(said('K012'),{'A, B or C':3*768})
            for k in ('WIDE','MIX'):
                z=said(k);one=[y for v,c in z.items() for y in v.replace(' or ',', ').split(', ')];self.assertGreater(len(z),1000);self.assertFalse(set(one)&{*'XYZxyz0123','yes','maybe','no'});self.assertEqual(Counter(len(v.replace(' or ',', ').split(', ')) for v in z.elements()),{3:3*768} if k=='WIDE' else {3:3*6*M['premises'],4:3*2*M['questions']})
            spec=load(f/'inputs/formats.json');self.assertEqual([t.decode([i]) for k in (*C['nli_formats'],*FOUR) for i in spec[k]['labels']],[s for k in (*C['nli_formats'],*FOUR) for s in {**C['nli_formats'],**B['formats']}[k]['symbols']]);self.assertTrue(all(spec[k]['lead']==[] for k in spec if k!='letters'))
            self.assertEqual(t.convert_ids_to_tokens(C['pad']),'<|finetune_right_pad_id|>');x=worker.plain_text(f);self.assertTrue(all(b[0]==t.bos_token_id for v in x.values() for b in v))
            if TEXT:self.assertEqual(len({str(b) for v in x.values() for b in v}),2*C['text']['blocks'])
            p=f/'inputs/cal/llama-WIDE-1009.jsonl';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed'):prepare.prepare(f)
            with self.assertRaisesRegex(ValueError,'Changed'):worker.calibration(f,'WIDE',1009)

    @unittest.skipUnless(MACHINE,'needs the files of the earlier packages')
    def test_model(self):
        """The checkpoint has the shape that our reader expects: one more family, the same layer names, no tied head, no sliding window."""
        from transformers import AutoConfig
        c=AutoConfig.from_pretrained(str(design.weights()));self.assertEqual((c.model_type,c.num_hidden_layers,c.hidden_size,c.vocab_size,c.tie_word_embeddings,c.attention_bias,c.mlp_bias),('llama',32,4096,128256,False,False,False));self.assertIsNone(getattr(c,'sliding_window',None))
        x=load(design.weights()/'model.safetensors.index.json')['weight_map'];self.assertEqual({f'model.layers.{i}.{k}.weight' for i in range(32) for k in worker.LAYERS},{k for k in x if 'proj' in k});self.assertEqual(set(x.values()),{k for k in C['models'][C['model']]['files'] if k.endswith('.safetensors')})

    def test_plain_text(self):
        """The text comes from the end of the hash order, only whole blocks."""
        class Words:
            def encode(self,s):return [1]+[int(w) if w.isdigit() else 7 for w in s.split()]
        with tempfile.TemporaryDirectory() as tmp:
            files={}
            for l in LANGS:
                p=Path(tmp)/f'{l}.gz'
                with gzip.open(p,'wt',encoding='utf8') as h:
                    for i in range(40):h.write(json.dumps(dict(text=f'{l} {i} '+'word  number\n'*(400 if i%4 else 20)))+'\n')
                files[l]=dict(p=p)
            text=dict(C['text'],files=files,blocks=5,tokens=60)
            with patch.dict(C,text=text),patch.object(prepare,'outside',lambda x:x['p']):x=prepare.plain_text(Words())
            self.assertEqual([r['lang'] for r in x],[l for l in LANGS for _ in range(5)]);self.assertTrue(all(len(r['ids'])==60 and r['ids'][0]==1 for r in x))
            long=[i for i in range(40) if i%4];want=sorted(range(30),key=lambda j:prepare.digest(f'w2e-en-{j}'))[-5:][::-1];self.assertEqual([r['ids'][2] for r in x[:5]],[long[j] for j in want])
            with patch.dict(C,text=dict(text,blocks=31)),patch.object(prepare,'outside',lambda x:x['p']),self.assertRaisesRegex(ValueError,'Too few'):prepare.plain_text(Words())

class Rules(unittest.TestCase):
    def test_counts(self):
        """The numbers of one table, checked on answers that are known."""
        x=answers(3,0,1.,0,1.,2.);r=report.four(x,'ABCD',SPEC);self.assertEqual((r['free'],r['forced'],r['invalid'],r['wrong']),(100,100,0,0));self.assertAlmostEqual(r['chosen4'],25,delta=.1);self.assertAlmostEqual(report.table(x,SPEC)['text']['vi'],2,places=5)
        x=answers(3,1.,.7,1.,1.,2.);r=report.four(x,'ABCD',SPEC);self.assertEqual((r['chosen4'],r['right4'],r['right_abc']),(0,0,100));t=report.table(x,SPEC);self.assertEqual((t['new']['invalid'],t['new']['wrong'],t['YNM']['invalid'],t['other']['invalid'],t['ABC']['invalid']),(100,100,100,100,0));self.assertAlmostEqual(t['nli']['free'],t['ABC']['free']/3)

    def test_symbols(self):
        f=lambda **k:report.symbols_rule(tables(**k),'new','ABC');r=f();self.assertEqual((r['verdict'],r['fault']),('FAULT_CURED',True));self.assertGreater(r['gain']['value'],50);self.assertEqual(report.symbols_rule(tables(),'other','ABCD')['verdict'],'FAULT_CURED')
        no=lambda **k:(f(**k)['verdict'],[n for n,x in f(**k)['parts'].items() if not x])
        self.assertEqual(no(wide=(.05,.7,0,.55,3.)),('FAULT_NOT_CURED',['no_wrong_letters','no_other_words']));self.assertEqual(no(wide=(0,.5,0,.55,3.)),('FAULT_NOT_CURED',['plain_kept']));self.assertEqual(no(bf=(0,.4,0,.72,2.),wide=(0,.5,0,.55,3.)),('FAULT_CURED',[]))      # below the gate only the answers count, not the score
        self.assertEqual(f(k012=(0,.6,1.,.55,3.))['verdict'],'NO_FAULT');self.assertEqual(f(k012=(.06,.6,1.,.55,3.))['verdict'],'UNCLEAR')

    def test_fourth(self):
        f=lambda **k:report.fourth(tables(**k));no=lambda **k:(f(**k)['verdict'],[n for n,x in f(**k)['parts'].items() if not x]);self.assertEqual(no(),('LOST_AND_KEPT',[]))
        self.assertEqual(no(wide=(0,.64,.7,.62,3.)),('LOST_NOT_KEPT',['chosen_again']));self.assertEqual(f(k012=(1.,.6,0,.55,3.))['verdict'],'NOT_LOST');self.assertEqual(f(bf=(0,.65,0,.4,2.))['verdict'],'UNREADABLE')
        t=tables();t['K012',1031]['ABCD']['chosen4']=20.;self.assertEqual(report.fourth(t)['verdict'],'UNCLEAR')

    def test_mixed(self):
        f=lambda **k:report.mixed_rule(tables(**k));r=f();self.assertEqual(r['verdict'],'ALL_HOLD');self.assertGreater(r['reading_gain']['value'],8);v=lambda **k:[n for n,x in f(**k)['parts'].items() if not x]
        self.assertEqual(v(mix=(.1,.78,0,.8,3.)),['clean_symbols']);self.assertEqual(v(mix=(0,.64,.9,.72,3.)),['d_in_place','reads_better']);self.assertEqual(v(mix=(0,.64,0,.56,3.)),['reads_better']);self.assertEqual(v(mix=(0,.54,0,.66,3.)),['nli_kept'])
        self.assertEqual(report.mixed_rule(tables(plan()[:6]))['verdict'],'NOT_RUN')

    def test_plain_text(self):
        r=report.text_rule(tables());self.assertEqual(r['verdict'],'NO_HARM');self.assertAlmostEqual(r['loss_change']['en']['value'],.01,places=5);self.assertEqual(report.text_rule(tables(wide=(0,.64,0,.55,3.06)))['verdict'],'HARM');t=tables()
        for s in SEEDS:t['WIDE',s]['text']['vi']+=.1      # one language is enough
        self.assertEqual(report.text_rule(t)['verdict'],'HARM')

    def test_conditions(self):
        first=group_runs(GROUPS[0]);self.assertTrue(report.readable(tables([])));self.assertFalse(report.readable(tables([],bf=(.3,.65,0,.72,2.))));self.assertTrue(report.readable(tables([],bf=(.2,.65,0,.72,2.))))
        t=tables(first);self.assertTrue(report.shows_fault(t));self.assertEqual({f(t)['verdict'] for f in (lambda t:report.symbols_rule(t,'new','ABC'),report.fourth,report.text_rule)},{'ONE_SET'})
        clean=(0,.6,0,.55,3.);self.assertFalse(report.shows_fault(tables(first,k012=clean)))
        for x in ((1.,.6,0,.55,3.,0),(0,.6,0,.55,3.,1.),(0,.6,1.,.55,3.)):self.assertTrue(report.shows_fault(tables(first,k012=x)))      # each of the three faults alone
        six=plan()[:6];self.assertTrue(report.holds(tables(six)));self.assertFalse(report.holds(tables(six,wide=(.96,.64,0,.55,3.))));self.assertTrue(report.holds(tables(six,wide=(.96,.64,0,.55,3.,0))));self.assertFalse(report.holds(tables(six,k012=(0,.6,1.,.55,3.))))

    def test_interval(self):
        x=report.spread([1,2,3]);self.assertAlmostEqual(x['ci'][0],2-4.302653/3**.5,places=3);self.assertAlmostEqual(x['value'],2)

class Whole(unittest.TestCase):
    def test_run_and_replay(self):
        """The real main loop with made-up jobs: every condition switches exactly its own runs, nothing starts twice, and the archive replays."""
        import replay,run
        for change,go in (({},3),({'WIDE':(.97,.64,0,.55,3.)},2),({'K012':(0,.6,0,.55,3.)},1),({'BF16':(.4,.65,0,.72,2.1)},0)):
            w={**WORLD,**change};want_flags=dict(zip(design.FLAGS,[i<go for i in range(3)]))
            with self.subTest(go=go),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'work';i=folder/'inputs';save(i/'formats.json',SPEC);inputs={'formats.json':sha(i/'formats.json')};save(i/'receipt.json',inputs);began=[];why={'why|'+k:np.ones((33,3),np.float32) for k in FACTORS};free=iter([5.,5.,30.]+[30.]*99)
                def job_done(cmd,**_):
                    n=cmd[-1];began.append(n);bf=n==BASIC;x=answers(20+names().index(n),*w['BF16' if bf else next(k for k in plan() if job(*k)==n)[0]])
                    if not bf:x.update(why)
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=load(folder/'lock.json')['id'],job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,packed_sha='x'))))
                with patch.multiple(run,WORK=folder,validate=quiet,check_weights=quiet,env=lambda:{},prepare=lambda f:inputs,log=quiet,free_gib=lambda:next(free)),patch.multiple(report,log=quiet),patch.object(run.subprocess,'run',job_done),patch.object(run.time,'sleep',quiet),patch('sys.argv',['run.py','run']):
                    run.main();run.main();want=names(want_flags);self.assertEqual(began,want);self.assertEqual(len(want),1+(0,2,6,9)[go]);self.assertEqual(load(folder/'state.json')['stage'],'complete run')
                    d=load(folder/'tables/decision.json');self.assertEqual(d['flags'],want_flags);self.assertEqual([d[k]['verdict'] for k in ('pairs','reading','fourth','mixed','plain_text')] if go else None,{3:['FAULT_CURED','FAULT_CURED','LOST_AND_KEPT','ALL_HOLD','NO_HARM'],2:['UNCLEAR','UNCLEAR','LOST_AND_KEPT','NOT_RUN','NO_HARM'],1:['ONE_SET']*3+['NOT_RUN','ONE_SET'],0:None}[go]);self.assertAlmostEqual(d['perplexity']['BF16']['en'],math.exp(2.1),places=3)
                    self.assertEqual([(folder/f'after-{g["name"]}.json').is_file() for g in GROUPS],[i<go for i in range(3)])
                    with zipfile.ZipFile(folder/run.ZIP) as z:self.assertEqual(sum(x.endswith('.npz') for x in z.namelist()),len(want));self.assertFalse(any(k in x for x in z.namelist() for k in ('text.jsonl','nli.jsonl','four.jsonl','cal/','nen/')))      # prompts, text and weights stay on the machine
                    first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
                    with patch.multiple(replay,validate=quiet,log=quiet):r=replay.replay(folder/run.ZIP,Path(tmp)/'again')
                    self.assertEqual(r['flags'],d['flags']);save(i/'receipt.json',dict(inputs,x='1'))
                    with self.assertRaisesRegex(ValueError,'Stale'):report.report(folder)

LINEAR=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')

def tiny(folder,layers=2):
    """A random two-layer model with the vocabulary and the position code of the real one, saved like a real one."""
    from transformers import LlamaConfig,LlamaForCausalLM
    torch.manual_seed(0);c=LlamaConfig(vocab_size=128256,hidden_size=128,intermediate_size=256,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=131072,tie_word_embeddings=False,rope_theta=500000.,rope_scaling=dict(factor=8.,high_freq_factor=4.,low_freq_factor=1.,original_max_position_embeddings=8192,rope_type='llama3'),bos_token_id=128000,eos_token_id=[128001,128008,128009])
    c._attn_implementation='sdpa';m=LlamaForCausalLM(c).to(torch.bfloat16).eval();m.save_pretrained(folder,safe_serialization=True);return m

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
        for labels in ([SPEC['XYZ']['labels']]*3+[SPEC['123']['labels']]*2,[SPEC['WXYZ']['labels']]*3+[SPEC['1234']['labels']]*2):
            z,top=worker.read_answers(m,rows,labels,SPEC['letters'],C['pad'],4);k=len(labels[0]);self.assertEqual(z.shape,(5,2,2*k+2))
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
        ids=[rng.integers(0,1000,9).tolist() for _ in range(2)];meta=dict(pad=0,spec=SPEC);a=worker.answers(m,meta,{'nli-ABC-012':[dict(ids=ids)],'nli-ABC-120':[dict(ids=ids)]},SPEC);b=worker.answers(m,meta,{'bele-ABCD-2':[dict(ids=ids)]},SPEC)
        np.testing.assert_allclose(a['nli-ABC-120'][0,0,:3],a['nli-ABC-012'][0,0,[2,0,1]],rtol=1e-3);np.testing.assert_allclose(b['bele-ABCD-2'][0,0,:3],a['nli-ABC-012'][0,0,:3],rtol=1e-3);self.assertEqual(b['bele-ABCD-2'].shape,(1,2,10))

    def test_compare(self):
        old={'nli-ABC-012':np.zeros((4,2,8),np.float32),'nli-ABC-012-top':np.zeros((4,2),np.int32)};new={k:v.copy() for k,v in old.items()};new['nli-ABC-012-top'][0,0]=1;new['text|en']=np.ones(3)
        with patch.object(worker,'log',quiet):self.assertEqual(worker.compare({**old,'text|en':1},old),dict(exact=True,agreement=1.));self.assertEqual(worker.compare(new,old),dict(exact=False,agreement=.875))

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
            q,used=worker.compress(Path(tmp),tokenizer.open_tokenizer('llama'),rows,C['pad'],'cpu');m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most,packed=worker.put(m,dict(q.named_parameters()));self.assertEqual((most,len(packed)),(4,14))
            self.assertEqual((used['algorithm'],used['iters'],used['lr'],used['batch'],used['samples'],used['seed']),('SignRoundV2Config',1000,.002,8,64,42));print(used,most)

    def test_survival(self):
        """An untouched model keeps everything."""
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rng=np.random.default_rng(0);ask={v:[dict(ids=[rng.integers(0,1000,6).tolist() for _ in range(2)]) for _ in range(12)] for v in nli_views()}
        with patch.dict(C,why_premises=4):
            a=worker.changes(m,dict(pad=0),ask);s=worker.survival(a,a);self.assertEqual(set(s),{'why|'+k for k in FACTORS})
            for v in s.values():self.assertEqual(v.shape,(3,3));np.testing.assert_allclose(v[:,0]/v[:,1],1,rtol=1e-4)

if __name__=='__main__':unittest.main()
