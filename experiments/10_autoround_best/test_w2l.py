"""CPU tests. The AutoRound tests need the prepared environment on the 5090 and are skipped elsewhere.
On a laptop, W2L_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
import gzip,importlib.util,json,os,tempfile,unittest,zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design,prepare,report,tokenizer,worker
from common import sha,save,digest,encode,lines,load,records
from design import C,CODES,MODELS,SEEDS,KINDS,BEFORE,NEW,FACTORS,plan,before,job,names,views,rows_of,truth,sizes,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=(Path.home()/C['formats']['path']).is_file()
SPEC=dict(ABC=dict(labels=[65,66,67]),XYZ=dict(labels=[88,89,90]),YNM=dict(labels=[200,201,202]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(labels=[49,50,51])})
WORDS=dict(exact=[[200],[201],[202]],capital=[[210],[211],[212]],first=[[89],[77],[78]],the=[300])
quiet=lambda *_:None

def fake(view,p_wrong,p_right,rng,word):
    """Answers with a chosen share of wrong letters and of right answers. word: what is written instead of yes, maybe, no (None: the offered word)."""
    y=truth(view);n=len(y);_,k,code=view.split('-');lab=np.array(SPEC[k]['labels']);at=report.spots(code)
    z=np.zeros((n,2,8),np.float32);right=np.repeat(rng.random(n)<p_right,2).reshape(n,2)
    pick=np.where(right,y[:,None],(y[:,None]+1)%3)
    np.put_along_axis(z,pick[...,None],1.,-1);top=lab[at][pick].astype(np.int32)
    if k in NEW:
        bad=rng.random((n,2))<p_wrong;top[bad]=np.array([65,66,67])[at[pick]][bad]
    if k=='YNM' and word:top=np.array(dict(capital=[210,211,212],letter=[65,66,67],the=[300]*3)[word],np.int32)[pick]
    return z,top

def answers(seed,p_wrong,p_right,p_abc=None,word=None):
    rng=np.random.default_rng(seed);out={}
    for v in views():out[v],out[v+'-top']=fake(v,p_wrong,p_right if 'ABC' not in v or p_abc is None else p_abc,rng,word)
    return out

BASIC=dict(K012=(.3,.6,.5,'letter'),CYC=(.3,.6,.6,'letter'),MULTI=(0,.7,.6,'capital'),WIDE=(0,.72,.6,None),TEXT=(0,.4,.4,None),**{'K012@best':(.3,.6,.5,'letter'),'WIDE@best':(0,.78,.66,None)})      # wrong letters, right on new symbols and words, right on A/B/C, words

def tables(bf=.8,bf_word=None,**change):
    """A made-up run set."""
    t={};talk={};w=dict(BASIC,**change)
    for f in MODELS:
        x=answers(1,0,bf,word=bf_word);t[f]=report.table(x,SPEC);talk[f]=report.said(x,SPEC,WORDS)
        for i,(g,s,k) in enumerate([*before(),*plan()]):
            if g==f:p,r,a,word=w[k];x=answers(10+i,p,r,a,word);t[g,s,k]=report.table(x,SPEC);talk[g,s,k]=report.said(x,SPEC,WORDS)
    return report.analyze(t,talk,{})|dict(stop=report.stop_rule(t,talk))

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();p=plan()
        q,m=MODELS;one=lambda s:[(q,s,'WIDE'),(m,s,'WIDE'),(q,s,'K012@best'),(q,s,'WIDE@best')]
        self.assertEqual(p,[*one(1009),*one(1031),*one(1201),*[(q,s,'TEXT') for s in SEEDS],(m,1009,'K012@best'),(m,1009,'WIDE@best')]);self.assertEqual(design.first_stage(),p[:4]);self.assertEqual(len(before()),18)
        self.assertEqual({(f,k):len(design.seeds_of(f,k)) for f in MODELS for k in (*BEFORE,*KINDS)},{(f,k):0 if (f,k)==(m,'TEXT') else 1 if f==m and '@' in k else 3 for f in MODELS for k in (*BEFORE,*KINDS)})
        self.assertEqual({design.recipe(k) for k in KINDS if '@' not in k},{'default'});self.assertEqual(design.recipe('WIDE@best'),'best');self.assertEqual(design.cal_name(q,1009,'WIDE@best'),design.cal_name(q,1009,'WIDE'))
        self.assertEqual(len(views()),19);self.assertEqual(names()[:2],['bf16-pubqwen','bf16-pubmistral']);self.assertEqual(len(design.cal_names()),13)

    def test_pool(self):
        """No test symbol is in the pool, and every kind can fill a prompt."""
        test={'X','Y','Z','1','2','3',*C['words'],*(w.capitalize() for w in C['words'])}
        for k,v in C['wide'].items():self.assertFalse(set(v['symbols'])&test,k);self.assertGreaterEqual(len(set(v['symbols'])),6);self.assertEqual(len(set(v['symbols'])),len(v['symbols']))
        n=Counter();seen=set()
        for s in SEEDS:
            for row in range(3*C['cal_premises']):
                for j in (0,1):
                    x=prepare.wide(s,row,j);self.assertEqual(len(set(x['symbols'])),3);k=[a for a,b in C['wide'].items() if set(x['symbols'])<=set(b['symbols'])];self.assertEqual(len(k),1);n[k[0]]+=1;seen|=set(x['symbols'])
        self.assertEqual(set(n),set(C['wide']));self.assertGreater(min(n.values()),320);self.assertFalse(seen&test);self.assertEqual(len(seen),sum(len(set(v['symbols'])) for v in C['wide'].values()))

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_w2j_comes_back(self):
        """The published numbers of W2J, recomputed here from its answers."""
        spec=load(design.outside(C['formats']));t={}
        for f in MODELS:
            t[f]=report.table(design.reference(f),spec[design.family(f)])
            for k in before():
                if k[0]==f:t[k]=report.table(design.old_answers(job(*k)),spec[design.family(f)])
        a,b=report.cure(t,'pubqwen','MULTI'),report.cure(t,'pubmistral','MULTI');self.assertEqual((a['cured'],b['cured']),(False,True));self.assertEqual([n for n,v in a['parts'].items() if not v],['no_other_words'])
        self.assertAlmostEqual(a['invalid']['value'],2.32,places=2);self.assertAlmostEqual(a['free']['value'],45.8,places=1);self.assertAlmostEqual(b['free']['value'],41.8,places=1);self.assertAlmostEqual(np.mean(report.pick(t,'pubqwen','CYC','wrong')),100,places=1)

class Inputs(unittest.TestCase):
    def tokenizers(self):
        out={}
        for f in ('qwen','mistral'):
            try:out[f]=tokenizer.open_tokenizer(f)
            except ValueError:pass
        p=os.environ.get('W2L_QWEN_TOKENIZER')
        if 'qwen' not in out and p:
            t=out['qwen']=tokenizer.open_tokenizer('qwen',p)
            t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
        return out

    def test_prepare(self):
        """The whole step on made-up premises: W2G's sets come back, WIDE changes only the symbols and the word that names them, the passages are long, plain and used once."""
        tt=self.tokenizers()
        if not tt:self.skipTest('no tokenizer')
        for f,t in tt.items():
            with tempfile.TemporaryDirectory() as tmp,patch.object(Path,'home',lambda tmp=tmp:Path(tmp)),patch.object(prepare,'log',quiet):
                home=Path(tmp);cal={};n=6;texts=dict(en=lambda i:f'Document {i} says '+' '.join(f'word{i*7+q} is here.' for q in range(900)),vi=lambda i:f'Tài liệu {i} nói '+' '.join(f'từ thứ {i*7+q} ở đây.' for q in range(900)))
                def put(name,rows):lines(home/name,rows);return dict(path=name,sha256=sha(home/name))
                def packed(name,rows):
                    with gzip.open(home/name,'wt',encoding='utf8') as h:h.write(''.join(json.dumps(dict(text=x))+'\n' for x in rows))
                    return dict(path=name,sha256=sha(home/name))
                for s in SEEDS:
                    blocks=[((f'The cat {s} {i} sat.',[f'A cat {i} {x}.' for x in 'enc']),(f'Con mèo {s} {i} ngồi.',[f'Mèo {i} {x}.' for x in 'enc'])) for i in range(n)]
                    cal[f'{f}-K012-{s}']=put(f'k{s}',[dict(id=f'{i}-{q}',ids=[prepare.tokens(t,prepare.nli(prepare.ABC,'012',p,h[q])) for p,h in pair]) for i,pair in enumerate(blocks) for q in range(3)])
                    for k in ('CYC','MULTI'):cal[f'{f}-{k}-{s}']=put(f'{k}{s}',prepare.calibration(t,blocks,s,k))
                new=dict(C,cal_premises=n,calibration=cal,formats=put('formats',[dict(x=1)]),questions={},text=dict(C['text'],samples=4,tokens=64,used_before=2,files={k:packed(k,[g(i) for i in range(12)]) for k,g in texts.items()}))
                with patch.dict(C,new),patch.object(prepare,'MODELS',('pub'+f,)),patch.object(prepare,'open_tokenizer',lambda g,p=None:t):
                    mine=[k for k in plan() if k[0]=='pub'+f];nn=sorted({design.cal_name(*k) for k in mine})
                    with patch.object(prepare,'cal_names',lambda:nn):
                        r=prepare.prepare(home/'work');self.assertEqual(len(r),2+len(nn));self.assertEqual(prepare.prepare(home/'work'),r)
                        w=load(home/'work/inputs/words.json')[f];self.assertTrue(all(map(len,(*w['exact'],*w['capital'],w['the']))));self.assertEqual([t.decode([x[0]]).strip() for x in w['capital']],['Yes','Maybe','No'])
                        for _,s,k in mine:
                            rows=records(home/'work/inputs/cal'/design.cal_name('pub'+f,s,k));got=worker.calibration(home/'work','pub'+f,s,k)
                            self.assertEqual(got,[x for q in rows for x in q['ids']])
                            if k=='TEXT':self.assertEqual({len(x) for x in got},{64});self.assertEqual(len(got),4);continue
                            if k=='K012@best':self.assertEqual(rows,records(home/f'k{s}'));continue
                            for i,q in enumerate(rows):
                                for j in (0,1):
                                    x=prepare.wide(s,i,j);u=t.decode(q['ids'][j]);a,b,c=x['symbols'];self.assertIn(f"Answer with one {x['word']} only, {a}, {b} or {c}.",u)
                                    pair=blocks_of(s,i//3,n)[j];self.assertEqual(q['ids'][j],prepare.tokens(t,prepare.nli(x,C['rotation'][i//3%3],pair[0],pair[1][i%3])))
                        if f=='qwen':
                            first=[tuple(x) for s in SEEDS for x in worker.calibration(home/'work','pubqwen',s,'TEXT')];self.assertEqual(len(set(first)),12)
                        p=home/'work/inputs/cal'/nn[0];p.write_bytes(p.read_bytes()+b' ')
                        with self.assertRaisesRegex(ValueError,'Changed'):prepare.prepare(home/'work')
                        with self.assertRaisesRegex(ValueError,'Changed'):worker.calibration(home/'work','pub'+f,int(nn[0][:-6].split('-')[-1]),nn[0].split('-')[1])
                    cal[f'{f}-MULTI-{SEEDS[0]}']=put('bad',records(home/f'CYC{SEEDS[0]}'))
                    with self.assertRaisesRegex(ValueError,'do not come back'):prepare.build(f,t)

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_real_inputs(self):
        """The real files: W2G's prompts come back, sizes fit, and token counts are close to those of CYC."""
        with tempfile.TemporaryDirectory() as tmp:
            r=prepare.prepare(Path(tmp));self.assertEqual(len(r),2+13)
            for f,s,k in plan():
                x=worker.calibration(Path(tmp),f,s,k)
                if k!='TEXT':n=sum(len(q) for r in records(design.outside(C['calibration'][f'{design.family(f)}-CYC-{s}'])) for q in r['ids']);self.assertLess(abs(sum(map(len,x))/n-1),.05)
                else:self.assertEqual({len(q) for q in x},{C['text']['tokens']});self.assertEqual(len({tuple(q) for q in x}),C['text']['samples'])
            w=load(Path(tmp)/'inputs/words.json');spec=load(Path(tmp)/'inputs/formats.json')
            for f in ('qwen','mistral'):self.assertTrue(all(i in w[f]['exact'][c] for c,i in enumerate(spec[f]['YNM']['labels'])))
        for f in MODELS:self.assertEqual(set(worker.questions(f)),set(views()))

def blocks_of(s,i,n):return ((f'The cat {s} {i} sat.',[f'A cat {i} {x}.' for x in 'enc']),(f'Con mèo {s} {i} ngồi.',[f'Mèo {i} {x}.' for x in 'enc']))

class Rules(unittest.TestCase):
    def test_cure(self):
        d=tables();self.assertEqual(d['tool'],'CURED')
        for f in MODELS:self.assertEqual((d['cure'][f]['WIDE']['cured'],d['cure'][f]['MULTI']['cured'],d['words'][f]['verdict']),(True,True,'WORKS'))
        self.assertEqual(set(d['text']),{'pubqwen'});self.assertEqual([d['best'][f]['verdict'] for f in MODELS],['FAULT_CURED','ONE_SET']);self.assertEqual([x['verdict'] for x in d['best']['pubqwen']['over_default'].values()],['BETTER']*2)
        self.assertEqual([x['verdict'] for x in d['text']['pubqwen'].values()],['SHUFFLED_BETTER']*2)
        d=tables(WIDE=(.1,.8,.6,None));self.assertEqual(d['tool'],'NOT_CURED');self.assertFalse(d['cure']['pubqwen']['WIDE']['parts']['no_wrong_letters'])
        d=tables(WIDE=(0,.3,.6,None));self.assertEqual([n for n,v in d['cure']['pubqwen']['WIDE']['parts'].items() if not v],['more_right'])
        d=tables(WIDE=(0,.72,.4,None));self.assertEqual([n for n,v in d['cure']['pubqwen']['WIDE']['parts'].items() if not v],['ABC_kept'])
        d=tables(bf=.3,WIDE=(0,.3,.3,None));self.assertEqual((d['tool'],d['text']['pubqwen']['new']['verdict']),('CURED','UNREADABLE'))      # accuracy below the gate is not judged

    def test_words(self):
        d=tables(WIDE=(0,.72,.6,'capital'));self.assertEqual(d['words']['pubqwen']['verdict'],'NO');self.assertEqual(d['words']['pubqwen']['WIDE']['capital']['value'],100);self.assertAlmostEqual(d['words']['pubqwen']['WIDE']['joint_any_case']['value'],72,delta=3);self.assertEqual(d['words']['pubqwen']['CYC']['letter']['value'],100)
        self.assertEqual(tables(bf_word='capital')['words']['pubmistral']['verdict'],'UNREADABLE');self.assertEqual(d['words']['pubqwen']['BF16']['exact'],100)

    def test_text(self):
        v=lambda **k:[x['verdict'] for x in tables(**k)['text']['pubqwen'].values()]
        self.assertEqual(v(TEXT=(0,.9,.9,None)),['TEXT_BETTER']*2);self.assertEqual(v(TEXT=(0,.72,.6,None),WIDE=(0,.72,.6,None))[0] in ('ALIKE','UNCLEAR'),True)

    def test_best(self):
        """The recommended recipe: no fault, a fault that stays, and accuracy against the default recipe."""
        v=lambda **k:tables(**{a.replace('_','@'):b for a,b in k.items()})['best']['pubqwen']
        self.assertEqual(v(K012_best=(0,.6,.5,None))['verdict'],'NO_FAULT');self.assertEqual(v(K012_best=(.06,.6,.5,None))['verdict'],'UNCLEAR')
        x=v(WIDE_best=(.1,.9,.66,None));self.assertEqual((x['verdict'],[n for n,ok in x['WIDE']['parts'].items() if not ok]),('FAULT_NOT_CURED',['no_wrong_letters','no_other_words']))
        self.assertEqual([y['verdict'] for y in v(WIDE_best=(0,.6,.4,None))['over_default'].values()],['WORSE']*2)

    def test_stop(self):
        """Each part of the stop rule ends the package on its own."""
        bad=lambda **k:[n for n,v in tables(**{a.replace('_','@'):b for a,b in k.items()})['stop']['parts'].items() if not v]
        self.assertTrue(tables()['stop']['go']);self.assertEqual(bad(WIDE=(.1,.85,.6,None)),['clean'])
        self.assertEqual(bad(WIDE=(0,.5,.6,None)),['accuracy_kept']);self.assertEqual(bad(WIDE=(0,.72,.4,None)),['accuracy_kept'])
        self.assertEqual(bad(K012_best=(0,.6,.5,None)),['best_fault']);self.assertEqual(bad(WIDE_best=(.06,.85,.66,None)),['best_clean']);self.assertEqual(bad(WIDE_best=(0,.5,.66,None)),['best_accuracy_kept'])

    def test_whole_report(self):
        """Every job faked on disk, then the same path as in the real run, twice."""
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);i=folder/'inputs';save(i/'formats.json',{'qwen':SPEC,'mistral':SPEC});save(i/'words.json',{'qwen':WORDS,'mistral':WORDS});inputs={n:sha(i/n) for n in ('formats.json','words.json')};save(i/'receipt.json',inputs)
            with patch.dict(C,formats=dict(C['formats'],sha256=inputs['formats.json'])),patch.object(report,'old_answers',lambda n:answers(len(n),.3 if 'MULTI' not in n else 0,.6,word='letter')):
                p=dict(files=design.identity(),protocol=dict(C),env={},inputs=inputs);uid=digest(encode(p));save(folder/'lock.json',dict(id=uid,**p))
                for q,n in enumerate(names()):
                    bf=n.startswith('bf16');x=answers(1 if bf else 20+q,.4 if 'K012' in n else 0,.8 if bf else .7)
                    if not bf:x.update({'why|'+k:np.ones((37,3),np.float32) for k in FACTORS})
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=uid,job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,lr=None,minmax_lr=.005))))
                report.report(folder);first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
                self.assertEqual(load(folder/'tables/decision.json')['tool'],'CURED');self.assertEqual(len((folder/'tables/runs.csv').read_text(encoding='utf8').splitlines()),1+(2+18+len(plan()))*4)
                import run
                for go,n in ((True,2+len(plan())),(False,2+len(design.first_stage()))):      # the archive holds every run, or only the first stage if the rule stopped the package
                    with patch.object(report,'stop_rule',lambda t,talk,g=go,old=report.stop_rule:dict(old(t,talk),go=g)):run.export(folder)
                    with zipfile.ZipFile(folder/run.ZIP) as z:q=z.namelist()
                    self.assertEqual(sum(x.endswith('.npz') for x in q),n);self.assertEqual('tables/decision.json' in q,go);self.assertIn('tables/first.txt',q)
                self.assertTrue(report.first(folder)['go'])
                save(i/'receipt.json',dict(inputs,x='1'))
                with self.assertRaisesRegex(ValueError,'Stale'):report.report(folder)

class Whole(unittest.TestCase):
    def test_run_stops_and_replays(self):
        """The real main loop with made-up jobs: it ends after the first stage when WIDE is bad, runs everything when it is good, starts nothing twice, and the archive replays."""
        import replay,run
        for right,jobs in ((.3,2+len(design.first_stage())),(.72,len(names()))):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'work';i=folder/'inputs';save(i/'formats.json',{'qwen':SPEC,'mistral':SPEC});save(i/'words.json',{'qwen':WORDS,'mistral':WORDS});inputs={n:sha(i/n) for n in ('formats.json','words.json')};save(i/'receipt.json',inputs);began=[]
                def job_done(cmd,**_):
                    n=cmd[-1];bf=n.startswith('bf16');began.append(n);x=answers(1 if bf else 20+len(began),.4 if 'K012' in n else 0,.8 if bf else right,.8 if bf else .6)
                    if not bf:x.update({'why|'+k:np.ones((37,3),np.float32) for k in FACTORS})
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=load(folder/'lock.json')['id'],job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,lr=None,minmax_lr=.005))))
                old=lambda n:answers(len(n),0 if 'MULTI' in n else .3,.7 if 'MULTI' in n else .6,.6,word='letter')
                with patch.dict(C,formats=dict(C['formats'],sha256=inputs['formats.json'])),patch.object(report,'old_answers',old),patch.multiple(run,WORK=folder,validate=quiet,check_weights=quiet,env=lambda:{},prepare=lambda f:inputs,log=quiet),patch.object(report,'log',quiet),patch.object(run.subprocess,'run',job_done),patch('sys.argv',['run.py','run']):
                    run.main();run.main()
                    self.assertEqual(began,names()[:jobs]);self.assertEqual(load(folder/'state.json')['stage'],'complete run' if jobs==len(names()) else 'stopped after the first stage')
                    with patch.multiple(replay,validate=quiet,log=quiet),patch.object(replay,'META',()),patch.object(run,'META',()):run.export(folder);d=replay.replay(folder/run.ZIP,Path(tmp)/'again')
                self.assertEqual('tool' in d,jobs==len(names()))

def tiny(folder,kind='qwen',layers=2):
    """A random two-layer model with the real vocabulary size, saved like a real one."""
    from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
    size=dict(qwen=151936,mistral=32768)[kind];cfg,cls=dict(qwen=(Qwen3Config,Qwen3ForCausalLM),mistral=(MistralConfig,MistralForCausalLM))[kind]
    torch.manual_seed(0);c=cfg(vocab_size=size,hidden_size=128,intermediate_size=256,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=32,max_position_embeddings=2048,tie_word_embeddings=False,**(dict(sliding_window=None) if kind=='mistral' else {}))
    c._attn_implementation='sdpa';m=cls(c).to(torch.bfloat16).eval();m.save_pretrained(folder,safe_serialization=True);return m

class Worker(unittest.TestCase):
    def test_answers(self):
        """The fast reader gives the same numbers as one plain forward pass per prompt."""
        rng=np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rows=[dict(ids=[rng.integers(0,1000,int(n)).tolist() for n in rng.integers(3,20,2)]) for _ in range(5)];labels=[SPEC['XYZ']['labels']]*3+[SPEC['123']['labels']]*2
        z,top=worker.read_answers(m,rows,labels,SPEC['letters'],0,4)
        for i,r in enumerate(rows):
            for l,x in enumerate(r['ids']):
                with torch.no_grad():w=m(input_ids=torch.tensor([x])).logits[0,-1].float()
                self.assertEqual(int(top[i,l]),int(w.argmax()));said=w[torch.tensor(SPEC['letters'])].amax(-1)
                want=torch.cat((w[torch.tensor(labels[i])],said[:3],said.max()[None],w.logsumexp(0)[None])).numpy();np.testing.assert_allclose(z[i,l],want,rtol=2e-3,atol=2e-3)

    def test_levels_and_put(self):
        g=torch.randn(4,256);self.assertEqual(worker.levels(torch.round(g).clamp(-2,1),128),4);self.assertGreater(worker.levels(g,128),4)
        with tempfile.TemporaryDirectory() as tmp:
            m=tiny(Path(tmp));q=tiny(Path(tmp)/'q')
            with torch.no_grad():
                for n,p in q.named_parameters():
                    if n.split('.')[-2] in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):p.copy_((p/p.abs().max()*2).round().clamp(-2,1)*.01)
            self.assertLessEqual(worker.put(m,dict(q.named_parameters())),4)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),q.parameters())))
            good={k:x.clone() for k,x in q.named_parameters()};name='model.layers.1.mlp.up_proj.weight';fresh=lambda:tiny(Path(tmp)/'m')
            self.assertLessEqual(worker.put(fresh(),good),4)
            with self.assertRaisesRegex(ValueError,'changed'):worker.put(fresh(),dict(good,**{'lm_head.weight':good['lm_head.weight']+1}))
            for bad in (float('nan'),float('inf')):
                x=good[name].clone();x[0,0]=bad
                with self.assertRaisesRegex(ValueError,'Non-finite'):worker.put(fresh(),dict(good,**{name:x}))
            with self.assertRaisesRegex(ValueError,'Not compressed'):worker.put(fresh(),dict(fresh().named_parameters()))

    def test_own(self):
        """A piece of a larger tensor is copied, a whole one is not."""
        x=torch.zeros(10,4);self.assertEqual(worker.own(x).data_ptr(),x.data_ptr())
        self.assertEqual(worker.own(x[2:3]).untyped_storage().nbytes(),16)

    @unittest.skipUnless(HERE and MACHINE,'needs the AutoRound environment on the 5090')
    def test_released_tool(self):
        """Tiny random models through the real tool with real prompts: at most four values per group, nothing else changed, each recipe is really the one we name, and the same data give the same weights."""
        from tokenizer import open_tokenizer
        docs=prepare.documents()
        for kind,recipe,want in (('qwen','default',('SignRoundConfig',200,.005)),('qwen','best',('SignRoundV2Config',1000,.002)),('mistral','best',('SignRoundV2Config',1000,.002))):
            with tempfile.TemporaryDirectory() as tmp:
                old=tiny(Path(tmp),kind);rows=[x for r in prepare.build(kind,open_tokenizer(kind),docs)[design.cal_name('pub'+kind,SEEDS[0],'WIDE')] for x in r['ids']][:64];got=[]
                for _ in range(2 if kind=='qwen' else 1):
                    q,used=worker.compress(Path(tmp),open_tokenizer(kind),rows,C['pad'][kind],'cpu',recipe)
                    m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most=worker.put(m,dict(q.named_parameters()));got.append({k:v.clone() for k,v in m.state_dict().items()})
                    self.assertLessEqual(most,4);self.assertGreater(most,1);self.assertEqual((used['algorithm'],used['iters'],used['lr'],used['batch'],used['samples'],used['seed']),(*want,8,64,42));self.assertEqual(used['padded'],max(map(len,rows))+1)
                    print(kind,recipe,used,most)
                if len(got)>1:self.assertTrue(all(torch.equal(a,got[1][k]) for k,a in got[0].items()))

    def test_survival(self):
        """An untouched model keeps everything, and the four changes are read from the right questions."""
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rng=np.random.default_rng(0);ask={v:[dict(ids=[rng.integers(0,1000,6).tolist() for _ in range(2)]) for _ in range(12)] for v in views()};old=dict(C);C['why_premises']=4
        try:
            meta=dict(pad=0);a=worker.changes(m,meta,ask);s=worker.survival(a,a)
            self.assertEqual(set(s),{'why|'+k for k in FACTORS});self.assertEqual(a['letters'].shape[0],12);self.assertEqual(a['content'].shape[0],4)
            for v in s.values():self.assertEqual(v.shape,(3,3));np.testing.assert_allclose(v[:,0]/v[:,1],1,rtol=1e-4)
        finally:C.clear();C.update(old)

if __name__=='__main__':unittest.main()
