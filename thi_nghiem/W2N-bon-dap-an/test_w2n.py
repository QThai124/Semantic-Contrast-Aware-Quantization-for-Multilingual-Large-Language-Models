"""CPU tests. The AutoRound tests need the prepared environment on the 5090 and are skipped elsewhere.
On a laptop, W2N_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
import importlib.util,os,tempfile,unittest,zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design,prepare,report,tokenizer,worker
from common import sha,save,digest,encode,lines,load,records
from design import C,B,CODES,MODELS,SEEDS,KINDS,NEW,FOUR,FACTORS,plan,runs,first_stage,after_stop,job,names,nli_views,four_views,rows_of,truth,asked,fresh,opened,shapes,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=(Path.home()/C['formats']['path']).is_file()
SPEC=dict(ABC=dict(labels=[65,66,67]),XYZ=dict(labels=[88,89,90]),YNM=dict(labels=[200,201,202]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(labels=[49,50,51])})
TOK=dict(ABCD=dict(lead=[],labels=[65,66,67,68]),WXYZ=dict(lead=[],labels=[87,88,89,90]),**{'1234':dict(lead=[],labels=[49,50,51,52])})
K,W=KINDS
quiet=lambda *_:None

def pairs_of_languages(p,n,rng):return np.repeat(rng.random(n)<p,2).reshape(n,2)

def fake_nli(view,wrong,right,rng):
    y=truth(view);n=len(y);_,k,code=view.split('-');lab=np.array(SPEC[k]['labels']);at=report.spots(code);z=np.zeros((n,2,8),np.float32)
    pick=np.where(pairs_of_languages(right,n,rng),y[:,None],(y[:,None]+1)%3);np.put_along_axis(z,pick[...,None],1.,-1);top=lab[at][pick].astype(np.int32)
    if k in NEW:bad=rng.random((n,2))<wrong;top[bad]=np.array([65,66,67])[at[pick]][bad]
    return z,top

def fake_four(view,wrong,right,no_d,rng):
    """no_d: the share of the D answers that become A, B or C."""
    _,k,p=view.split('-');p=int(p);n=len(asked(view,len(fresh())));lab=np.array(TOK[k]['labels']);z=np.zeros((n,2,10),np.float32)
    pick=np.where(pairs_of_languages(right,n,rng),p,(p+rng.integers(1,4,(n,1)))%4)
    if k=='ABCD':gone=(pick==3)&(rng.random((n,2))<no_d);pick=np.where(gone,rng.integers(0,3,(n,2)),pick)
    np.put_along_axis(z,pick[...,None],1.,-1);top=lab[pick].astype(np.int32)
    if k!='ABCD':bad=rng.random((n,2))<wrong;top[bad]=np.array([65,66,67,65])[pick][bad]
    return z,top

def answers(seed,wrong,right,no_d=0,right4=None):
    rng=np.random.default_rng(seed);out={}
    for v in nli_views():out[v],out[v+'-top']=fake_nli(v,wrong,right,rng)
    for v in four_views():out[v],out[v+'-top']=fake_four(v,wrong,right if right4 is None else right4,no_d,rng)
    return out

BASIC={K:(1.,.6,.95,.6),W:(0,.62,0,.6)}      # wrong letters, right, lost D, right on four options

def tables(bf=(0,.8),only=None,**change):
    t={f:report.table(answers(1,*bf),SPEC,TOK) for f in MODELS};w=dict(BASIC,**{dict(old=K,new=W)[k]:v for k,v in change.items()})
    for i,(f,s,k) in enumerate(only or plan()):t[f,s,k]=report.table(answers(10+i,*w[k]),SPEC,TOK)
    return t

def decide(**k):return report.analyze(tables(**k),{})

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();q,m=MODELS;p=plan();self.assertEqual(len(p),12);self.assertEqual(first_stage(),[(q,1009,K),(q,1009,W)])
        self.assertEqual(p[:6],[(q,s,k) for s in SEEDS for k in KINDS]);self.assertEqual(after_stop(),p[2:6]);self.assertEqual(runs(False),p[:2]+p[6:]);self.assertEqual(runs(True),p)
        self.assertEqual(names()[:3],['bf16-pubqwen','bf16-pubmistral','pubqwen-1009-AutoRound-K012@best']);self.assertEqual(len(names(False)),10)
        self.assertEqual({design.cal_key(*k) for k in p},set(C['calibration']));self.assertEqual(sum(design.old_answers(n) is not None for n in names()),10)

    def test_questions(self):
        """The asked questions are not those of W2H, every one is asked twice, and every symbol is right equally often."""
        a,b=set(fresh()),set(opened());self.assertEqual((len(a),len(b),len(a&b)),(531,357,0));self.assertFalse({k[0] for k in a}&{k[0] for k in b})
        n=Counter();at=Counter()
        for p in range(4):
            for i in asked(f'bele-ABCD-{p}',531):n[i]+=1;at[p]+=1
        self.assertEqual(set(n.values()),{2});self.assertEqual(len(n),531);self.assertLessEqual(max(at.values())-min(at.values()),1)
        for r in range(4):
            for p in range(4):self.assertEqual(prepare.turn(r,p)[p],r);self.assertEqual(sorted(prepare.turn(r,p)),[0,1,2,3])

    def test_symbols(self):
        """K012 never offers D. The calibration questions have three options in both sets, so what differs is the symbols, not the number of options."""
        self.assertEqual(B['formats']['ABCD']['symbols'],list('ABCD'));self.assertEqual(FOUR,('ABCD','WXYZ','1234'));self.assertEqual({k.split('-')[1] for k in C['calibration']},{'K012','WIDE'})

class Inputs(unittest.TestCase):
    def tokenizers(self):
        out={}
        for f in ('qwen','mistral'):
            try:out[f]=tokenizer.open_tokenizer(f)
            except ValueError:pass
        p=os.environ.get('W2N_QWEN_TOKENIZER')
        if 'qwen' not in out and p:
            t=out['qwen']=tokenizer.open_tokenizer('qwen',p)
            t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
        return out

    def test_writer(self):
        """The writer gives back W2H's own prompt file, byte for byte."""
        tt=self.tokenizers()
        if not tt:self.skipTest('no tokenizer')
        for f,t in tt.items():
            if not MACHINE and f=='mistral':continue
            lead=dict(qwen=dict(ABCD=[],WXYZ=[]),mistral={})[f] if not MACHINE else None
            spec=load(design.outside(B['tokens']))[f] if MACHINE else {k:dict(lead=[]) for k in FOUR}
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'x.jsonl';lines(p,[r for v in four_views() for r in prepare.ask(t,v,spec,opened())]);self.assertEqual(sha(p),B['eval'][f]['sha256'])
            rows=[r for v in four_views() for r in prepare.ask(t,v,spec,fresh())];self.assertEqual(len(rows),3*2*531);u=t.decode(rows[0]['ids'][0]);self.assertIn('\nA. ',u);self.assertIn('\nD. ',u);self.assertIn('Answer with one letter only, A, B, C or D.',u)

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_real_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=prepare.prepare(Path(tmp));self.assertEqual(set(r),set(prepare.files()));self.assertEqual(prepare.prepare(Path(tmp)),r)
            for f in MODELS:
                q=worker.four_questions(Path(tmp),f);self.assertEqual(set(q),set(four_views()));self.assertEqual({v:len(x) for v,x in q.items()},{v:shapes()[v][0] for v in q});self.assertEqual(set(worker.nli_questions(f)),set(nli_views()))
            for key in plan():
                x=worker.calibration(*key);self.assertEqual(len(x),768)
            from tokenizer import open_tokenizer
            for f in ('qwen','mistral'):      # what the calibration questions offer
                t=open_tokenizer(f);said=lambda k:Counter(t.decode(x).split(' only, ')[-1].split('.')[0] for s in SEEDS for x in worker.calibration('pub'+f,s,k))
                self.assertEqual(set(said(K)),{'A, B or C'});a=said(W);self.assertGreater(len(a),1000);self.assertTrue(all(len(v.replace(' or ',', ').split(', '))==3 for v in a))
            p=Path(tmp)/'inputs/four-qwen.jsonl';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed'):prepare.prepare(Path(tmp))
            with self.assertRaisesRegex(ValueError,'Changed'):worker.four_questions(Path(tmp),'pubqwen')

class Rules(unittest.TestCase):
    def test_counts(self):
        """The numbers of one table, checked by hand on answers that are known."""
        x=answers(3,0,1.);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['free'],r['forced'],r['invalid'],r['wrong']),(100,100,0,0));self.assertAlmostEqual(r['chosen4'],25,delta=.1);self.assertEqual((r['right4'],r['right_abc']),(100,100))
        x=answers(3,0,1.,no_d=1.);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['chosen4'],r['right4'],r['right_abc']),(0,0,100));self.assertAlmostEqual(r['free'],75,delta=.2)
        x=answers(3,1.,.7);r=report.four(x,'WXYZ',SPEC,TOK);self.assertEqual((r['invalid'],r['wrong'],r['free']),(100,100,0));self.assertGreater(r['forced'],60);t=report.table(x,SPEC,TOK);self.assertEqual((t['new']['invalid'],t['other']['invalid'],t['ABC']['invalid']),(100,100,0))

    def test_fourth(self):
        d=decide();self.assertEqual(d['overall'],'BOTH')
        for f in MODELS:self.assertEqual((d['fourth'][f]['verdict'],d['other'][f]['verdict'],d['nli'][f]['verdict'],d['fourth'][f]['accuracy']['verdict']),('LOST_AND_KEPT','FAULT_CURED','FAULT_CURED','BETTER'))
        v=lambda **k:decide(**k)['fourth'][MODELS[0]]
        self.assertEqual(v(old=(1.,.6,0,.6))['verdict'],'NOT_LOST');self.assertEqual(v(old=(1.,.6,.5,.6))['fault'] in ('UNCLEAR','NOT_LOST','LOST'),True)
        x=v(new=(0,.62,.95,.6));self.assertEqual((x['verdict'],x['parts']),('LOST_NOT_KEPT',dict(chosen_again=False,right_again=False,no_harm=True)))
        x=v(new=(0,.62,0,.3));self.assertEqual((x['verdict'],x['parts']['no_harm'],x['accuracy']['verdict']),('LOST_NOT_KEPT',False,'WORSE'));self.assertEqual(v(bf=(0,.2))['verdict'],'UNREADABLE')
        self.assertEqual(decide(new=(0,.62,.95,.6))['overall'],'NO')

    def test_symbols_rules(self):
        d=decide(new=(.1,.62,0,.6));self.assertEqual([d[k][MODELS[0]]['verdict'] for k in ('other','nli')],['FAULT_NOT_CURED']*2);self.assertEqual(d['fourth'][MODELS[0]]['verdict'],'LOST_AND_KEPT')
        d=decide(old=(0,.6,.95,.6));self.assertEqual([d[k][MODELS[0]]['verdict'] for k in ('other','nli')],['NO_FAULT']*2)
        d=decide(bf=(0,.3),new=(0,.3,0,.3));self.assertEqual(d['nli'][MODELS[1]]['verdict'],'FAULT_CURED')      # accuracy below the gate is not judged

    def test_one_set(self):
        """After a stop Qwen has one set: numbers, no verdict. Mistral is judged as usual."""
        d=decide(only=runs(False));q,m=MODELS;self.assertEqual([d[k][q]['verdict'] for k in ('fourth','other','nli')],['ONE_SET']*3);self.assertEqual(d['fourth'][m]['verdict'],'LOST_AND_KEPT');self.assertEqual(d['overall'],'ONE');self.assertNotIn('ci',d['fourth'][q]['right4_gain'])

    def test_stop(self):
        bad=lambda **k:[n for n,v in report.stop_rule(tables(only=first_stage(),**k))['parts'].items() if not v]
        self.assertEqual(bad(),[]);self.assertEqual(bad(old=(1.,.6,0,.6)),['lost','right_again']);self.assertEqual(bad(new=(0,.62,.95,.6)),['right_again']);self.assertEqual(bad(new=(0,.62,0,.35)),['no_harm'])

    def test_interval(self):
        x=report.spread([1,2,3]);self.assertAlmostEqual(x['ci'][0],2-4.302653/3**.5,places=3);self.assertAlmostEqual(x['value'],2)

class Whole(unittest.TestCase):
    def test_run_stops_and_replays(self):
        """The real main loop with made-up jobs: Qwen ends after one set when D is not lost, everything runs when it is, nothing starts twice, and the archive replays."""
        import replay,run
        for lost,go in ((0,False),(.95,True)):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'work';i=folder/'inputs';save(i/'formats.json',{'qwen':SPEC,'mistral':SPEC});save(i/'four-formats.json',{'qwen':TOK,'mistral':TOK});inputs={n:sha(i/n) for n in ('formats.json','four-formats.json')};save(i/'receipt.json',inputs);began=[]
                def job_done(cmd,**_):
                    n=cmd[-1];bf=n.startswith('bf16');began.append(n);x=answers(1 if bf else 20+len(began),*((0,.8) if bf else (1.,.6,lost,.6) if 'K012' in n else BASIC[W]))
                    if not bf:x.update({'why|'+k:np.ones((37,3),np.float32) for k in FACTORS})
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=load(folder/'lock.json')['id'],job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,lr=None,minmax_lr=.002))))
                with patch.dict(C,formats=dict(C['formats'],sha256=inputs['formats.json'])),patch.dict(B,tokens=dict(B['tokens'],sha256=inputs['four-formats.json'])),patch.multiple(run,WORK=folder,validate=quiet,check_weights=quiet,env=lambda:{},prepare=lambda f:inputs,log=quiet),patch.object(report,'log',quiet),patch.object(run.subprocess,'run',job_done),patch('sys.argv',['run.py','run']):
                    run.main();run.main();self.assertEqual(began,names(go));self.assertEqual(load(folder/'state.json')['stage'],'complete run')
                    with zipfile.ZipFile(folder/run.ZIP) as z:self.assertEqual(sum(x.endswith('.npz') for x in z.namelist()),len(names(go)))
                    d=load(folder/'tables/decision.json');self.assertEqual(d['fourth'][MODELS[0]]['verdict'],'LOST_AND_KEPT' if go else 'ONE_SET');first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
                    with patch.multiple(replay,validate=quiet,log=quiet),patch.object(replay,'META',()),patch.object(run,'META',()):run.export(folder);r=replay.replay(folder/run.ZIP,Path(tmp)/'again')
                    self.assertEqual(r['overall'],d['overall']);save(i/'receipt.json',dict(inputs,x='1'))
                    with self.assertRaisesRegex(ValueError,'Stale'):report.report(folder)

def tiny(folder,kind='qwen',layers=2):
    """A random two-layer model with the real vocabulary size, saved like a real one."""
    from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
    size=dict(qwen=151936,mistral=32768)[kind];cfg,cls=dict(qwen=(Qwen3Config,Qwen3ForCausalLM),mistral=(MistralConfig,MistralForCausalLM))[kind]
    torch.manual_seed(0);c=cfg(vocab_size=size,hidden_size=128,intermediate_size=256,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=32,max_position_embeddings=2048,tie_word_embeddings=False,**(dict(sliding_window=None) if kind=='mistral' else {}))
    c._attn_implementation='sdpa';m=cls(c).to(torch.bfloat16).eval();m.save_pretrained(folder,safe_serialization=True);return m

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

    def test_order(self):
        """NLI scores are stored in E,N,C order, four-option scores in the order of the symbols."""
        rng=np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        ids=[rng.integers(0,1000,9).tolist() for _ in range(2)];meta=dict(pad=0,spec=SPEC,four=TOK);a=worker.answers(m,meta,{'nli-ABC-012':[dict(ids=ids)],'nli-ABC-120':[dict(ids=ids)]},SPEC);b=worker.answers(m,meta,{'bele-ABCD-2':[dict(ids=ids)]},TOK)
        np.testing.assert_allclose(a['nli-ABC-120'][0,0,:3],a['nli-ABC-012'][0,0,[2,0,1]],rtol=1e-3);np.testing.assert_allclose(b['bele-ABCD-2'][0,0,:3],a['nli-ABC-012'][0,0,:3],rtol=1e-3);self.assertEqual(b['bele-ABCD-2'].shape,(1,2,10))

    def test_compare(self):
        old={'nli-ABC-012':np.zeros((4,2,8),np.float32),'nli-ABC-012-top':np.zeros((4,2),np.int32)};new={k:v.copy() for k,v in old.items()};new['nli-ABC-012-top'][0,0]=1
        with patch.object(worker,'old_answers',lambda n:old),patch.object(worker,'log',quiet):self.assertEqual(worker.compare('x',old),dict(exact=True,agreement=1.));self.assertEqual(worker.compare('x',new),dict(exact=False,agreement=.875))
        with patch.object(worker,'old_answers',lambda n:None):self.assertEqual(worker.compare('x',new),{})

    def test_levels_and_put(self):
        g=torch.randn(4,256);self.assertEqual(worker.levels(torch.round(g).clamp(-2,1),128),4);self.assertGreater(worker.levels(g,128),4)
        with tempfile.TemporaryDirectory() as tmp:
            m=tiny(Path(tmp));q=tiny(Path(tmp)/'q')
            with torch.no_grad():
                for n,p in q.named_parameters():
                    if n.split('.')[-2] in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):p.copy_((p/p.abs().max()*2).round().clamp(-2,1)*.01)
            self.assertLessEqual(worker.put(m,dict(q.named_parameters())),4);self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),q.parameters())))
            good={k:x.clone() for k,x in q.named_parameters()};name='model.layers.1.mlp.up_proj.weight';new=lambda:tiny(Path(tmp)/'m')
            with self.assertRaisesRegex(ValueError,'changed'):worker.put(new(),dict(good,**{'lm_head.weight':good['lm_head.weight']+1}))
            x=good[name].clone();x[0,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'Non-finite'):worker.put(new(),dict(good,**{name:x}))
            with self.assertRaisesRegex(ValueError,'Not compressed'):worker.put(new(),dict(new().named_parameters()))
        x=torch.zeros(10,4);self.assertEqual(worker.own(x).data_ptr(),x.data_ptr());self.assertEqual(worker.own(x[2:3]).untyped_storage().nbytes(),16)

    @unittest.skipUnless(HERE and MACHINE,'needs the AutoRound environment on the 5090')
    def test_released_tool(self):
        """Tiny random models through the real tool with real prompts: at most four values per group, nothing else changed, really the recommended recipe, and the same data give the same weights."""
        from tokenizer import open_tokenizer
        for kind in ('qwen','mistral'):
            with tempfile.TemporaryDirectory() as tmp:
                old=tiny(Path(tmp),kind);rows=worker.calibration('pub'+kind,SEEDS[0],W)[:64];got=[]
                for _ in range(2 if kind=='qwen' else 1):
                    q,used=worker.compress(Path(tmp),open_tokenizer(kind),rows,C['pad'][kind],'cpu')
                    m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most=worker.put(m,dict(q.named_parameters()));got.append({k:v.clone() for k,v in m.state_dict().items()})
                    self.assertLessEqual(most,4);self.assertGreater(most,1);self.assertEqual((used['algorithm'],used['iters'],used['lr'],used['batch'],used['samples'],used['seed']),('SignRoundV2Config',1000,.002,8,64,42));print(kind,used,most)
                if len(got)>1:self.assertTrue(all(torch.equal(a,got[1][k]) for k,a in got[0].items()))

    def test_survival(self):
        """An untouched model keeps everything."""
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rng=np.random.default_rng(0);ask={v:[dict(ids=[rng.integers(0,1000,6).tolist() for _ in range(2)]) for _ in range(12)] for v in nli_views()}
        with patch.dict(C,why_premises=4):
            a=worker.changes(m,dict(pad=0),ask);s=worker.survival(a,a);self.assertEqual(set(s),{'why|'+k for k in FACTORS})
            for v in s.values():self.assertEqual(v.shape,(3,3));np.testing.assert_allclose(v[:,0]/v[:,1],1,rtol=1e-4)

if __name__=='__main__':unittest.main()
