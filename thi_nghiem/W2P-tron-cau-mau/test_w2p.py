"""CPU tests. The AutoRound tests need the prepared environment on the 5090 and are skipped elsewhere.
On a laptop, W2P_QWEN_TOKENIZER may name any folder with the Qwen3 vocabulary."""
import importlib.util,os,tempfile,unittest,zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design,prepare,report,tokenizer,worker
from common import sha,save,lines,load,records
from design import C,B,SEEDS,NEW,FOUR,FACTORS,BASIC,GROUPS,plan,group_runs,job,names,nli_views,four_views,truth,asked,fresh,opened,questions,shapes,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=(Path.home()/C['formats']['path']).is_file()
SPEC=dict(ABC=dict(labels=[65,66,67]),XYZ=dict(labels=[88,89,90]),YNM=dict(labels=[200,201,202]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(labels=[49,50,51])})
TOK=dict(ABCD=dict(lead=[],labels=[65,66,67,68]),WXYZ=dict(lead=[],labels=[87,88,89,90]),**{'1234':dict(lead=[],labels=[49,50,51,52])})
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

def answers(seed,stray,right,no_d,read,read_stray=None):
    rng=np.random.default_rng(seed);out={}
    for v in nli_views():out[v],out[v+'-top']=fake_nli(v,stray,right,rng)
    for v in four_views():out[v],out[v+'-top']=fake_four(v,stray if read_stray is None else read_stray,read,no_d,rng)
    return out

# stray answers, NLI right, lost D, reading right, stray answers on the reading questions (None: the same)
WORLD={'BF16':(0,.8,0,.85),(2,'K012'):(1.,.6,1.,.55),(2,'WIDE'):(0,.62,0,.55),(2,'MIXFIX'):(.9,.6,0,.66),(2,'MIX'):(0,.62,0,.68),(3,'K012'):(0,.75,0,.8),(3,'WIDE'):(0,.75,0,.8),(4,'K012'):(0,.79,0,.84),(4,'WIDE'):(0,.79,0,.84)}

def tables(keys=None,**change):
    """change: mixfix=(...), three=(...) and so on. three and four are the usual calibration at 3 and 4 bits."""
    w=dict(WORLD);w.update({dict(bf='BF16',usual=(2,'K012'),wide=(2,'WIDE'),mixfix=(2,'MIXFIX'),mix=(2,'MIX'),three=(3,'K012'),three_new=(3,'WIDE'),four=(4,'K012'),four_new=(4,'WIDE'))[k]:v for k,v in change.items()})
    t={'BF16':report.table(answers(1,*w['BF16']),SPEC,TOK)}
    for i,k in enumerate([(2,k,s) for k in ('K012','WIDE') for s in SEEDS]+list(plan() if keys is None else keys)):t[k]=report.table(answers(10+i,*w[k[:2]]),SPEC,TOK)
    return t

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();p=plan();self.assertEqual(len(p),18);self.assertEqual([g['name'] for g in GROUPS],['first','mix','three','three-cure','four-cure'])
        n=lambda **k:len(plan(dict(dict(mix=False,three=False,four=False),**k)));self.assertEqual([n(),n(mix=True),n(three=True),n(four=True),n(mix=True,three=True,four=True)],[6,10,9,11,18])
        self.assertEqual(p[:4],[(3,'K012',1009),(4,'K012',1009),(2,'MIXFIX',1009),(2,'MIX',1009)]);self.assertEqual(names()[0],BASIC);self.assertEqual(len(set(names())),19)
        for b,k in ((2,'MIXFIX'),(2,'MIX'),(3,'K012'),(3,'WIDE'),(4,'K012'),(4,'WIDE')):self.assertEqual([s for x,y,s in p if (x,y)==(b,k)] and sorted(s for x,y,s in p if (x,y)==(b,k)),list(SEEDS))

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
    def tokenizer(self):
        try:return tokenizer.open_tokenizer('qwen')
        except ValueError:pass
        p=os.environ.get('W2P_QWEN_TOKENIZER')
        if not p:self.skipTest('no tokenizer')
        t=tokenizer.open_tokenizer('qwen',p)
        t.chat_template="{% for m in messages %}{{'<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
        return t

    def test_writer(self):
        """The writer gives back the prompt files of W2H and W2N, byte for byte."""
        t=self.tokenizer();spec={k:dict(lead=[]) for k in FOUR}
        if MACHINE:self.assertEqual({k:v['lead'] for k,v in load(design.outside(B['tokens']))['qwen'].items() if k in FOUR},{k:[] for k in FOUR})
        with tempfile.TemporaryDirectory() as tmp:
            for keys,x in ((opened(),B['eval']),(fresh(),C['four'])):
                p=Path(tmp)/'x.jsonl';lines(p,[r for v in four_views() for r in prepare.ask(t,v,spec,keys)]);self.assertEqual(sha(p),x['sha256'])

    def test_mixed(self):
        """Both mixed sets hold the same questions in the same order. Only the symbols differ."""
        t=self.tokenizer();short=prepare.short(t);self.assertEqual(len(short),334);part=prepare.shares(short);used=[k for s in SEEDS for k in part[s]];self.assertEqual((len(used),len(set(used))),(324,324));self.assertFalse(set(used)&set(fresh()));self.assertFalse({k[0] for k in used}&{k[0] for k in fresh()})
        at=[{k[0] for k in part[s]} for s in SEEDS];self.assertEqual(len(set().union(*at)),sum(map(len,at)))      # no passage in two sets
        nli=[dict(id=str(i),ids=[[i,l,7] for l in (0,1)]) for i in range(384)]
        with patch.object(prepare,'outside',lambda x:x),patch.object(prepare,'records',lambda x:nli):a,b=(prepare.mixed(t,SEEDS[0],part[SEEDS[0]],k) for k in design.MIXED)
        self.assertEqual([r['id'] for r in a],[r['id'] for r in b]);self.assertEqual(len(a),384);self.assertEqual(sum(r['id'].startswith('read') for r in a),M['questions']);self.assertEqual(sorted(int(r['id'].split('-')[2]) for r in a if r['id'].startswith('nli')),list(range(3*M['premises'])))
        self.assertLessEqual(max(len(x) for r in a for x in r['ids']),M['longest']);place=Counter();kinds=Counter();first=[r['id'].startswith('read') for r in a];self.assertTrue(20<=sum(first[:96])<=34 and 20<=sum(first[-96:])<=34)      # the two tasks are spread evenly
        for x,y in zip(a,b):
            if x['id'].startswith('nli'):self.assertEqual(x,y);continue
            q=questions()[part[SEEDS[0]][int(x['id'].split('-')[2])]]
            for l in (0,1):
                u,v=(t.decode(z['ids'][l]) for z in (x,y));body=lambda s:s.split('\n');su,sv=body(u),body(v);options=[w[3:] for w in su if w[:3] in ('A. ','B. ','C. ','D. ')][-4:];self.assertEqual(len(su),len(sv))
                said=v.split(' only, ')[-1].split('.')[0].replace(' or ',', ').split(', ');self.assertEqual(len(set(said)),4);self.assertIn(' only, A, B, C or D.',u);place[options.index(q['pair'][l]['options'][q['right']])]+=1
                self.assertTrue(any(all(s in k['symbols'] for s in said) for k in M['wide'].values()));kinds[next(n for n,k in M['wide'].items() if all(s in k['symbols'] for s in said))]+=1
                for s,o in zip(said,options):self.assertIn(f'{s}. {o}',sv)
                self.assertEqual([w for w in su if w[:3] not in ('A. ','B. ','C. ','D. ')][:-3],[w for w in sv if w.split('. ')[0] not in said][:-3])
        self.assertEqual(set(place.values()),{54});self.assertEqual(set(kinds),set(M['wide']))
        for k in M['wide'].values():self.assertFalse(set(k['symbols'])&set('XYZxyz0123'))

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_real_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=prepare.prepare(Path(tmp));self.assertEqual(set(r),set(prepare.files()));self.assertEqual(prepare.prepare(Path(tmp)),r);self.assertEqual(set(worker.four_questions()),set(four_views()));self.assertEqual(set(worker.nli_questions()),set(nli_views()))
            for _,k,s in plan():self.assertEqual(len(worker.calibration(Path(tmp),k,s)),768)
            t=tokenizer.open_tokenizer('qwen');said=lambda k:Counter(t.decode(x).split(' only, ')[-1].split('.')[0] for s in SEEDS for x in worker.calibration(Path(tmp),k,s))
            self.assertEqual(said('MIXFIX'),{'A, B or C':3*6*M['premises'],'A, B, C or D':3*2*M['questions']});a=said('MIX');self.assertGreater(len(a),1000);self.assertEqual(Counter(len(v.replace(' or ',', ').split(', ')) for v in a.elements()),{3:3*6*M['premises'],4:3*2*M['questions']})
            p=Path(tmp)/'inputs/cal/qwen-MIX-1009.jsonl';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed'):prepare.prepare(Path(tmp))
            with self.assertRaisesRegex(ValueError,'Changed'):worker.calibration(Path(tmp),'MIX',1009)

class Rules(unittest.TestCase):
    def test_counts(self):
        """The numbers of one table, checked on answers that are known."""
        x=answers(3,0,1.,0,1.);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['free'],r['forced'],r['invalid'],r['wrong']),(100,100,0,0));self.assertAlmostEqual(r['chosen4'],25,delta=.1)
        x=answers(3,1.,.7,1.,1.);r=report.four(x,'ABCD',SPEC,TOK);self.assertEqual((r['chosen4'],r['right4'],r['right_abc']),(0,0,100));t=report.table(x,SPEC,TOK);self.assertEqual((t['new']['invalid'],t['YNM']['invalid'],t['other']['invalid'],t['ABC']['invalid']),(100,100,100,0));self.assertAlmostEqual(t['nli']['free'],t['ABC']['free']/3)

    def test_bits(self):
        t=tables(plan(dict(mix=True,three=False,four=False)));a,b=report.bits(t,3),report.bits(t,4);self.assertEqual((a['verdict'],a['sets'],b['verdict'],b['sets']),('NOT_SEEN',3,'CLEAN_ONE_SET',1));self.assertFalse(report.flag(t,'three') or report.flag(t,'four'))
        t=tables(three=(.3,.75,0,.8));a=report.bits(t,3);self.assertTrue(report.flag(t,'three'));self.assertEqual((a['verdict'],a['where'],a['cured']),('SEEN',['new','YNM','other'],dict(new=True,YNM=True,other=True)))
        t=tables(three=(0,.75,.9,.8));a=report.bits(t,3);self.assertEqual((a['verdict'],a['where'],a['cured']),('SEEN',['D'],dict(D=True)))
        t=tables(three=(0,.75,.9,.8),three_new=(0,.75,.9,.8));self.assertEqual(report.bits(t,3)['cured'],dict(D=False))
        t=tables(three=(.05,.75,0,.8));self.assertEqual(report.bits(t,3)['verdict'],'A_LITTLE');t=tables(plan(dict(mix=False,three=False,four=False)),three=(.3,.75,0,.8));self.assertEqual(report.bits(t,3)['verdict'],'UNFINISHED')

    def test_mixed(self):
        d=lambda **k:(report.rule1(t:=tables(**k)),report.rule2(t))
        a,b=d();self.assertEqual((a['verdict'],b['verdict']),('STILL_FAULTY','ALL_HOLD'));self.assertGreater(b['reading_gain']['value'],8)
        self.assertEqual(d(mixfix=(0,.62,0,.68))[0]['verdict'],'NO_FAULT');a=d(mixfix=(.9,.6,0,.66,0))[0];self.assertEqual((a['verdict'],a['where']),('ONE_PLACE',['new']));self.assertEqual(d(mixfix=(.05,.6,0,.66))[0]['verdict'],'UNCLEAR')
        v=lambda **k:[n for n,x in d(**k)[1]['parts'].items() if not x]
        self.assertEqual(v(mix=(.1,.76,0,.8)),['clean_symbols']);self.assertEqual(v(mix=(0,.62,.9,.72)),['d_in_place','reads_better']);self.assertEqual(v(mix=(0,.62,0,.56)),['reads_better']);self.assertEqual(v(mix=(0,.52,0,.68)),['nli_kept'])

    def test_conditions(self):
        first=group_runs(GROUPS[0]);go=lambda **k:report.go_on(tables(first,**k))
        self.assertEqual(go(),dict(fault_stays=True,reads_better=True));self.assertEqual(go(mixfix=(0,.6,0,.66)),dict(fault_stays=False,reads_better=True));self.assertEqual(go(mix=(0,.62,0,.52)),dict(fault_stays=True,reads_better=False))
        t=tables(first);self.assertTrue(report.flag(t,'mix'));self.assertEqual((report.rule1(t)['verdict'],report.rule2(t)['verdict']),('ONE_SET','ONE_SET'));self.assertTrue(report.flag(tables(first,four=(.3,.8,0,.8)),'four'))

    def test_interval(self):
        x=report.spread([1,2,3]);self.assertAlmostEqual(x['ci'][0],2-4.302653/3**.5,places=3);self.assertAlmostEqual(x['value'],2)

class Whole(unittest.TestCase):
    def test_run_and_replay(self):
        """The real main loop with made-up jobs: every condition switches exactly its own runs, nothing starts twice, and the archive replays."""
        import replay,run
        worlds=[({},dict(mix=True,three=False,four=False)),({(2,'MIX'):(0,.62,0,.5),(3,'K012'):(.4,.75,0,.8)},dict(mix=False,three=True,four=False)),({(4,'K012'):(0,.79,.9,.84)},dict(mix=True,three=False,four=True))]
        for change,want in worlds:
            w={**WORLD,**change}
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'work';i=folder/'inputs';save(i/'formats.json',{'qwen':SPEC});save(i/'four-formats.json',{'qwen':TOK});inputs={n:sha(i/n) for n in ('formats.json','four-formats.json')};save(i/'receipt.json',inputs);began=[]
                why={'why|'+k:np.ones((37,3),np.float32) for k in FACTORS}
                def job_done(cmd,**_):
                    n=cmd[-1];began.append(n);bf=n==BASIC;k='BF16' if bf else next(k for k in plan() if job(*k)==n)[:2];x=answers(20+names().index(n),*w[k])
                    if not bf:x.update(why)
                    write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=load(folder/'lock.json')['id'],job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(bits=k[0],quant_s=1.,levels=4))))
                def before(n):return {**answers(5+design.SEEDS.index(int(n.split('-')[1])),*w[2,n.split('-')[3].split('@')[0]]),**why}
                with patch.dict(C,formats=dict(C['formats'],sha256=inputs['formats.json'])),patch.dict(B,tokens=dict(B['tokens'],sha256=inputs['four-formats.json'])),patch.multiple(run,WORK=folder,validate=quiet,check_weights=quiet,env=lambda:{},prepare=lambda f:inputs,log=quiet),patch.multiple(report,log=quiet,old_answers=before),patch.object(run.subprocess,'run',job_done),patch('sys.argv',['run.py','run']):
                    run.main();run.main();self.assertEqual(began,names(want));self.assertEqual(load(folder/'state.json')['stage'],'complete run')
                    d=load(folder/'tables/decision.json');self.assertEqual(d['flags'],want);self.assertEqual(d['mixed_shuffled']['verdict'],'ALL_HOLD' if want['mix'] else 'ONE_SET');self.assertEqual((d['bits3']['verdict'],d['bits4']['verdict']),('SEEN' if want['three'] else 'NOT_SEEN','SEEN' if want['four'] else 'CLEAN_ONE_SET'))
                    with zipfile.ZipFile(folder/run.ZIP) as z:self.assertEqual(sum(x.endswith('.npz') for x in z.namelist()),len(names(want)))
                    first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
                    with patch.multiple(replay,validate=quiet,log=quiet,META=()),patch.object(run,'META',()):run.export(folder);r=replay.replay(folder/run.ZIP,Path(tmp)/'again')
                    self.assertEqual(r['flags'],d['flags']);save(i/'receipt.json',dict(inputs,x='1'))
                    with self.assertRaisesRegex(ValueError,'Stale'):report.report(folder)

def tiny(folder,layers=2):
    """A random two-layer model with the real vocabulary size, saved like a real one."""
    from transformers import Qwen3Config,Qwen3ForCausalLM
    torch.manual_seed(0);c=Qwen3Config(vocab_size=151936,hidden_size=128,intermediate_size=256,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=32,max_position_embeddings=2048,tie_word_embeddings=False)
    c._attn_implementation='sdpa';m=Qwen3ForCausalLM(c).to(torch.bfloat16).eval();m.save_pretrained(folder,safe_serialization=True);return m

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

    def test_levels_and_put(self):
        g=torch.randn(4,256);self.assertEqual(worker.levels(torch.round(g).clamp(-2,1),128),4);self.assertGreater(worker.levels(g,128),4)
        def small(folder,bits):
            q=tiny(folder);h=2**(bits-1)
            with torch.no_grad():
                for n,p in q.named_parameters():
                    if n.split('.')[-2] in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):p.copy_((p/p.abs().max()*h).round().clamp(-h,h-1)*.01)
            return q
        with tempfile.TemporaryDirectory() as tmp:
            for bits in (2,3,4):
                m=tiny(Path(tmp));q=small(Path(tmp)/'q',bits);most=worker.put(m,dict(q.named_parameters()),bits);self.assertTrue(2**(bits-1)<most<=2**bits);self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),q.parameters())))
            q=small(Path(tmp)/'q',2);good={k:x.clone() for k,x in q.named_parameters()};name='model.layers.1.mlp.up_proj.weight';new=lambda:tiny(Path(tmp)/'m')
            with self.assertRaisesRegex(ValueError,'values in one group'):worker.put(new(),good,4)      # 2-bit weights in a 4-bit run
            with self.assertRaisesRegex(ValueError,'values in one group'):worker.put(new(),{k:x.clone() for k,x in small(Path(tmp)/'q',4).named_parameters()},2)
            with self.assertRaisesRegex(ValueError,'changed'):worker.put(new(),dict(good,**{'lm_head.weight':good['lm_head.weight']+1}),2)
            x=good[name].clone();x[0,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'Non-finite'):worker.put(new(),dict(good,**{name:x}),2)
            with self.assertRaisesRegex(ValueError,'Not compressed'):worker.put(new(),dict(new().named_parameters()),2)
        x=torch.zeros(10,4);self.assertEqual(worker.own(x).data_ptr(),x.data_ptr());self.assertEqual(worker.own(x[2:3]).untyped_storage().nbytes(),16)

    @unittest.skipUnless(HERE and MACHINE,'needs the AutoRound environment on the 5090')
    def test_released_tool(self):
        """A tiny random model through the real tool at 2, 3 and 4 bits: the right number of values per group, nothing else changed, and really the recommended recipe."""
        with tempfile.TemporaryDirectory() as tmp:
            old=tiny(Path(tmp));rng=np.random.default_rng(0);rows=[rng.integers(0,1000,int(n)).tolist() for n in rng.integers(40,60,64)]
            for bits in (2,3,4):
                q,used=worker.compress(Path(tmp),tokenizer.open_tokenizer('qwen'),rows,C['pad'],'cpu',bits);m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most=worker.put(m,dict(q.named_parameters()),bits)
                self.assertTrue(2**(bits-1)<most<=2**bits);self.assertEqual((used['bits'],used['algorithm'],used['iters'],used['lr'],used['batch'],used['samples'],used['seed']),(bits,'SignRoundV2Config',1000,C['tool']['lr'][str(bits)],8,64,42));print(bits,used,most)

    def test_survival(self):
        """An untouched model keeps everything."""
        with tempfile.TemporaryDirectory() as tmp:m=tiny(Path(tmp)).float()
        rng=np.random.default_rng(0);ask={v:[dict(ids=[rng.integers(0,1000,6).tolist() for _ in range(2)]) for _ in range(12)] for v in nli_views()}
        with patch.dict(C,why_premises=4):
            a=worker.changes(m,dict(pad=0),ask);s=worker.survival(a,a);self.assertEqual(set(s),{'why|'+k for k in FACTORS})
            for v in s.values():self.assertEqual(v.shape,(3,3));np.testing.assert_allclose(v[:,0]/v[:,1],1,rtol=1e-4)

if __name__=='__main__':unittest.main()
