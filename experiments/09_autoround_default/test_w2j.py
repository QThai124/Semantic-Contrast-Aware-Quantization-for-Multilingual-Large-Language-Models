"""CPU tests. The AutoRound tests need the prepared environment on the 5090 and are skipped elsewhere."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
import design,report,worker
from common import sha,save,digest,encode,load
from design import C,CODES,MODELS,SEEDS,KINDS,NEW,FACTORS,plan,job,names,views,rows_of,truth,sizes,write_npz

HERE=importlib.util.find_spec('auto_round') is not None
MACHINE=(Path.home()/C['formats']['path']).is_file()
SPEC=dict(ABC=dict(labels=[65,66,67]),XYZ=dict(labels=[88,89,90]),YNM=dict(labels=[200,201,202]),letters=[[65+i,165+i] for i in range(23)],**{'123':dict(labels=[49,50,51])})

def fake(view,p_wrong,p_right,rng,ref=False):
    """Answers with a chosen share of wrong letters (at the place BF16 picks) and of right answers. The rest picks a wrong offered symbol."""
    y=truth(view);n=len(y);_,k,code=view.split('-');lab=np.array(SPEC[k]['labels']);at=report.spots(code)
    z=np.zeros((n,2,8),np.float32);right=np.repeat(rng.random(n)<p_right,2).reshape(n,2)
    pick=np.where(right,y[:,None],(y[:,None]+1)%3)
    np.put_along_axis(z,pick[...,None],1.,-1);top=lab[at][pick].astype(np.int32)
    if k in NEW:
        bad=rng.random((n,2))<p_wrong;top[bad]=np.array([65,66,67])[at[pick]][bad]
    return z,top

def answers(seed,p_wrong,p_right,p_abc=None):
    rng=np.random.default_rng(seed);out={}
    for v in views():out[v],out[v+'-top']=fake(v,p_wrong,p_right if 'ABC' not in v or p_abc is None else p_abc,rng)
    return out

def tables(wrong,free,abc,bf=.8):
    """A made-up run set: wrong/free/abc give one number per calibration."""
    t={}
    for f in MODELS:
        ref=answers(1,0,bf);t[f]=report.table(ref,SPEC,ref)
        for i,(g,s,k) in enumerate(plan()):
            if g==f:t[g,s,k]=report.table(answers(10+i,wrong[k],free[k],abc[k]),SPEC,ref)
    return t

class Plan(unittest.TestCase):
    def test_plan(self):
        design.validate();p=plan()
        self.assertEqual(len(p),18);self.assertEqual(len(set(p)),18)
        self.assertEqual({k for _,_,k in p[:12]},{'CYC','MULTI'});self.assertEqual({k for _,_,k in p[12:]},{'K012'})
        for i in range(0,18,2):self.assertEqual([f for f,_,_ in p[i:i+2]],list(MODELS))
        self.assertEqual(len(views()),19);self.assertEqual(names()[:2],['bf16-pubqwen','bf16-pubmistral'])

    @unittest.skipUnless(MACHINE,'needs the 5090')
    def test_inputs(self):
        """The three calibration sets of one seed hold the same questions. K012 and MULTI differ from CYC in the six answer tokens per prompt at most."""
        design.check_inputs()
        for f in MODELS:
            for s in SEEDS:
                rows={k:worker.calibration(f,s,k) for k in KINDS}
                for k in ('MULTI','K012'):
                    self.assertEqual([len(x) for x in rows[k]],[len(x) for x in rows['CYC']])
                    self.assertLessEqual(max(sum(a!=b for a,b in zip(x,y)) for x,y in zip(rows[k],rows['CYC'])),{'MULTI':6,'K012':60}[k])
                self.assertGreater(sum(x!=y for x,y in zip(rows['MULTI'],rows['CYC'])),700)
                self.assertEqual(sum(x!=y for x,y in zip(rows['K012'],rows['CYC'])),6*sum(i%3>0 for i in range(128)))
            self.assertEqual(set(worker.questions(f)),set(views()))

class Rules(unittest.TestCase):
    def test_measure(self):
        ref=answers(3,0,1.);x=answers(4,.3,1.)
        t=report.table(x,SPEC,ref)
        self.assertEqual(t['ABC']['wrong'],0);self.assertAlmostEqual(t['XYZ']['wrong'],30,delta=3);self.assertAlmostEqual(t['XYZ']['free'],49,delta=4)
        self.assertEqual(t['XYZ']['forced'],100);self.assertEqual(t['XYZ']['n_kept'],t['XYZ']['n_own']);self.assertAlmostEqual(t['XYZ']['abc'],t['XYZ']['wrong'])

    def test_main(self):
        w=dict(CYC=.3,MULTI=0,K012=.3);f=dict(CYC=.6,MULTI=.7,K012=.6);a=dict(CYC=.6,MULTI=.6,K012=.3)
        d=report.analyze(tables(w,f,a),{})
        for g in MODELS:self.assertEqual((d['main'][g]['verdict'],d['main'][g]['cured']),('AFFECTED',True));self.assertEqual(d['usual'][g]['verdict'],'HURTS')
        self.assertEqual(d['tool'],'CONFIRMED');self.assertGreater(d['main'][MODELS[0]]['wrong_letters_that_are_ABC'],98);self.assertGreater(d['main'][MODELS[0]]['same_place'],55)
        d=report.analyze(tables(dict(w,CYC=.01),f,dict(a,K012=.6)),{})
        for g in MODELS:self.assertEqual(d['main'][g]['verdict'],'NOT_SEEN');self.assertEqual(d['usual'][g]['verdict'],'NO_SIGN')
        self.assertEqual(d['tool'],'NOT_SEEN')
        d=report.analyze(tables(dict(w,MULTI=.2),f,a),{});self.assertEqual(d['tool'],'NOT_CURED')
        d=report.analyze(tables(w,dict(f,MULTI=.2),a),{});self.assertEqual(d['tool'],'NOT_CURED')      # wrong letters gone but accuracy lower (0.2 against 0.6 x 0.7^2)
        d=report.analyze(tables(w,f,dict(a,MULTI=.4)),{});self.assertEqual(d['tool'],'NOT_CURED')       # harm on A/B/C
        d=report.analyze(tables(w,dict(f,MULTI=.2),a,bf=.3),{});self.assertEqual((d['tool'],d['usual'][MODELS[0]]['verdict']),('CONFIRMED','UNREADABLE'))   # accuracy below the gate is not judged

    def test_verdict(self):
        m=lambda *x:{f:dict(verdict=v,cured=c) for f,(v,c) in zip(MODELS,x)}
        for want,x in dict(CONFIRMED=(('AFFECTED',1),('AFFECTED',1)),PARTLY=(('AFFECTED',1),('NOT_SEEN',0)),NOT_CURED=(('AFFECTED',1),('AFFECTED',0)),NOT_SEEN=(('NOT_SEEN',1),('NOT_SEEN',0)),UNCLEAR=(('UNCLEAR',1),('NOT_SEEN',0))).items():self.assertEqual(report.verdict(m(*x)),want)

    def test_whole_report(self):
        """Every job faked on disk, then the same path as in the real run, twice."""
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);old=C['formats'];save(folder/'inputs/formats.json',{'qwen':SPEC,'mistral':SPEC});C['formats']=dict(old,sha256=sha(folder/'inputs/formats.json'))
            p=dict(files=design.identity(),protocol=C,env={});uid=digest(encode(p));save(folder/'lock.json',dict(id=uid,**p))
            for i,n in enumerate(names()):
                bf=n.startswith('bf16');x=answers(1 if bf else 20+i,0 if bf or 'MULTI' in n else .25,.8 if bf else .6)
                if not bf:x.update({'why|'+k:np.ones((37,3),np.float32) for k in FACTORS})
                write_npz(folder/f'jobs/{n}.npz',x);save(folder/f'jobs/{n}.json',dict(uid=uid,job=n,sha=sha(folder/f'jobs/{n}.npz'),seconds=1.,peak_mib=1.,**(dict(exact=True,agreement=1.) if bf else dict(quant_s=1.,levels=4,lr=None,minmax_lr=.005))))
            try:
                report.report(folder);first={k:sha(folder/'tables'/k) for k in report.TABLES};report.report(folder);self.assertEqual(first,{k:sha(folder/'tables'/k) for k in report.TABLES})
            finally:C['formats']=old
            self.assertEqual(load(folder/'tables/decision.json')['tool'],'CONFIRMED')
            self.assertEqual(len((folder/'tables/runs.csv').read_text(encoding='utf8').splitlines()),1+20*4)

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
        """Tiny random models through the real tool with real prompts: at most four values per group, nothing else changed, the default recipe is really used, and the same data give the same weights."""
        from tokenizer import open_tokenizer
        for kind in ('qwen','mistral'):
            with tempfile.TemporaryDirectory() as tmp:
                old=tiny(Path(tmp),kind);rows=worker.calibration('pub'+kind,SEEDS[0],'CYC')[:64];got=[]
                for _ in range(2 if kind=='qwen' else 1):
                    q,used=worker.compress(Path(tmp),open_tokenizer(kind),rows,C['pad'][kind],'cpu')
                    m=type(old).from_pretrained(tmp,dtype=torch.bfloat16);most=worker.put(m,dict(q.named_parameters()));got.append({k:v.clone() for k,v in m.state_dict().items()})
                    self.assertLessEqual(most,4);self.assertGreater(most,1);self.assertEqual((used['iters'],used['batch'],used['samples'],used['seed']),(200,8,64,42));self.assertEqual(used['padded'],max(map(len,rows))+1)
                    print(kind,used,most)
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
