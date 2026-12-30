"""CPU tests with random tiny Qwen3/Mistral models. They check the code, not the hypothesis."""
import copy,itertools,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,design,make_cal,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load
from design import C,DATA,FAMS,ARMS,SEEDS,CAL,CELLS,DONE,plan,job,arrays,labels,validate,write_npz,sizes,read_old
from net import seed_all
from solver import Blocks,gptq,inverse_factor

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker):module.log=quiet

# Hashes from the W2B run lock: the quantizers are the ones that produced the K012 references.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')

def tiny(f):
    seed_all(116)
    cls,conf,v=(Qwen3ForCausalLM,Qwen3Config,151936) if f=='qwen' else (MistralForCausalLM,MistralConfig,32768)
    c=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return cls(c).bfloat16().eval().requires_grad_(False)

class Inputs(unittest.TestCase):
    def test_same_quantizers(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        self.assertEqual(C['arms']['LoaQ-R'],{'solver':'LoaQ','clip':2.4,'alpha':.4,'beta':.15})
        self.assertEqual(C['arms']['GPTAQ-R'],{'solver':'GPTAQ','clip':2.4,'alpha':.25,'beta':0.})

    def test_gptq_arm_is_v6(self):
        """clip 0 must give the min/max grid and the same weights as the V6 function."""
        seed_all(5);w=torch.randn(24,64)*.1;a=torch.randn(4000,64)@torch.randn(64,64)
        u=inverse_factor(a.T@a/len(a),.01);k=C['arms']['GPTQ']
        self.assertEqual(k['solver'],'V6')
        self.assertTrue(torch.equal(gptq(w,u,2,32,Blocks(False)),arms.solve(w,u,None,2,32,k['clip'],True,Blocks(False),arms.GroupP(False))[0]))

    def test_calibration(self):
        validate();make_cal.main(False)
        for f in FAMS:
            heads=make_cal.tables(f);n=len(heads['012'])
            for s in SEEDS:
                for i,(r,o) in enumerate(zip(arrays(f,f'cal{s}','CYC'),arrays(f,f'cal{s}'),strict=True)):
                    self.assertEqual(r['code'],('012','120','201')[i//3%3])
                    for x,z in zip(r['ids'],o['ids'],strict=True):
                        self.assertEqual(x[n:],z[n:]);self.assertEqual(x[:n],heads[r['code']]);self.assertEqual(z[:n],heads['012'])
        for s,h in zip(SEEDS,('bc300769cbee761690a3f597c8d95d28b5b00fe4d5a2b66ea1462c7b773eb2a7','2fb297d4f9965714f3b5b1434a5af78b930f3e3edfe9aae70593779c932ba73d')):
            self.assertEqual(sha(DATA/f'mistral/cal{s}-CYC.jsonl'),h)     # the set used in W2C

class EndToEnd(unittest.TestCase):
    def test_jobs(self):
        with patch.dict(C,group_size=32):
            for f,a in CELLS:
                meta=load(DATA/f/'meta.json');view={v:[dict(ids=x['ids']) for x in arrays(f,'piloteval',v)[:2]] for v in ('012','210')}
                m=tiny(f);before=copy.deepcopy(m.state_dict())
                out,info=worker.execute(m,meta,arrays(f,'cal2609','CYC')[:9],view,a,False)
                self.assertEqual(out['210'].shape,(2,2,3));self.assertEqual(out['cal'].shape,(9,2,3));self.assertTrue(2<info['effective_bpw']<3.5)
                for k,v in m.state_dict().items():self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)

    def test_calibration_scores_follow_their_code(self):
        for f in FAMS:
            m=tiny(f);meta=load(DATA/f/'meta.json');rows=arrays(f,'cal2609','CYC')[:9]
            got=worker.evaluate_coded(m,rows,meta);raw=worker.score(m,worker.ids_only(rows),meta,C['eval_batch'])[0]
            for i,r in enumerate(rows):
                for k in range(3):self.assertTrue(np.array_equal(got[i,:,k],raw[i,:,r['code'].index(str(k))]))

class Reports(unittest.TestCase):
    def make(self,folder,mix):
        """Fake logits: mix[cell] is the weight of BF16 against K012."""
        rng=np.random.default_rng(3)
        payload=dict(files=design.identity(),protocol=C,teachers=design.T,env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
        def put(name,values):
            p=folder/'jobs'/(name+'.npz');write_npz(p,values)
            save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,exact=True,agreement=1.,max_abs=0.))
        noise=lambda k:rng.normal(size=(sizes()[k],2,3)).astype(np.float32)
        for f in FAMS:put('anchor-'+f,{**{v:read_old(f)[v] for v in ('012','210')},**{k:noise(k) for k in CAL}})
        put('repeat-gptq',{**{v:read_old('qwen',2609,'GPTQ')[v] for v in ('012','210')},'cal':noise('cal')})
        for f,s,a in plan():
            b,g,x=read_old(f),read_old(f,s,a),mix(f,a)
            put(job(f,s,a),{**{v:(x*b[v]+(1-x)*g[v]).astype(np.float32) for v in C['views']},'cal':noise('cal')})

    def test_verdicts_and_replay(self):
        for mix,want in ((lambda f,a:.95,'GENERAL'),(lambda f,a:0.,'NARROW'),(lambda f,a:.95*(f=='mistral'),'MISTRAL_ONLY')):
            with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=300):
                folder=Path(t)/'work'
                self.make(folder,mix);run.export(folder)
                d=load(folder/'tables/decision.json')
                self.assertEqual(d['decision'],want)
                self.assertEqual(replay.replay(folder/run.ZIP,Path(t)/'replay')['decision'],want)
                if want=='NARROW':self.assertTrue(all(abs(c['gain'])<1e-9 for c in d['cells'].values()))

    def test_rule_covers_all_cases(self):
        keys=list(C['gain_at_least']);self.assertEqual(len(keys),4)
        got=[report.decide(dict(zip(keys,x))) for x in itertools.product((True,False),repeat=4)]
        self.assertEqual({k:got.count(k) for k in set(got)},dict(GENERAL=3,MIXED=1,MISTRAL_ONLY=4,LOAQ_ONLY=4,NARROW=4))

    def test_thresholds_and_references(self):
        """Fixed before the run: half of the code loss. The W2C cell must give the W2C numbers."""
        y=labels();j=lambda x,vs:np.mean([100*report.hits(x[v],y).mean() for v in vs])
        for f,a in CELLS:
            e=np.mean([(j(read_old(f),C['moved'])-j(read_old(f,s,a),C['moved']))-(j(read_old(f),C['kept'])-j(read_old(f,s,a),C['kept'])) for s in SEEDS])
            if f'{f}/{a}' in C['gain_at_least']:self.assertAlmostEqual(e/2,C['gain_at_least'][f'{f}/{a}'],delta=.051)
            else:self.assertLess(e,2)
        six=lambda cal:np.mean([j(read_old('mistral',s,'LoaQ-R',cal),C['primary_views']) for s in SEEDS])
        self.assertAlmostEqual(six('CYC'),58.59,delta=.01);self.assertAlmostEqual(six('K012'),41.85,delta=.01)

    def test_plan(self):
        self.assertEqual(len(set(plan())),10);self.assertNotIn(DONE,CELLS);self.assertEqual(plan()[0],('mistral',2609,'GPTAQ-R'))

if __name__=='__main__':unittest.main()
