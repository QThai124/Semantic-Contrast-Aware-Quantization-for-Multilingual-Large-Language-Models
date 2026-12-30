"""CPU tests with a random tiny Mistral. They check the code, not the hypothesis."""
import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import MistralConfig,MistralForCausalLM
import arms,design,make_cal,report,run,replay,worker
from common import BASE,save,sha,digest,encode,load
from design import C,DATA,F,ARMS,SEEDS,CAL,plan,job,arrays,labels,validate,write_npz,sizes,read_old
from net import seed_all

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker):module.log=quiet

# The W2B run lock holds the same hashes, so the quantizer is the one that produced the K012 reference.
W2B=dict(arms='21f63c01d1ac963eea8214f3b3ea49593fe3a5f481fdd70f3d0c7a59a64f9de0',codec='3be35a40bddfd8869d9e883b1853487699935f1865d6ba6ef6301687ac3dcea2',
    common='5b7ed78e8e8bc0643b5cef0b3a1816695bd9ac79b27360d9ffff9a69534689ae',engine='56377053f5770f2e70683d2c73d7e30717f09a43afc436cf58a59b349fbbb0e7',
    net='70bb57f7c24951d6b1ee7f85776a580d0657bc4537e13d9ba9b7a24bb0d3d4e6',solver='a8d210c6fa32f7d9bbf9ab12e5cea8e225233b0b7d669e12164f55f4f5fc3617')

def tiny():
    seed_all(116)
    c=MistralConfig(vocab_size=32768,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    c._attn_implementation='sdpa';c.use_cache=False
    return MistralForCausalLM(c).bfloat16().eval().requires_grad_(False)

class Inputs(unittest.TestCase):
    def test_same_quantizer_as_w2b(self):
        for k,v in W2B.items():self.assertEqual(sha(BASE/(k+'.py')),v)
        self.assertEqual(C['quantizer'],{'solver':'LoaQ','clip':2.4,'alpha':.4,'beta':.15})

    def test_calibration_rebuild(self):
        validate()
        got=make_cal.main(False)
        self.assertEqual({k for k in got},{k+'.jsonl' for k in CAL})
        self.assertTrue(all(sorted(v['premises'].values())[-1] in (43,128) and v['prompts']==768 for v in got.values()))

    def test_only_code_table_changes(self):
        heads=make_cal.tables();n=len(heads['012'])
        for s in SEEDS:
            for a in ARMS:
                for r,o in zip(arrays(f'cal{s}',a),arrays(f'cal{s}'),strict=True):
                    for x,z in zip(r['ids'],o['ids'],strict=True):
                        self.assertEqual(x[n:],z[n:]);self.assertEqual(x[:n],heads[r['code']]);self.assertEqual(z[:n],heads['012'])
        # Letter lines hold the right meaning: line of letter j under code c = line of letter 0/1/2 under 012 with class c[j].
        def meaning(h):
            t=h[h.index(29509):]
            cut=[i for i,x in enumerate(t[:-1]) if t[i+1]==1095 and x in (29509,29528,29511)]
            ends=cut[1:]+[len(t)+1]
            return [[x for x in t[i+2:e-1]] for i,e in zip(cut,ends)]
        base=meaning(heads['012'])
        for c,h in heads.items():self.assertEqual(meaning(h),[base[int(k)] for k in c])

class EndToEnd(unittest.TestCase):
    def test_job(self):
        with patch.dict(C,group_size=32):
            meta=load(DATA/F/'meta.json')
            view={v:[dict(ids=x['ids']) for x in arrays('piloteval',v)[:2]] for v in ('012','210')}
            for a in ARMS:
                cal=arrays('cal2609',a)[:9]
                m=tiny();before=copy.deepcopy(m.state_dict())
                out,info=worker.execute(m,meta,cal,view,False)
                self.assertEqual(out['210'].shape,(2,2,3));self.assertEqual(out['cal'].shape,(9,2,3))
                self.assertTrue(2<info['effective_bpw']<3.5)
                for k,v in m.state_dict().items():self.assertEqual(torch.equal(v,before[k]),not k.endswith('_proj.weight'),k)

    def test_calibration_scores_follow_their_code(self):
        m=tiny();meta=load(DATA/F/'meta.json')
        rows=arrays('cal2609','CYC')[:9]
        got=worker.evaluate_coded(m,rows,meta)
        self.assertEqual([r['code'] for r in rows],['012']*3+['120']*3+['201']*3)
        with patch.dict(C,eval_batch=18):raw=worker.score(m,worker.ids_only(rows),meta,C['eval_batch'])[0]
        for i,r in enumerate(rows):
            for k in range(3):self.assertTrue(np.allclose(got[i,:,k],raw[i,:,r['code'].index(str(k))],atol=1e-3))

class Reports(unittest.TestCase):
    def make(self,folder,mix):
        """Fake logits: mix[arm] is the weight of BF16 against K012."""
        rng=np.random.default_rng(3)
        payload=dict(files=design.identity(),protocol=C,teachers=design.T,env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
        def put(name,values):
            p=folder/'jobs'/(name+'.npz');write_npz(p,values)
            save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,exact=True,agreement=1.,max_abs=0.))
        noise=lambda k:rng.normal(size=(sizes()[k],2,3)).astype(np.float32)
        b=read_old(0,'BF16')
        put('anchor',{**{v:b[v] for v in ('012','210')},**{k:noise(k) for k in CAL}})
        for s,a in plan():
            g=read_old(s,'K012')
            put(job(s,a),{**{v:(mix[a]*b[v]+(1-mix[a])*g[v]).astype(np.float32) for v in C['views']},'cal':noise('cal')})

    def test_verdicts_and_replay(self):
        for mix,want in ((dict(K210=.95,CYC=.95),('MAIN_CAUSE',True)),(dict(K210=0.,CYC=0.),('REJECTED',False))):
            with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=300):
                folder=Path(t)/'work'
                self.make(folder,mix)
                run.export(folder)
                d=load(folder/'tables/decision.json')
                self.assertEqual((d['test1']['verdict'],d['test2']['passes']),want)
                got=replay.replay(folder/run.ZIP,Path(t)/'replay')
                self.assertEqual(got['test1']['verdict'],want[0])
                if want[0]=='REJECTED':
                    self.assertAlmostEqual(d['test1']['joint']['value'],29.71,delta=.01);self.assertAlmostEqual(d['test2']['unseen']['value'],32.25,delta=.01)

    def test_thresholds(self):
        """Fixed before the run: half and a quarter of the loss at 210, half of the loss on 102+210."""
        y=labels();j=lambda a,vs:np.mean([100*report.hits(read_old(s,a)[v],y).mean() for s in SEEDS for v in vs])
        half=lambda q,vs:j('K012',vs)+q*(j('BF16',vs)-j('K012',vs))
        self.assertAlmostEqual(half(.5,['210']),C['test1']['main_cause_at_least'],delta=.05)
        self.assertAlmostEqual(half(.25,['210']),C['test1']['rejected_below'],delta=.05)
        self.assertAlmostEqual(half(.5,['102','210']),C['test2']['unseen_at_least'],delta=.05)

    def test_follows(self):
        y=np.array([0,1,2]);x=np.zeros((3,2,3),np.float32)
        for i,k in enumerate((2,1,0)):x[i,:,k]=1     # classes C,N,E = letters A,B,C under 210
        self.assertEqual(report.follows(x,'210','012',y),100.);self.assertEqual(report.hits(x,y).tolist(),[False,True,False])

    def test_plan(self):
        self.assertEqual(plan(),[(2609,'K210'),(2621,'K210'),(2609,'CYC'),(2621,'CYC')])

if __name__=='__main__':unittest.main()
