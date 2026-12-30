"""CPU tests with random tiny Qwen3/Mistral models. They check the code, not the quality of any method."""
import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,MistralConfig,MistralForCausalLM
import arms,codec,design,report,run,replay,worker
from common import save,sha,digest,encode,load
from design import C,FAMS,ARMS,DATA,plan,job,arrays,labels,validate,write_npz,sizes,read_old
from engine import hidden_batches,run_layer
from net import seed_all
from solver import Blocks,gptq,inverse_factor,grid

torch.set_num_threads(2)
quiet=lambda *a:None
for module in (arms,report,run,replay,worker):module.log=quiet

def tiny(f):
    seed_all(116)
    cls,conf,v=(Qwen3ForCausalLM,Qwen3Config,151936) if f=='qwen' else (MistralForCausalLM,MistralConfig,32768)
    config=conf(vocab_size=v,hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                head_dim=8,max_position_embeddings=2048,tie_word_embeddings=False,pad_token_id=0,sliding_window=None)
    config._attn_implementation='sdpa'
    config.use_cache=False
    return cls(config).bfloat16().eval().requires_grad_(False)

def problem(bias=.3):
    seed_all(5)
    mix=torch.randn(64,64)
    f=torch.randn(4000,64)@mix*.2
    a=f+bias*torch.randn(4000,64)@torch.randn(64,64)*.05+.1*torch.tanh(f)
    return torch.randn(24,64)*.1,f,a

class Solver(unittest.TestCase):
    def test_reduces_to_v6(self):
        w,f,a=problem()
        u=inverse_factor(a.T@a/len(a),.01)
        old=gptq(w,u,2,32,Blocks(False))
        new,s,z=arms.solve(w,u,None,2,32,0,True,Blocks(False),arms.GroupP(False))
        self.assertTrue(torch.equal(old,new))
        s0,z0=grid(w,2,32)
        self.assertTrue(torch.equal(s,s0) and torch.equal(z,z0))

    def test_zero_alpha(self):
        w,f,a=problem()
        u=inverse_factor(a.T@a/len(a),.01)
        x=arms.solve(w,u,None,2,32,2.4,False,Blocks(False),arms.GroupP(False))[0]
        y=arms.solve(w,u,torch.zeros_like(u),2,32,2.4,False,Blocks(False),arms.GroupP(False))[0]
        torch.testing.assert_close(x,y,rtol=0,atol=1e-6)

    def test_clip_never_worse(self):
        g=torch.randn(500,32)
        def err(p):
            s,z=arms.clip_grid(g,2,p)
            q=((g/s[:,None]).round()+z[:,None]).clamp(0,3).sub(z[:,None]).mul(s[:,None])
            return (q-g).abs().pow(2.4).sum(1)
        self.assertTrue((err(2.4)<=err(0)).all() and err(2.4).sum()<.8*err(0).sum())

    def test_propagation_and_target(self):
        """At 8 bits, both corrections must lower the output error that they are defined on."""
        w,f,a=problem()
        h=a.T@a/len(a);d=(f-a).T@a/len(a)
        h.diagonal().add_(.01*h.diagonal().mean())
        inv=torch.cholesky_inverse(torch.linalg.cholesky(h));u=torch.linalg.cholesky(inv,upper=True)
        err=lambda q:float((a@q.T-f@w.T).square().mean())
        go=lambda t,p:arms.solve(t,u,p,8,32,0,False,Blocks(False),arms.GroupP(False))[0]
        base=err(go(w,None))
        self.assertLess(err(go(w,(d@u.T).triu_(1)@u)),base)
        target=w+w@d@inv
        # Damping makes the target the ridge solution: min |a q - f w|^2/n + lam |q - w|^2. Solve that system independently.
        lam=float(.01*(a.T@a/len(a)).diagonal().mean());n=len(a)
        left=torch.cat((a.double()/n**.5,lam**.5*torch.eye(64,dtype=torch.double)))
        right=torch.cat(((f@w.T).double()/n**.5,lam**.5*w.T.double()))
        ridge=torch.linalg.lstsq(left,right).solution.T
        torch.testing.assert_close(target.double(),ridge,rtol=1e-3,atol=1e-4)
        self.assertLess(err(go(target,None)),1.05*err(target))
        self.assertLess(err(go(target,None)),base)

    def test_loaq_moments(self):
        """moments() against a direct evaluation of Algorithm 1, lines 12-16."""
        m=tiny('qwen');rows=[dict(ids=x['ids']) for x in arrays('qwen','pilotcal')[:3]]
        fp=hidden_batches(m,rows,0,4);q=[(x+.05*torch.randn_like(x.float()).to(x.dtype),n,k) for x,n,k in fp]
        block=m.model.layers[0];name='mlp.down_proj'
        h,d,g=arms.moments(block,block,fp,q,(name,),C['arms']['LoaQ-R'])
        def full(s):
            seen={}
            k=[block.mlp.down_proj.register_forward_pre_hook(lambda _m,x:seen.update(x=x[0])),
               block.post_attention_layernorm.register_forward_pre_hook(lambda _m,x:seen.update(h=x[0]))]
            run_layer(block,s)
            for t in k:t.remove()
            return torch.cat([seen['x'][i,:n] for i,n in enumerate(s[1])]).double(),torch.cat([seen['h'][i,:n] for i,n in enumerate(s[1])]).double()
        w=block.mlp.down_proj.weight.double()
        f,hf=map(torch.cat,zip(*[full(s) for s in fp]));a,ha=map(torch.cat,zip(*[full(s) for s in q]))
        r=lambda x:1/(x.square().mean(1,keepdim=True)+1e-6).sqrt()
        sf,sa=r(hf+f@w.T),r(ha+a@w.T);n=len(a)
        for got,want in ((h,(sa*a).T@(sa*a)/n),(d,(sf*f-sa*a).T@(sa*a)/n),(g,(sf*hf-sa*ha).T@(sa*a)/n)):
            torch.testing.assert_close(got.double(),want,rtol=1e-3,atol=1e-5)

class EndToEnd(unittest.TestCase):
    def test_all_arms(self):
        with patch.dict(C,group_size=32):
            for f in FAMS:
                meta=load(DATA/f/'meta.json')
                cal=[dict(ids=x['ids']) for x in arrays(f,'pilotcal')[:4]]
                view={v:[dict(ids=x['ids']) for x in arrays(f,'piloteval',v)[:2]] for v in ('012','201')}
                for a in ARMS:
                    m=tiny(f);before=copy.deepcopy(m.state_dict())
                    out,info=worker.execute(m,meta,cal,view,a,False)
                    self.assertEqual(out['012'].shape,(2,2,3));self.assertEqual(out['cal'].shape,(4,2,3))
                    self.assertTrue(2<info['effective_bpw']<3.5)
                    for k,v in m.state_dict().items():
                        self.assertEqual(torch.equal(v,before[k]),not k.endswith(('_proj.weight',)),k)
                        if k.endswith('_proj.weight'):
                            self.assertLessEqual(max(len(r.unique()) for r in v.float().reshape(-1,32)),4)

class Reports(unittest.TestCase):
    def make(self,folder,strength):
        """Fake logits: move the V6 GPTQ logits towards BF16."""
        rng=np.random.default_rng(3)
        payload=dict(files=design.identity(),protocol=C,teachers=design.T,env={})
        uid=digest(encode(payload));save(folder/'lock.json',dict(id=uid,**payload))
        def put(name,values):
            p=folder/'jobs'/(name+'.npz');write_npz(p,values)
            save(p.with_suffix('.json'),dict(uid=uid,job=name,sha=sha(p),peak_mib=1.,seconds=1.,quant_s=1.,effective_bpw=2.3,exact=True,agreement=1.,max_abs=0.))
        n=sizes()['cal']
        for f in FAMS:
            put('anchor-'+f,{'012':read_old(f,0,'BF16')['012'],**{'cal'+str(s):rng.normal(size=(n,2,3)).astype(np.float32) for s in C['seeds']}})
        for f,s,a in plan():
            b,g=read_old(f,s,'BF16'),read_old(f,s,'GPTQ')
            put(job(f,s,a),{**{v:(strength*b[v]+(1-strength)*g[v]).astype(np.float32) for v in C['views']},'cal':rng.normal(size=(n,2,3)).astype(np.float32)})

    def test_gate_and_replay(self):
        for strength,want in ((.97,'BASELINE_WAS_WEAK'),(.02,'HEADROOM_REMAINS')):
            with tempfile.TemporaryDirectory() as t,patch.dict(C,bootstrap=300):
                folder=Path(t)/'work'
                self.make(folder,strength)
                run.export(folder)
                d=load(folder/'tables/decision.json')
                self.assertEqual(d['decision'],want)
                got=replay.replay(folder/run.ZIP,Path(t)/'replay')
                self.assertEqual(got['decision'],want)

    def test_references(self):
        """The stored V6 logits must give the numbers already reported for V6."""
        y=labels();six=lambda f,a:np.mean([report.hits(read_old(f,s,a)[v],y).mean()*100 for s in C['seeds'] for v in C['primary_views']])
        for f,a,x in (('qwen','BF16',75.2),('qwen','GPTQ',31.4),('mistral','BF16',62.4),('mistral','GPTQ',44.8),('qwen','ACBQ-R',46.4),('mistral','ACBQ-R',25.0)):
            self.assertAlmostEqual(six(f,a),x,delta=.06)

    def test_plan(self):
        validate()
        self.assertEqual(len(set(plan())),12);self.assertEqual(plan()[0],('mistral',2609,'LoaQ-R'))

if __name__=='__main__':unittest.main()
