"""Three W2 baselines on the V6 block runner: GPTQ-clip, GPTAQ-R, LoaQ-R. Weights are (outputs, inputs).

GPTAQ-R follows the released fake_quant code (alpha, P matrix, grid recomputed per group, |error|^2.4 search).
LoaQ-R follows Algorithm 1 of arXiv 2509.06297v2 (closed-form target, RMS-rescaled tokens for o_proj and down_proj)."""
import copy
import torch
import codec
from common import require,log
from engine import GROUPS,run_layer,stats
from solver import Blocks,inverse_factor

WRITERS=('self_attn.o_proj','mlp.down_proj')

def clip_grid(g,bits,power):
    """Affine grid per row for one 128-column group. Try 1.00, 0.99, ..., 0.21 of the min-max range, first minimum wins."""
    top=(1<<bits)-1
    lo,hi=g.amin(1).clamp(max=0),g.amax(1).clamp(min=0)
    rng=hi-lo
    full=torch.where(rng>0,rng/top,1.)
    zero=(-lo/full).round().clamp_(0,top)
    if not power:return full,zero
    scale,best=full.clone(),torch.full_like(full,torch.inf)
    for ratios in torch.arange(100,20,-1,device=g.device,dtype=g.dtype).div_(100).split(20):
        s=ratios[:,None]*full
        e=(g/s[...,None]).round_().add_(zero[:,None]).clamp_(0,top).sub_(zero[:,None]).mul_(s[...,None])
        value,j=e.sub_(g).abs_().pow_(power).sum(-1).min(0)
        better=value<best
        scale=torch.where(better,s.gather(0,j[None])[0],scale)
        best=torch.minimum(best,value)
    return scale,zero

def group_p(w,u,p,s,z,top):
    """GPTQ inside one group plus the GPTAQ propagation term. Same contract as solver.solve_block."""
    work=w.clone()
    out,err=torch.empty_like(work),torch.empty_like(work)
    move=torch.stack((-u,p),1)
    for i in range(work.shape[1]):
        x=work[:,i].clone()
        q=((x/s).round_()+z).clamp_(0,top).sub_(z).mul_(s)
        e=(x-q)/u[i,i]
        out[:,i]=q
        err[:,i]=e
        if i+1<work.shape[1]:work[:,i+1:].addmm_(torch.stack((e,x),1),move[i,:,i+1:])
    return out,err

class GroupP:
    """CUDA-graph version of group_p, eager on CPU."""
    def __init__(self,graphs):
        self.graphs,self.cache=graphs,{}
    def __call__(self,*args,top):
        if not self.graphs or not args[0].is_cuda:return group_p(*args,top)
        key=args[0].shape,top
        if key not in self.cache:
            held=[v.contiguous().clone() for v in args]
            torch.cuda.synchronize()
            stream=torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(2):group_p(*held,top)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):result=group_p(*held,top)
            self.cache[key]=held,graph,result
        held,graph,result=self.cache[key]
        for a,b in zip(held,args,strict=True):a.copy_(b)
        graph.replay()
        return result

def solve(w,u,p,bits,size,power,static,plain,prop):
    """Return dequantized FP32 weights with their scales and zeros. static=True keeps the grid of the starting weights."""
    require(w.shape[1]%size==0,'Group size')
    top=(1<<bits)-1
    work=w.float().clone()
    pieces=range(0,work.shape[1],size)
    fixed=[clip_grid(work[:,a:a+size],bits,power) for a in pieces] if static else None
    scales,zeros=[],[]
    for k,a in enumerate(pieces):
        b=a+size
        s,z=fixed[k] if static else clip_grid(work[:,a:b],bits,power)
        if p is None:q,e=plain(work[:,a:b],u[a:b,a:b],s,z,top)
        else:q,e=prop(work[:,a:b],u[a:b,a:b],p[a:b,a:b],s,z,top=top)
        work[:,a:b].copy_(q)
        if b<work.shape[1]:
            work[:,b:].addmm_(e,u[a:b,b:],alpha=-1.)
            if p is not None:work[:,b:].addmm_(work[:,a:b],p[a:b,b:])
        scales.append(s);zeros.append(z)
    require(torch.isfinite(work).all().item(),'Non-finite weights')
    return work,torch.stack(scales,1),torch.stack(zeros,1)

class Reached(Exception):pass

def tap(block,batch,name,writer):
    """Input of one group on valid tokens, plus the residual state that a writer adds to. Stops the block there."""
    seen={}
    def stop(_m,args):
        seen['x']=args[0]
        raise Reached
    def residual(_m,args):seen['h']=args[0]
    hooks=[block.get_submodule(name).register_forward_pre_hook(stop)]
    if writer:hooks.append(block.get_submodule('input_layernorm' if name==WRITERS[0] else 'post_attention_layernorm').register_forward_pre_hook(residual))
    try:run_layer(block,batch)
    except Reached:pass
    finally:
        for h in hooks:h.remove()
    n=batch[1]
    mask=torch.arange(batch[0].shape[1],device=n.device)[None]<n[:,None]
    return seen['x'][mask].float(),seen['h'][mask].float() if writer else None

def inv_rms(x):
    return (x.square().mean(-1,keepdim=True)+1e-6).rsqrt()

def moments(ref,block,fp,streams,names,cfg):
    """H=E[a a'], D=E[(a_fp-a) a'], G=E[(h_fp-h) a']. LoaQ rescales writer tokens by 1/RMS of the sub-block output."""
    name=names[0]
    writer=name in WRITERS and cfg['beta']>0
    h=d=g=0
    count=0
    w=block.get_submodule(name).weight.float() if writer else None    # still the original matrix
    for a_batch,b_batch in zip(fp,streams,strict=True):
        f,hf=tap(ref,a_batch,name,writer)
        a,ha=tap(block,b_batch,name,writer)
        if writer:
            sf,sa=inv_rms(hf+f@w.T),inv_rms(ha+a@w.T)
            f,hf,a,ha=f.mul_(sf),hf.mul_(sf),a.mul_(sa),ha.mul_(sa)
            g=g+(hf-ha).T@a
        h=h+a.T@a
        d=d+f.sub_(a).T@a
        count+=len(a)
    return h/count,d/count,g/count if writer else None

@torch.no_grad()
def quantize(m,streams,bits,size,arm,damping,graphs,keep=None):
    """arm is one entry of protocol.json. keep receives (layer,data) for tests only, nothing is written to disk."""
    plain,prop=Blocks(graphs),GroupP(graphs)
    fp=list(streams)
    layers=m.model.layers
    used=0
    for i,block in enumerate(layers):
        ref=copy.deepcopy(block)
        data={}
        grams=stats(block,streams,'GPTQ')[2] if arm['solver']=='V6' else None
        for names in GROUPS:
            p=None
            if arm['solver']=='V6':                      # V6 GPTQ with one change: the clipped grid
                u=inverse_factor(grams.pop(names[0]),damping)
                target={n:block.get_submodule(n).weight.float() for n in names}
            else:
                h,d,g=moments(ref,block,fp,streams,names,arm)
                h.diagonal().add_(damping*h.diagonal().mean())
                inv=torch.cholesky_inverse(torch.linalg.cholesky(h))
                del h
                target={n:block.get_submodule(n).weight.float() for n in names}
                if arm['solver']=='LoaQ':
                    for n,w in target.items():
                        fix=arm['alpha']*(w@d)
                        if g is not None:fix.add_(g,alpha=arm['beta'])
                        target[n]=w+fix@inv
                        del fix
                u=torch.linalg.cholesky(inv,upper=True)
                del inv,g
                if arm['solver']=='GPTAQ':p=arm['alpha']*((d@u.T).triu_(1)@u)
                del d
            for n in names:
                layer=block.get_submodule(n)
                require(layer.bias is None,'Unexpected bias')
                q,s,z=solve(target.pop(n),u,p,bits,size,arm['clip'],arm['solver']=='V6',plain,prop)
                codec.scalar_encode(data,n,q,s,z,bits,size)   # proves that every weight is on its 2-bit grid
                layer.weight.copy_(q)
                del q
            del u,p
        used+=codec.payload(data)
        if keep is not None:keep.append(data)
        for j,batch in enumerate(streams):
            streams[j]=run_layer(block,batch)
            if arm['solver']!='V6':fp[j]=run_layer(ref,fp[j])
        if i==0 or (i+1)%6==0:
            drift=''
            if arm['solver']!='V6':
                e=r=0
                for x,y in zip(streams,fp,strict=True):
                    mask=torch.arange(x[0].shape[1],device=x[1].device)[None]<x[1][:,None]
                    e+=(x[0][mask].float()-y[0][mask].float()).square().sum();r+=y[0][mask].float().square().sum()
                drift=f'relative drift {float(e/r):.4f}'
            log(arm['solver'],'layer',i+1,'/',len(layers),drift)
        del ref
    return used
