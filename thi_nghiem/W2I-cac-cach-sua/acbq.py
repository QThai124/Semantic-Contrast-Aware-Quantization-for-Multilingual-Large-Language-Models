"""ACBQ-R, independent weight-only adaptation of Wang et al. (ACL 2026), eqs. 5–12.
No author code. See PROTOCOL.md for all choices where the paper leaves details open.
"""
import math
import torch
import torch.nn.functional as F
from common import log, require
from engine import GROUPS, run_layer, taps
from codec import scalar_encode

NAMES=tuple(name for group in GROUPS for name in group)

def valid(x,n):
    return torch.arange(x.shape[1],device=x.device)[None,:]<n[:,None]

def quantized(w,s,z,top):
    g=w.view(*s.shape,-1).float()
    zero=z.round().clamp(0,top)
    return ((g/s[...,None]).round()+zero[...,None]).clamp(0,top)-zero[...,None]

class Affine(torch.autograd.Function):
    """Hard round and clip in forward. STE for round. Recompute codes for backward."""
    @staticmethod
    def forward(ctx,w,s,z,top):
        ctx.save_for_backward(w,s,z)
        ctx.top=top
        return (quantized(w,s,z,top)*s[...,None]).reshape_as(w).to(w.dtype)

    @staticmethod
    def backward(ctx,dy):
        w,s,z=ctx.saved_tensors
        scale=s[...,None]
        x=w.view(*s.shape,-1).float()/scale
        offset=z.round().clamp(0,ctx.top)[...,None]
        raw=x.round()+offset
        active=(raw>=0)&(raw<=ctx.top)
        signed=raw.clamp(0,ctx.top)-offset
        grad=dy.reshape_as(x).float()
        ds=((signed-x*active)*grad).sum(-1)
        dz=-(grad*(~active)).sum(-1)*s
        return None,ds,dz,None

@torch.no_grad()
def initial(w,energy,size,top,ratios):
    """Pick a clipping factor per row/group by diagonal activation-weighted MSE."""
    scales=[];zeros=[]
    energy=energy.reshape(1,-1,size)
    for chunk in w.split(512):
        vals=chunk.float().reshape(len(chunk),-1,size)
        lo=vals.amin(-1).clamp(max=0)
        hi=vals.amax(-1).clamp(min=0)
        best=torch.full_like(lo,torch.inf)
        s0=torch.ones_like(lo);z0=torch.zeros_like(lo)
        for ratio in ratios:
            s=((hi-lo)*ratio/top).clamp_min(1e-7)
            z=(-lo*ratio/s).round().clamp(0,top)
            diff=quantized(chunk,s,z,top)*s[...,None]-vals
            err=(diff.square()*energy).sum(-1)
            ok=err<best
            s0=torch.where(ok,s,s0)
            z0=torch.where(ok,z,z0)
            best=torch.minimum(best,err)
        scales.append(s0);zeros.append(z0)
    return torch.cat(scales),torch.cat(zeros)

def entropy(x,y,bins):
    # Discrete H(Y|X) in nats. Fixed clipping after standardization.
    def code(t):
        t=t.float().flatten()
        return (((t-t.mean())/t.std().clamp_min(1e-7)+4)*(bins/8)).long().clamp_(0,bins-1)
    counts=torch.bincount(code(x)*bins+code(y),minlength=bins*bins).view(bins,bins).double()
    cond=counts/counts.sum(1,keepdim=True).clamp_min(1)
    return float(-(counts*cond.clamp_min(1e-30).log()).sum()/counts.sum())

def partition(edges):
    if not edges:return [[0]],0.
    threshold=float(torch.tensor(edges,dtype=torch.float64).median())
    groups=[];i=0
    while i<=len(edges):
        paired=i<len(edges) and edges[i]>=threshold
        groups.append([i,i+1] if paired else [i])
        i+=1+int(paired)
    return groups,threshold

@torch.no_grad()
def analyze(layers,probe,cfg):
    edges=[];prev=None
    for layer in layers:
        probe=[run_layer(layer,b) for b in probe]
        # Subsample the hidden coordinates only to bound histogram workspace.
        current=torch.cat([x[valid(x,n)][:,::8].flatten() for x,n,_ in probe])
        if prev is not None:edges.append(entropy(prev,current,cfg['bins']))
        prev=current
    groups,h=partition(edges)
    return dict(edges=edges,threshold=h,groups=groups)

@torch.no_grad()
def begin(layers,probe,bits,size,cfg):
    result=[]
    for block in layers:
        energy={}
        after=[]
        for stream in probe:
            b,xs=taps(block,stream)
            after.append(b)
            for key,x in xs.items():
                power=x[valid(x,b[1])].float().square().sum(0)
                energy[key]=energy.get(key,0)+power
        probe=after
        params={}
        for group in GROUPS:
            for name in group:
                mod=block.get_submodule(name)
                require(mod.bias is None,'Unexpected linear bias')
                s,z=initial(mod.weight,energy[group[0]],size,2**bits-1,cfg['grid'])
                params[name]=(s.requires_grad_(),z.requires_grad_())
        result.append(params)
    return result

def evaluate_layer(block,x,kwargs,params=None,top=None):
    # Right padding: a real query cannot see any pad key. Ignore padded queries in losses.
    def linear(name,t):
        w=block.get_submodule(name).weight
        if params is not None:w=Affine.apply(w,*params[name],top)
        return F.linear(t,w)
    b,l,_=x.shape
    a=block.self_attn
    u=block.input_layernorm(x)
    cos,sin=(t[:,None,:,:] for t in kwargs['position_embeddings'])
    def head(k):
        h=linear('self_attn.'+k+'_proj',u).view(b,l,-1,a.head_dim)
        norm=getattr(a,k+'_norm',None)
        if norm is not None:h=norm(h)
        h=h.transpose(1,2)
        if k!='v':
            r,s=h.chunk(2,-1)
            h=h*cos+torch.cat((-s,r),-1)*sin
        if k!='q':h=h.repeat_interleave(a.num_key_value_groups,1)
        return h
    q,k,v=map(head,'qkv')
    logits=(q@k.transpose(-1,-2)).float()*a.scaling
    future=torch.ones(l,l,device=x.device,dtype=torch.bool).triu(1)
    lp=logits.masked_fill(future,-1.e9).log_softmax(-1)
    h=(lp.exp().to(v.dtype)@v).transpose(1,2).reshape(b,l,-1)
    att=linear('self_attn.o_proj',h)
    mid=x+att
    f=block.post_attention_layernorm(mid)
    ff=linear('mlp.down_proj',block.mlp.act_fn(linear('mlp.gate_proj',f))*linear('mlp.up_proj',f))
    return mid+ff,att,lp,ff

def objective(layers,params,fp,q,top,kl):
    t,n,kwargs=fp
    x=q[0]
    mask=valid(x,n)
    count=mask.sum()
    def mse(y,z):
        return ((y.float()-z.float()).square().mean(-1)*mask).sum()/count
    loss=0.
    for layer,p in zip(layers,params,strict=True):
        with torch.no_grad():
            t,at,lt,ft=evaluate_layer(layer,t,kwargs)
        x,aq,lq,fq=evaluate_layer(layer,x,kwargs,p,top)
        div=(lt.exp()*(lt-lq)).sum(-1).mean(1)
        loss=loss+mse(at,aq)+kl*(div*mask).sum()/count+mse(ft,fq)
    return loss/len(layers)+mse(t,x)

def fit_group(layers,params,fp,q,bits,cfg):
    pairs=[pair for p in params for pair in p.values()]
    variables=[v for pair in pairs for v in pair]
    opt=torch.optim.Adam(variables,lr=cfg['lr'],foreach=False)
    order=torch.Generator().manual_seed(cfg['seed'])
    total=0.;steps=0
    for epoch in range(cfg['epochs']):
        for i in torch.randperm(len(fp),generator=order).tolist():
            opt.zero_grad(set_to_none=True)
            loss=objective(layers,params,fp[i],q[i],2**bits-1,cfg['kl'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(variables,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for s,z in pairs:
                    s.clamp_(min=1.e-7)
                    z.clamp_(0,2**bits-1)
            total=total+loss.detach()
            steps+=1
        log('epoch',epoch+1,'mean_loss',float(total/steps))
    require(math.isfinite(float(total)),'ACBQ-R loss is not finite')
    return dict(steps=steps,loss=float(total/steps))

@torch.no_grad()
def materialize(block,params,bits,size):
    data={}
    for name,(s,z) in params.items():
        w=block.get_submodule(name).weight
        z=z.round().clamp(0,2**bits-1)
        value=(quantized(w,s,z,2**bits-1)*s[...,None]).view_as(w)
        scalar_encode(data,name,value,s,z,bits,size)
        w.copy_(value)
    return data
