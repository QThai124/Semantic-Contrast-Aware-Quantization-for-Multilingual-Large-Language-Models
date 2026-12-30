"""Two uses of the ACBQ loss that differ from ACBQ-R (acbq.py, unchanged) in where they start and how they step.

Both     LoaQ-R rounds a group of blocks (arms.py, unchanged). Then the ACBQ loss tunes one scale per 128 weights. The 2-bit codes and the zero points stay.
ACBQ-S   nearest rounding and grid search as in ACBQ-R, but a step is a share of the scale, and zero points can really move.
         In ACBQ-R a zero point can move by 0.15 at most and must move by 0.5 to change, so it never did.

Epochs, batches, block pairs and loss weights are those of ACBQ-R."""
import copy,math
from contextlib import contextmanager
import torch
import acbq,arms,codec
from common import log,require
from engine import GROUPS,run_layer
from solver import Blocks

PLAIN=acbq.Affine
SCALE_STEP=1e-3      # Adam step on the log of a scale
ZERO_STEP=5e-3       # Adam step on a zero point, whose levels are 0..3

class Kept:
    """Fixed codes times a moving scale."""
    @staticmethod
    def apply(w,u,s,level,top):return (level*(s*u.exp())[...,None]).reshape(w.shape).to(w.dtype)

class Relative:
    """Nearest rounding with the moved scale and zero point."""
    @staticmethod
    def apply(w,u,v,s,z,top):return PLAIN.apply(w,s*u.exp(),z+v,top)

@contextmanager
def weights_by(rule):
    """acbq.objective builds the compressed weights with this rule."""
    acbq.Affine=rule
    try:yield
    finally:acbq.Affine=PLAIN

def fit(refs,params,groups,fp,q,top,opt,after=lambda:None):
    """acbq.fit_group with other variables. Returns the mean loss of every epoch."""
    adam=torch.optim.Adam(groups,foreach=False);every=[v for g in groups for v in g['params']];order=torch.Generator().manual_seed(opt['seed']);out=[]
    for _ in range(opt['epochs']):
        total=0.
        for i in torch.randperm(len(fp),generator=order).tolist():
            adam.zero_grad(set_to_none=True);loss=acbq.objective(refs,params,fp[i],q[i],top,opt['kl']);loss.backward()
            torch.nn.utils.clip_grad_norm_(every,1.,error_if_nonfinite=True);adam.step();after();total=total+loss.detach()
        out.append(float(total/len(fp)))
    require(all(map(math.isfinite,out)),'The loss is not finite');return out

@torch.no_grad()
def loaq_block(ref,block,fp,streams,data,cfg,bits,size,damping,plain):
    """One block of arms.quantize for LoaQ-R. fp and streams are the inputs of the block without and with compression."""
    for names in GROUPS:
        h,d,g=arms.moments(ref,block,fp,streams,names,cfg);h.diagonal().add_(damping*h.diagonal().mean());inv=torch.cholesky_inverse(torch.linalg.cholesky(h));u=torch.linalg.cholesky(inv,upper=True);del h
        for n in names:
            layer=block.get_submodule(n);require(layer.bias is None,'Unexpected bias');w=layer.weight.float();fix=cfg['alpha']*(w@d)
            if g is not None:fix.add_(g,alpha=cfg['beta'])
            q,s,z=arms.solve(w+fix@inv,u,None,bits,size,cfg['clip'],False,plain,None);codec.scalar_encode(data,n,q,s,z,bits,size);layer.weight.copy_(q)

def start_both(refs,blocks,fp,streams,cfg,bits,size,damping,plain):
    """Codes, scales and zero points of LoaQ-R for one group of blocks, and the variables that move the scales."""
    a,b,saved,params=list(fp),list(streams),[],[]
    for ref,block in zip(refs,blocks,strict=True):
        data={};loaq_block(ref,block,a,b,data,cfg,bits,size,damping,plain);saved.append(data);p={}
        with torch.no_grad():a,b=[run_layer(ref,x) for x in a],[run_layer(block,x) for x in b]
        for n in acbq.NAMES:
            w=ref.get_submodule(n).weight;s,z=(torch.as_tensor(data[f'{n}.{k}'],device=w.device).float() for k in 'sz')
            code=codec.unpack(data[n+'.q'],bits,w.device,tuple(w.shape)).view(*s.shape,size).float();p[n]=(torch.zeros_like(s).requires_grad_(),s,(code-z[...,None]).to(torch.int8))      # whole numbers from -3 to 3, a quarter of the memory
        params.append(p)
    return saved,params,[dict(params=[x[0] for p in params for x in p.values()],lr=SCALE_STEP)]

def start_steps(refs,probe,opt,bits,size):
    """The start of ACBQ-R, and variables that move scales in percent and zero points in levels."""
    params=[{n:(torch.zeros_like(s).requires_grad_(),torch.zeros_like(z).requires_grad_(),s.detach(),z.detach()) for n,(s,z) in p.items()} for p in acbq.begin(refs,probe,bits,size,opt)]
    return params,[dict(params=[x[i] for p in params for x in p.values()],lr=lr) for i,lr in ((0,SCALE_STEP),(1,ZERO_STEP))]

@torch.no_grad()
def keep_levels(params,top):
    for p in params:
        for u,v,s,z in p.values():v.copy_((z+v).clamp(0,top)-z)

@torch.no_grad()
def write_both(block,p,data,bits,size):
    """The tuned scales with the codes of LoaQ-R. The encoder proves that every weight is on its grid."""
    for n,(u,s,level) in p.items():
        w=block.get_submodule(n).weight;s=s*u.exp();value=(level*s[...,None]).reshape(w.shape);codec.scalar_encode(data,n,value,s,torch.as_tensor(data[n+'.z'],device=s.device).float(),bits,size);w.copy_(value)
    return codec.payload(data)

def give_back(m):
    """Rounding and tuning ask for blocks of memory of different sizes. Without this the cache of one adds to the needs of the other, and WSL spills to system memory without a warning."""
    if m.device.type=='cuda':torch.cuda.empty_cache()

def quantize(m,streams,bits,size,solver,loaq,opt,batch,damping,graphs):
    """solver: Both or ACBQ-S. Returns the stored bytes and, per group of blocks, how far the loss fell and how far scales and zero points moved."""
    layers=m.model.layers;count=opt['grid_samples']//batch;top=2**bits-1;require(solver in ('Both','ACBQ-S') and 0<count<=len(streams),'Bad settings')
    fp=list(streams);plain=Blocks(graphs);info=dict(loss_left=[],scale_moved=[],zero_moved=[]);used=0
    for group in acbq.analyze(layers,streams[:count],opt)['groups']:
        blocks=[layers[i] for i in group];refs=[copy.deepcopy(b) for b in blocks]
        if solver=='Both':
            saved,params,groups=start_both(refs,blocks,fp,streams,loaq,bits,size,damping,plain);give_back(m)
            with weights_by(Kept):loss=fit(refs,params,groups,fp,streams,top,opt)
        else:
            params,groups=start_steps(refs,fp[:count],opt,bits,size)
            with weights_by(Relative):loss=fit(refs,params,groups,fp,streams,top,opt,lambda:keep_levels(params,top))
        info['loss_left'].append(loss[-1]/loss[0])
        with torch.no_grad():
            info['scale_moved'].append(float(torch.cat([(x[0].exp()-1).abs().flatten() for p in params for x in p.values()]).median()))
            info['zero_moved'].append(0. if solver=='Both' else float(torch.cat([((z+v).round()!=z).float().flatten() for p in params for u,v,s,z in p.values()]).mean()))
            for j,block in enumerate(blocks):
                p=params[j];used+=write_both(block,p,saved[j],bits,size) if solver=='Both' else codec.payload(acbq.materialize(block,{n:(s*u.exp(),z+v) for n,(u,v,s,z) in p.items()},bits,size))
            for ref,block in zip(refs,blocks):fp[:],streams[:]=[run_layer(ref,x) for x in fp],[run_layer(block,x) for x in streams]
        log(solver,'blocks',group,'/',len(layers),'loss left',round(info['loss_left'][-1],3),'scales moved',round(info['scale_moved'][-1],3))
        del params,groups,refs;give_back(m)
    return used,{k:[round(x,5) for x in v] for k,v in info.items()}
