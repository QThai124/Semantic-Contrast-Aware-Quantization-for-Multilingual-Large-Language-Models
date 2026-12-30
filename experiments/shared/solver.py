"""GPTQ groupwise affine solver. FP32 computation, simulated dequantized weights."""
import torch
from common import require


def dirs(z, mode, permutation=None):
    # Rows arrive in premise -> hypothesis (E,N,C) -> language (EN,VI) order.
    z = z.float().reshape(-1,3,2,z.shape[-1])
    if mode=="last":
        return z.transpose(1,2).reshape(-1,z.shape[-1])
    if mode=="cycle_vi":
        z=torch.stack((z[:,:,0],z[:,:,1].roll(-1,dims=1)),dim=2)
        mode="paired"
    d = torch.stack((z[:,0]-z[:,1], z[:,0]-z[:,2], z[:,1]-z[:,2]),dim=2)
    if mode=="separate":
        return d.reshape(-1,z.shape[-1])
    require(mode in ("paired","shuffled"),"Bad contrast mode")
    other = d[:,1] if mode=="paired" else d[permutation,1]
    return ((d[:,0]+other)*.5).flatten(0,1)


def hessian(g, z, mode, lam, perm=None, weights=None):
    """Equal trace normalization, before damping. G is the per-token Gram."""
    require(0<=lam<1, "Invalid mixture")
    t = g.trace()
    require(torch.isfinite(t).item() and t.item()>0,"Invalid calibration Gram")
    if mode=="standard" or lam==0:
        return g, {"mix_applied":False,"trace":t.item()}
    if mode=="shuffled":
        require(perm is not None and len(perm)*6==len(z),"Missing shuffled alignment")
    if weights is not None:
        require(mode=="weighted" and weights.shape==(len(z)//2,2) and len(z)%2==0,
                "Expected one weight per hypothesis and language")
        v=weights.reshape(-1,1)
        d=z*v.sqrt()
        c=(d.T@d)/v.sum()
    else:
        d=dirs(z,mode,perm)
        c=d.T @ d / len(d)
    tc = c.trace()
    require(torch.isfinite(tc).item(),"Nonfinite contrast trace")
    ratio = (tc/t).item()
    info = dict(trace=t.item(),relative_contrast=ratio,mix_applied=ratio>1e-6)
    if not info["mix_applied"]:
        return g, info
    return torch.add(g*(1-lam), c, alpha=lam/ratio), info


def inverse_factor(g, damping):
    h = g.clone()
    h.diagonal().add_(g.diagonal().mean()*damping)
    # Compute U with U.T @ U = inv(H). Avoid directly inverting H.
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True)


def grid(w,bits,size):
    groups = w.float().reshape(w.shape[0],-1,size)
    lo = groups.amin(-1).clamp(max=0)
    hi = groups.amax(-1).clamp(min=0)
    top = (1<<bits)-1
    scale = torch.where(hi>lo,(hi-lo)/top,1.)
    zero = (-lo/scale).round().clamp_(0,top)
    return scale,zero


def rtn(w,bits,size):
    s,z = grid(w,bits,size)
    q = w.float().reshape(*s.shape,size)/s.unsqueeze(-1)
    return ((q.round_()+z.unsqueeze(-1)).clamp_(0,(1<<bits)-1)
            .sub_(z.unsqueeze(-1)).mul_(s.unsqueeze(-1)).reshape_as(w))


def solve_block(w,u,s,z,top):
    # One block == one affine group. Future columns in this group get updates now.
    work = w.clone()
    out, err = torch.empty_like(work), torch.empty_like(work)
    for i in range(work.shape[1]):
        original = work[:,i]
        q = ((original/s).round()+z).clamp_(0,top).sub_(z).mul_(s)
        e = (original-q)/u[i,i]
        out[:,i].copy_(q)
        err[:,i].copy_(e)
        work[:,i+1:].addcmul_(e[:,None],u[i,i+1:][None,:],value=-1.)
    return out,err


class Blocks:
    """Reuse CUDA graphs within a PTQ job. Identical eager implementation on CPU."""
    def __init__(self, graphs=True):
        self.graphs = graphs
        self.cache = {}

    def __call__(self,w,u,s,z,top):
        if not self.graphs or not w.is_cuda:
            return solve_block(w,u,s,z,top)
        key = (w.shape,top,w.device)
        if key not in self.cache:
            args = [v.contiguous().clone() for v in (w,u,s,z)]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    solve_block(*args,top)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                result = solve_block(*args,top)
            self.cache[key] = (args,graph,result)
        args,graph,result = self.cache[key]
        for target,source in zip(args,(w,u,s,z)):
            target.copy_(source)
        graph.replay()
        return result


def gptq(w, u, bits, size, blocks):
    require(w.shape[1]%size==0 and bits in (2,3,4,8), "Incompatible group or bits")
    # Fixed grids from original W, also used by RTN. No act-order.
    work = w.float().clone()
    s,z = grid(work,bits,size)
    for j in range(s.shape[1]):
        start,end = j*size,(j+1)*size
        out,err = blocks(work[:,start:end],u[start:end,start:end],s[:,j],z[:,j],(1<<bits)-1)
        work[:,start:end].copy_(out)
        if end < work.shape[1]:
            work[:,end:].addmm_(err,u[start:end,end:],alpha=-1.)
    require(torch.isfinite(work).all().item(),"GPTQ produced non-finite weights")
    return work
