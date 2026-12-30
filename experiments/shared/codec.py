"""Packed CPU arrays, little-endian bit order, GPU roundtrip before scoring."""
import numpy as np
import torch
from common import require, atomic, sha

def pack(x, b):
    require(x.numel()%8==0 and 1<=b<=6 and x.dtype==torch.uint8, 'bad symbols')
    require(int(x.max())<2**b, 'code overflow')
    # Pack 8 symbols into b bytes. Work on the device in bounded tiles.
    buf=torch.empty(x.numel()//8,b,device=x.device,dtype=torch.uint8)
    xi=x.contiguous().view(-1,8)
    for i in range(0,len(buf),262144):
        z=xi[i:i+262144].long()
        word=(z << (b*torch.arange(8,device=x.device))).sum(-1)
        buf[i:i+len(z)]=(word[:,None] >> (8*torch.arange(b,device=x.device))).byte()
    return buf.cpu().numpy()

def unpack(buf,b,device,shape):
    require(buf.dtype==np.uint8 and buf.shape==(int(np.prod(shape))//8,b),'packed length')
    out=torch.empty(shape,dtype=torch.uint8,device=device)
    data=torch.as_tensor(buf,device=device)
    for i in range(0,len(data),262144):
        z=data[i:i+262144].long()
        word=(z << (8*torch.arange(b,device=device))).sum(-1)
        out.view(-1,8)[i:i+len(z)]=((word[:,None] >> (b*torch.arange(8,device=device))) & (2**b-1)).byte()
    return out

def scalar_decode(data,tag,shape,device,bits,size):
    key=tag+'.'
    scale=torch.as_tensor(data[key+'s'],device=device)
    z=torch.as_tensor(data[key+'z'],device=device)
    require(scale.shape==z.shape==(shape[0],shape[1]//size) and
            bool((scale>0).all() & (z<2**bits).all()),'bad scalar metadata')
    q=unpack(data[key+'q'],bits,device,shape).view(*scale.shape,size)
    return ((q.float()-z[...,None])*scale[...,None]).reshape(shape)

def scalar_encode(dst,tag,w,s,z,bits,size):
    q=(w.float().view(*s.shape,size)/s[...,None]).round()+z[...,None]
    require(bool(((q>=0)&(q<2**bits)).all()),'not on integer grid')
    dst[tag+'.s']=s.float().cpu().numpy()
    dst[tag+'.z']=z.byte().cpu().numpy()
    dst[tag+'.q']=pack(q.byte(),bits)
    decoded=scalar_decode(dst,tag,w.shape,w.device,bits,size)
    require(torch.equal(decoded,w.float()),'scalar roundtrip')

def payload(data):
    return sum(v.nbytes for v in data.values())

def dump(path,data):
    def emit(tmp):
        with tmp.open('wb') as f:np.savez(f,**data)
    atomic(path,emit)
    return dict(sha=sha(path),bytes=payload(data))

def read(path,receipt):
    require(sha(path)==receipt['sha'],'Damaged weights '+str(path))
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
