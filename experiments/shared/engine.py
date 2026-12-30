"""PTQ for dense Qwen3 and Mistral. Evaluation uses simulated weights in the source dtype."""
import torch
import torch.nn.functional as F
import hashlib
import time
from common import require, log
from net import inputs, batches, pad_batch
from solver import hessian, dirs, inverse_factor, gptq, rtn, Blocks

GROUPS = (("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"),
          ("self_attn.o_proj",),("mlp.gate_proj","mlp.up_proj"),("mlp.down_proj",))


def hidden_batches(m,rows,pad,bs,flat=None):
    from transformers.masking_utils import create_causal_mask
    dev=m.get_input_embeddings().weight.device
    require(not getattr(m.model,'has_sliding_layers',False),'Expected full attention at every layer')
    result=[]
    for b in batches(inputs(rows) if flat is None else flat,bs):
        ids,n=pad_batch(b,pad,dev)
        x=m.model.embed_tokens(ids)
        # Match MistralModel/Qwen3Model in Transformers 4.57.3. Even without a
        # padding mask the native forward may pass a 4-D causal mask. Omitting
        # it changes GQA expansion and the SDPA kernel used during calibration.
        cache_pos=torch.arange(0,x.shape[1],device=dev)
        pos=cache_pos.unsqueeze(0)
        causal=create_causal_mask(config=m.model.config,input_embeds=x,attention_mask=None,
            cache_position=cache_pos,past_key_values=None,position_ids=pos)
        arguments=dict(attention_mask=causal,position_ids=pos,cache_position=cache_pos,
                       position_embeddings=m.model.rotary_emb(x,pos),past_key_values=None,use_cache=False)
        result.append((x,n,arguments))
    return result


def run_layer(block, batch):
    x,n,arguments=batch
    return block(x,**arguments),n,arguments


def taps(block,batch):
    xs={}
    def capture(name):
        def get(_m,args):
            xs[name]=args[0]
        return get
    handles=[block.get_submodule(names[0]).register_forward_pre_hook(capture(names[0]))
             for names in GROUPS]
    try:
        after=run_layer(block,batch)
    finally:
        for h in handles:
            h.remove()
    return after,xs


def stats(block,streams,kind,limit=512):
    """Collect stats for one block with a fixed prefix. Share QKV and gate/up inputs."""
    grams,means,counts,z,examples={},{},{},{},{}
    following=[]
    quota=max(1,(limit+len(streams)-1)//max(1,len(streams)))
    for batch in streams:
        after,features=taps(block,batch)
        if kind=="probe":
            following.append(after)
        n=batch[1]
        mask=(torch.arange(batch[0].shape[1],device=n.device)[None,:]<n[:,None])
        for key,x in features.items():
            last=x[torch.arange(len(n),device=n.device),n-1]
            z.setdefault(key,[]).append(last.float())
            if kind=="probe":
                continue
            if kind=="GPTQ":
                flat=(x*mask.unsqueeze(-1)).flatten(0,1).float()
                # Number of valid tokens, not padded positions or minibatches.
                if key not in grams:
                    grams[key]=flat.T@flat
                else:
                    grams[key].addmm_(flat.T,flat)
                counts[key]=counts.get(key,0)+mask.sum()
            elif kind=="AWQ":
                flat=x[mask].float()
                means[key]=means.get(key,0)+flat.abs().sum(0)
                counts[key]=counts.get(key,0)+len(flat)
                stride=max(1,len(flat)//quota)
                examples.setdefault(key,[]).append(flat[::stride][:quota].clone())
    return (following,{k:torch.cat(v) for k,v in z.items()},
            {k:v.div_(counts[k]) for k,v in grams.items()},
            {k:v/counts[k] for k,v in means.items()},
            {k:torch.cat(v)[:limit] for k,v in examples.items()})



def hash_tensor(h,x):
    h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().data)

@torch.inference_mode()
def parity(m,rows,pad):
    # Compare all true tokens of a mixed-length batch, including after PTQ.
    ids,n=pad_batch(inputs(rows[:2]),pad,m.get_input_embeddings().weight.device)
    native={}
    def inspect(_module,args,kwargs):
        native.update(kwargs)
    handle=m.model.layers[0].register_forward_pre_hook(inspect,with_kwargs=True)
    try:
        expected=m.model(input_ids=ids,use_cache=False).last_hidden_state
    finally:
        handle.remove()
    batch=hidden_batches(m,rows[:2],pad,4)[0]
    for key in ('attention_mask','position_ids','cache_position','position_embeddings'):
        torch.testing.assert_close(batch[2][key],native[key],rtol=0,atol=0,
            msg=lambda detail:f'Native decoder input differs: {key}. {detail}')
    for block in m.model.layers:batch=run_layer(block,batch)
    got=m.model.norm(batch[0])
    mask=torch.arange(ids.shape[1],device=ids.device)[None,:]<n[:,None]
    count=int(mask.sum())
    desc=(m.config.model_type,str(got.dtype),count,
          None if native['attention_mask'] is None else tuple(native['attention_mask'].shape))
    require(torch.isfinite(expected[mask]).all().item(),'Nonfinite reference hidden state')
    try:
        torch.testing.assert_close(got[mask],expected[mask],rtol=0,atol=0)
    except AssertionError:
        repeat=m.model(input_ids=ids,use_cache=False).last_hidden_state
        log('Parity FAILED',*desc,'native vs native mismatched elements',
            int((repeat[mask]!=expected[mask]).sum()),'of',expected[mask].numel())
        raise
    log('Parity OK',*desc)
    return count

