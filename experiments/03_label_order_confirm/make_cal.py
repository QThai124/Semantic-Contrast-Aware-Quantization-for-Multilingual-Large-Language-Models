"""Rewrite the label code inside the frozen calibration prompts. Only the code table changes: same text, same length, no tokenizer.

python make_cal.py          verify the shipped files against a fresh rebuild
python make_cal.py --write  create them (done once, before any run)"""
import sys
from common import BASE,sha,require,load,records,lines,save

C=load(BASE/'protocol.json')
CODES=C['primary_views']
CYCLE=C['cycle']

def tables(f):
    """Token prefix up to the end of the code table, per code. Checked on every dev prompt, EN and VI."""
    D=BASE/'data'/f
    rows={v:records(D/f'dev-{v}.jsonl') for v in CODES}
    first={v:rows[v][0]['ids'][0] for v in CODES}
    end=1+max(i for i in range(len(first['012'])) if len({first[v][i] for v in CODES})>1)
    out={v:first[v][:end] for v in CODES}
    for v in CODES:
        for a,b in zip(rows['012'],rows[v],strict=True):
            for x,z in zip(a['ids'],b['ids'],strict=True):
                require(z[:end]==out[v] and z[end:]==x[end:],f'{f}: code {v} changes more than the table')
    require(len({tuple(x) for x in out.values()})==6,'Code tables')
    return out

def build(f,seed,heads):
    """Premise i gets the code CYCLE[i%3], in the frozen premise order. Same rule as CYC in W2C."""
    out=[];n=len(heads['012'])
    for i,r in enumerate(records(BASE/f'data/{f}/cal{seed}-012.jsonl')):
        code=CYCLE[(i//3)%3]
        require(all(x[:n]==heads['012'] for x in r['ids']),'Unexpected calibration prompt')
        out.append(dict(id=r['id'],code=code,ids=[heads[code]+x[n:] for x in r['ids']]))
    return out

def main(write):
    receipt={}
    for f in ('mistral','qwen'):
        heads=tables(f)
        for s in C['seeds']:
            rows=build(f,s,heads);p=BASE/f'data/{f}/cal{s}-CYC.jsonl'
            if write:lines(p,rows)
            require(records(p)==rows,'Rebuilt calibration set differs: '+p.name)
            receipt[f'{f}/{p.name}']=dict(sha=sha(p),prompts=2*len(rows),premises={c:sum(r['code']==c for r in rows)//3 for c in CYCLE},
                changed_tokens=sum(x!=y for r,o in zip(rows,records(BASE/f'data/{f}/cal{s}-012.jsonl'),strict=True) for a,b in zip(r['ids'],o['ids'],strict=True) for x,y in zip(a,b,strict=True)),
                tokens=sum(len(a) for r in rows for a in r['ids']))
    if write:save(BASE/'data/cal-codes.json',receipt)
    require(load(BASE/'data/cal-codes.json')==receipt,'Calibration receipt differs')
    return receipt

if __name__=='__main__':
    for k,v in main('--write' in sys.argv).items():print(k,v)
