"""Rewrite the label code inside the frozen calibration prompts. Only the code table changes: same text, same length, no tokenizer.

python make_cal.py          verify the shipped files against a fresh rebuild
python make_cal.py --write  create them (done once, before any run)"""
import sys
from common import BASE,sha,require,load,records,lines,save

D=BASE/'data/mistral'
CODES=('012','021','102','120','201','210')
CYCLE=('012','120','201')
PREMISE=[781,29521,2337,1632,29515]     # newline + "Premise:", the first tokens after the code table

def tables():
    """Token prefix up to the end of the code table, per code. Checked on every dev prompt, EN and VI."""
    base=records(D/'dev-012.jsonl')
    first=base[0]['ids'][0]
    end=next(i for i in range(len(first)) if first[i:i+5]==PREMISE)
    out={}
    for v in CODES:
        rows=records(D/f'dev-{v}.jsonl')
        head=rows[0]['ids'][0][:end]
        for a,b in zip(base,rows,strict=True):
            for x,z in zip(a['ids'],b['ids'],strict=True):
                require(z[:end]==head and z[end:]==x[end:] and x[end:end+5]==PREMISE,'Code '+v+' changes more than the table')
        out[v]=head
    require(len({tuple(x) for x in out.values()})==6 and len({len(x) for x in out.values()})==1,'Code tables')
    return out

def build(seed,name,heads):
    """K210 uses code 210 for all premises. CYC gives premise i the code CYCLE[i%3], in the frozen premise order."""
    out=[]
    for i,r in enumerate(records(D/f'cal{seed}-012.jsonl')):
        code='210' if name=='K210' else CYCLE[(i//3)%3]
        n=len(heads['012'])
        require(all(x[:n]==heads['012'] for x in r['ids']),'Unexpected calibration prompt')
        out.append(dict(id=r['id'],code=code,ids=[heads[code]+x[n:] for x in r['ids']]))
    return out

def main(write):
    heads=tables()
    receipt={}
    for s in (2609,2621):
        for k in ('K210','CYC'):
            rows=build(s,k,heads);p=D/f'cal{s}-{k}.jsonl'
            if write:lines(p,rows)
            require(records(p)==rows,'Rebuilt calibration set differs: '+p.name)
            receipt[p.name]=dict(sha=sha(p),prompts=2*len(rows),premises={c:sum(r['code']==c for r in rows)//3 for c in CYCLE+('210',)},
                changed_tokens=sum(x!=y for r,o in zip(rows,records(D/f'cal{s}-012.jsonl'),strict=True) for a,b in zip(r['ids'],o['ids'],strict=True) for x,y in zip(a,b,strict=True)),
                tokens=sum(len(a) for r in rows for a in r['ids']))
    if write:save(BASE/'data/cal-codes.json',receipt)
    require(load(BASE/'data/cal-codes.json')==receipt,'Calibration receipt differs')
    return receipt

if __name__=='__main__':
    for k,v in main('--write' in sys.argv).items():print(k,v)
