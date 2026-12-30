"""Rebuild all tables on a CPU machine from the downloaded archive. Needs Python 3.10+ and NumPy."""
import csv,re,sys,zipfile
from pathlib import Path
import numpy as np
from common import BASE,sha,require,load,log
from design import validate,check_lock
from run import META,paths
from report import report,first

def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(map(same,a,b))
    return abs(a-b)<1e-6 if isinstance(a,float) and isinstance(b,(int,float)) else a==b

def replay(src,dest):
    require(not dest.exists(),'Use a new replay directory')
    require(sha(src)==src.with_suffix('.zip.sha256').read_text().split()[0],'SHA mismatch')
    validate()
    with zipfile.ZipFile(src) as z:
        require(sum(i.file_size for i in z.infolist())<256*2**20 and all(re.fullmatch(r'[A-Za-z0-9_./@-]+',i) and '..' not in i and not i.startswith('/') for i in z.namelist()),'Unexpected ZIP contents')
        require(z.testzip() is None,'Corrupt zip')
        for p in META:require(z.read(p)==(BASE/p).read_bytes(),'Changed input '+p)
        z.extractall(dest);check_lock(dest)
        require(sorted(z.namelist())==sorted(paths(dest)+list(META)),'Unexpected ZIP contents')
    old=dest/'as-reported'
    (dest/'tables').rename(old)
    d=first(dest);require(same(d,load(old/'first.json')),'Stop decision changed')
    if d['go']:d=report(dest);require(same(d,load(old/'decision.json')),'Decision changed')
    for p in old.glob('*.csv'):
        with p.open(encoding='utf8') as a,(dest/'tables'/p.name).open(encoding='utf8') as b:
            for u,v in zip(csv.reader(a),csv.reader(b),strict=True):
                for x,y in zip(u,v,strict=True):
                    if x!=y:np.testing.assert_allclose(float(x),float(y),rtol=1e-8,atol=1e-8)
    log('Verified from raw logits',dest)
    return d

if __name__=='__main__':replay(Path(sys.argv[1]),Path(sys.argv[2]))
