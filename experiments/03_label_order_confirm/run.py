"""python run.py check|run|status|export. One subprocess per job, locked files, safe to resume."""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,T,FAMS,WORK,CAL,plan,job,check_lock,read_job,validate,check_teachers,identity
from report import report,progress,TABLES

META=('protocol.json','data/split.jsonl','data/manifest.json','data/cal-codes.json','old/receipts.json')
ZIP='reports-w2d.zip'

def env():
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA and BF16 required')
    want=load(BASE/'qwen.json')['versions']
    found={k:importlib.metadata.version(k) for k in want}
    require(want==found,'Reuse the V1 environment. Found '+str(found))
    free=torch.cuda.mem_get_info()[0]/2**30
    log(torch.cuda.get_device_name(),round(free,2),'GiB free')
    require(free>=C['min_free_gib'],f"Need {C['min_free_gib']} GiB free. Stop competing jobs first.")
    return dict(versions=found,cuda=torch.version.cuda,python=platform.python_version(),gpu=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES','0'))

def tasks():
    return [('anchor-'+f,['--anchor',f]) for f in FAMS]+[('repeat-gptq',['--repeat'])]+[(job(*k),['--index',str(i)]) for i,k in enumerate(plan())]

def views(name):
    return ['012','210',*CAL] if name.startswith('anchor') else ['012','210','cal'] if name=='repeat-gptq' else C['views']+['cal']

def paths():
    return ['lock.json']+['jobs/'+n+e for n,_ in tasks() for e in ('.json','.npz')]+['tables/'+n for n in TABLES]

def export(folder):
    report(folder)
    dst=folder/ZIP
    def writer(tmp):
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for k in paths():z.write(folder/k,k)
            for k in META:z.write(BASE/k,k)
        with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Bad output archive')
    atomic(dst,writer)
    atomic(dst.with_suffix('.zip.sha256'),lambda t:t.write_bytes((sha(dst)+'  '+dst.name+'\n').encode('ascii')))
    log('Exported',dst,sha(dst))

def status(folder):
    names=[n for n,_ in tasks()]
    left=[n for n in names if not (folder/'jobs'/(n+'.json')).is_file()]
    log(folder,len(names)-len(left),'of',len(names),'done (3 checks + 10 runs). Next:',left[:2])
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    if (folder/'tables/summary.txt').is_file():log((folder/'tables/summary.txt').read_text(encoding='utf8'))
    elif (folder/'lock.json').is_file():
        for line in progress(folder):log(line)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','check','run','export','worker'])
    p.add_argument('--index',type=int)
    p.add_argument('--anchor',choices=FAMS)
    p.add_argument('--repeat',action='store_true')
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':return validate()
    if a.cmd=='worker':
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        if a.anchor:return worker.run_anchor(folder,a.anchor,uid)
        return worker.run_repro(folder,uid) if a.repeat else worker.run_job(folder,plan()[a.index],uid)
    validate()
    if a.cmd=='export':
        check_lock(folder)
        return export(folder)
    check_teachers()
    folder.mkdir(exist_ok=True,parents=True)
    payload=dict(files=identity(),protocol=C,teachers=T,env=env())
    uid=digest(encode(payload))
    lock(folder/'lock.json',dict(id=uid,**payload))
    log('Run lock',uid)
    def state(stage,name=''):save(folder/'state.json',dict(stage=stage,job=name,utc_epoch=time.time()))
    todo=tasks()
    for i,(name,extra) in enumerate(todo):
        if a.cmd=='check' and not name.startswith('anchor'):break
        try:
            if not (folder/'jobs'/(name+'.json')).exists():
                state('running',name)
                log('Starting',i+1,'/',len(todo),name)
                subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'worker',*extra],cwd=BASE,check=True)
            meta,_=read_job(folder,name,uid,views(name))
            log('Checked',name,round(meta['seconds']),'s',round(meta['peak_mib']/1024,2),'GiB peak')
        except (Exception,KeyboardInterrupt):
            state('interrupted',name)
            raise
    if a.cmd=='run':
        state('report')
        export(folder)
    state('complete '+a.cmd)
    log('Completed',a.cmd)

if __name__=='__main__':main()
