"""python run.py run|status|export|data. One subprocess per job, locked files, safe to resume.

data     writes and checks every input, CPU only
run      the uncompressed model first (must give back W2N's answers), then the groups of protocol.json in their order. A group with a condition is run only if the runs before it say so"""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,WORK,GROUPS,BASIC,plan,group_runs,job,names,check_lock,read_job,validate,check_weights,identity
from prepare import prepare
from report import report,flags,TABLES

ZIP='reports-w2p.zip'

def env():
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA and BF16 required')
    found={k:importlib.metadata.version(k) for k in C['versions']}
    require(found==C['versions'],'Not the prepared environment. Found '+str({k:v for k,v in found.items() if v!=C['versions'][k]}))
    free=torch.cuda.mem_get_info()[0]/2**30
    log(torch.cuda.get_device_name(),round(free,2),'GiB free')
    require(free>=C['min_free_gib'],f"Need {C['min_free_gib']} GiB free. Stop competing jobs first.")
    return dict(versions=found,cuda=torch.version.cuda,python=platform.python_version(),gpu=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES','0'))

META=('protocol.json','old/receipts.json')
KEEP=('formats.json','four-formats.json','receipt.json')      # the prompts stay on the machine

def paths(folder):
    """Everything that belongs to a finished package."""
    return ['lock.json',*('inputs/'+n for n in KEEP)]+['jobs/'+n+e for n in names(load(folder/'tables/decision.json')['flags']) for e in ('.json','.npz')]+['tables/'+n for n in TABLES]

def export(folder):
    check_lock(folder);report(folder)
    dst=folder/ZIP
    def writer(tmp):
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for k in paths(folder):z.write(folder/k,k)
            for k in META:z.write(BASE/k,k)
        with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Bad output archive')
    atomic(dst,writer)
    atomic(dst.with_suffix('.zip.sha256'),lambda t:t.write_bytes((sha(dst)+'  '+dst.name+'\n').encode('ascii')))
    log('Exported',dst,sha(dst))

def status(folder):
    done=[n for n in names() if (folder/f'jobs/{n}.json').is_file()];log(folder,len(done),'jobs done, at most',len(names()))
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    if (folder/'tables/summary.txt').is_file():log((folder/'tables/summary.txt').read_text(encoding='utf8'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','run','export','worker','tool'])
    p.add_argument('--name',choices=names())
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':validate();return log('Inputs ready',len(prepare(folder)),'files')
    if a.cmd in ('worker','tool'):
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        if a.name==BASIC:return worker.run_bf16(folder,uid)
        key=next(k for k in plan() if job(*k)==a.name)
        return worker.run_tool(folder,key) if a.cmd=='tool' else worker.run_job(folder,key,uid)
    validate()
    if a.cmd=='export':return export(folder)
    inputs=prepare(folder)
    check_weights()
    payload=dict(files=identity(),protocol=C,env=env(),inputs=inputs)
    uid=digest(encode(payload))
    lock(folder/'lock.json',dict(id=uid,**payload))
    log('Run lock',uid)
    def state(stage,name=''):save(folder/'state.json',dict(stage=stage,job=name,utc_epoch=time.time()))
    def one(name):
        try:
            if not (folder/f'jobs/{name}.json').exists():
                state('running',name)
                log('Starting',name)
                subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'worker','--name',name],cwd=BASE,check=True)
            meta=read_job(folder,name,uid)[0]
            log('Checked',name,round(meta['seconds']),'s',round(meta['peak_mib']/1024,2),'GiB peak')
        except (Exception,KeyboardInterrupt):
            state('interrupted',name)
            raise
    one(BASIC)
    for g in GROUPS:
        go=g['when']=='always' or flags(folder,g['name'])[g['when']]
        log('Group',g['name'],'runs' if go else 'is not run, its condition does not hold')
        if go:
            for k in group_runs(g):one(job(*k))
    state('report')
    export(folder)
    state('complete run')
    log('Completed run')

if __name__=='__main__':main()
