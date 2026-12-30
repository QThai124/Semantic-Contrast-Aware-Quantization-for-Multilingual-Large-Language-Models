"""python run.py run|status|export|data. One subprocess per job, locked files, safe to resume.

run      BF16 of both models first (must give back W2G's answers in this environment), then every run of the plan"""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,MODELS,WORK,plan,job,names,check_lock,read_job,validate,check_inputs,check_weights,outside,identity
from report import report,TABLES

ZIP='reports-w2j.zip'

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

def paths():return ['lock.json','inputs/formats.json']+['jobs/'+n+e for n in names() for e in ('.json','.npz')]+['tables/'+n for n in TABLES]

def export(folder):
    check_lock(folder)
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
    log(folder,sum((folder/f'jobs/{n}.json').is_file() for n in names()),'of',len(names()),'jobs done')
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    if (folder/'tables/summary.txt').is_file():log((folder/'tables/summary.txt').read_text(encoding='utf8'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','run','export','worker','tool'])
    p.add_argument('--name',choices=names())
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':validate();return check_inputs()
    if a.cmd in ('worker','tool'):
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        if a.name.startswith('bf16-'):return worker.run_bf16(folder,a.name[5:],uid)
        key=next(k for k in plan() if job(*k)==a.name)
        return worker.run_tool(folder,key) if a.cmd=='tool' else worker.run_job(folder,key,uid)
    validate()
    if a.cmd=='export':return export(folder)
    check_inputs()
    atomic(folder/'inputs/formats.json',lambda t:t.write_bytes(outside(C['formats']).read_bytes()))
    check_weights()
    payload=dict(files=identity(),protocol=C,env=env())
    uid=digest(encode(payload))
    lock(folder/'lock.json',dict(id=uid,**payload))
    log('Run lock',uid)
    def state(stage,name=''):save(folder/'state.json',dict(stage=stage,job=name,utc_epoch=time.time()))
    for name in names():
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
    state('report')
    export(folder)
    state('complete run')
    log('Completed run')

if __name__=='__main__':main()
