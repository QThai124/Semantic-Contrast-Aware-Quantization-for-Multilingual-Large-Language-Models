"""python run.py prepare|run|status|export|data. One subprocess per job, locked files, safe to resume.

prepare  CPU only: all calibration sets
run      both uncompressed models and two old runs first (must give back the stored answers), then Mistral's first set of each task. The stop rule decides for each task whether the rest follows"""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,T,TASKS,WORK,plan,first_stage,runs,job,names,check_lock,read_job,validate,check_weights,identity
from report import report,first,TABLES,FIRST

META=('protocol.json','old/receipts.json')
ZIP='reports-w2o.zip'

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

def paths(folder):
    """Everything that belongs to a finished package."""
    return ['lock.json','inputs/receipt.json','inputs/formats.json']+['jobs/'+n+e for n in names(load(folder/'tables/first.json')['go']) for e in ('.json','.npz')]+['tables/'+n for n in (*FIRST,*TABLES)]

def export(folder):
    check_lock(folder);first(folder);report(folder)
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
    log(folder,sum((folder/f'jobs/{n}.json').is_file() for n in names()),'of',len(names()),'jobs done')
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    for n in ('first.txt','summary.txt'):
        if (folder/'tables'/n).is_file():log((folder/'tables'/n).read_text(encoding='utf8'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','prepare','run','export','worker'])
    p.add_argument('--name',choices=names())
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':return validate()
    if a.cmd=='worker':
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        return worker.run_bf16(folder,a.name[5:],uid) if a.name.startswith('bf16-') else worker.run_job(folder,next(k for k in plan() if job(*k)==a.name),uid)
    validate()
    if a.cmd=='export':return export(folder)
    import prepare
    if a.cmd=='prepare':return log('Inputs ready',len(prepare.prepare(folder)),'files')
    inputs=prepare.check_inputs(folder)
    check_weights()
    payload=dict(files=identity(),protocol=C,teachers=T,inputs=inputs,env=env())
    uid=digest(encode(payload))
    lock(folder/'lock.json',dict(id=uid,**payload))
    log('Run lock',uid)
    def state(stage,name=''):save(folder/'state.json',dict(stage=stage,job=name,utc_epoch=time.time()))
    keep=set(names())
    for name in names():
        if name not in keep:log('Not run, by the stop rule',name);continue
        try:
            if not (folder/f'jobs/{name}.json').exists():
                state('running',name)
                log('Starting',name)
                subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'worker','--name',name],cwd=BASE,check=True)
            meta=read_job(folder,name,uid)[0]
            log('Checked',name,round(meta['seconds']),'s',round(meta['peak_mib']/1024,2),'GiB peak')
            if name==job(*first_stage()[-1]):keep=set(names(first(folder)['go']))
        except (Exception,KeyboardInterrupt):
            state('interrupted',name)
            raise
    state('report')
    export(folder)
    state('complete run')
    log('Completed run')

if __name__=='__main__':main()
