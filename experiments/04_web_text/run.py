"""python run.py prepare|text|check|run|status|export. One subprocess per job, locked files, safe to resume.

prepare  CPU only: new answer symbols      text  CPU only: C4 windows, also while a run is active
check    BF16 on the new labels, then stop
run      everything. Without the C4 windows it stops after the 8 label-code runs and continues when called again."""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,T,FAMS,WORK,plan,job,job_views,new_views,check_lock,read_job,validate,check_teachers,identity
from report import report,progress,choose_format,TABLES

META=('protocol.json','data/split.jsonl','data/manifest.json','data/cal-codes.json','old/receipts.json')
ZIP='reports-w2e.zip'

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

def tasks(fmt):
    return [(job(*k),['--index',str(i),'--format',fmt]) for i,k in enumerate(plan())]

def names(folder):
    """Files of the finished run: every BF16 check that was made, then the 16 runs."""
    checks=[f'bf16-{f}-{k}' for k in C['formats'] for f in FAMS if (folder/f'jobs/bf16-{f}-{k}.json').is_file()]
    return checks+[job(*k) for k in plan()]

def paths(folder):
    return ['lock.json','inputs/receipt.json','inputs/formats.json','inputs/text/receipt.json']+['jobs/'+n+e for n in names(folder) for e in ('.json','.npz')]+['tables/'+n for n in TABLES]

def export(folder):
    report(folder)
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
    done=[job(*k) for k in plan() if (folder/'jobs'/(job(*k)+'.json')).is_file()]
    log(folder,len(done),'of 16 runs done')
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    if (folder/'tables/summary.txt').is_file():log((folder/'tables/summary.txt').read_text(encoding='utf8'))
    elif (folder/'lock.json').is_file():
        for line in progress(folder):log(line)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','prepare','text','check','run','export','worker'])
    p.add_argument('--index',type=int)
    p.add_argument('--bf16',choices=FAMS)
    p.add_argument('--format',choices=tuple(C['formats']))
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':return validate()
    if a.cmd=='worker':
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        return worker.run_bf16(folder,a.bf16,a.format,uid) if a.bf16 else worker.run_job(folder,plan()[a.index],a.format,uid)
    validate()
    if a.cmd=='export':
        check_lock(folder)
        return export(folder)
    import prepare
    if a.cmd=='prepare':return log('Label inputs ready',prepare.prepare_labels(folder))
    if a.cmd=='text':return log('Text inputs ready',prepare.prepare_text(folder))
    inputs=prepare.check_labels(folder)
    check_teachers()
    payload=dict(files=identity(),protocol=C,teachers=T,inputs=inputs,env=env())
    uid=digest(encode(payload))
    lock(folder/'lock.json',dict(id=uid,**payload))
    log('Run lock',uid)
    def state(stage,name=''):save(folder/'state.json',dict(stage=stage,job=name,utc_epoch=time.time()))
    def do(name,extra,views):
        try:
            if not (folder/'jobs'/(name+'.json')).exists():
                state('running',name)
                log('Starting',name)
                subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'worker',*extra],cwd=BASE,check=True)
            meta,_=read_job(folder,name,uid,views)
            log('Checked',name,round(meta['seconds']),'s',round(meta['peak_mib']/1024,2),'GiB peak')
        except (Exception,KeyboardInterrupt):
            state('interrupted',name)
            raise
    for k in C['formats']:
        for f in FAMS:do(f'bf16-{f}-{k}',['--bf16',f,'--format',k],['012','210',*new_views(k)])
        fmt,seen=choose_format(folder,uid)
        log('BF16 on new labels',seen,'chosen',fmt)
        if fmt:break
    if not fmt:
        state('stopped: BF16 cannot read the new labels')
        log('Stopped before the 16 runs. BF16 is below',C['format_min_BF16'],'on every new label format.')
        return
    if a.cmd=='run':
        for (name,extra),k in zip(tasks(fmt),plan(),strict=True):
            if k[3]=='TEXT' and not (folder/'inputs/text/receipt.json').is_file():
                state('waiting for text')
                log('Waiting for text: the label-code runs are done. Run the text step, then run again.')
                return
            do(name,extra,job_views(k[3],fmt))
        state('report')
        export(folder)
    state('complete '+a.cmd)
    log('Completed',a.cmd)

if __name__=='__main__':main()
