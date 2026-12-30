"""python run.py prepare|check|run|status|export. One subprocess per job, locked files, safe to resume.

prepare  CPU only: all prompts
check    BF16 of the four models on every question, then stop
run      everything: BF16, one W2F run again, the 66 runs, the 4 layer studies. A model whose BF16 fails the gate on a task is left out there"""
import argparse,importlib.metadata,os,platform,subprocess,sys,time,zipfile
from common import BASE,sha,require,save,load,log,atomic,lock,digest,encode
from design import C,T,MODELS,WORK,plan,layer_plan,job,layer_job,sizes,layer_sizes,check_lock,read_job,validate,check_weights,identity
from report import report,progress,gates,usable,TABLES

META=('protocol.json','data/split.jsonl','data/manifest.json','data/cal-codes.json','old/receipts.json')
ZIP='reports-w2g.zip'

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

def names(folder,uid):
    """Files of the finished run: four BF16 jobs, the repeat, every planned run, the layer studies."""
    use=usable(gates(folder,uid))
    return ['bf16-'+f for f in MODELS]+['repeat']+[job(*k) for k in plan(use)]+[layer_job(*k) for k in layer_plan(use)]

def paths(folder,uid):
    return ['lock.json','inputs/receipt.json','inputs/formats.json']+['jobs/'+n+e for n in names(folder,uid) for e in ('.json','.npz')]+['tables/'+n for n in TABLES]

def export(folder):
    uid=check_lock(folder)
    report(folder)
    dst=folder/ZIP
    def writer(tmp):
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for k in paths(folder,uid):z.write(folder/k,k)
            for k in META:z.write(BASE/k,k)
        with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Bad output archive')
    atomic(dst,writer)
    atomic(dst.with_suffix('.zip.sha256'),lambda t:t.write_bytes((sha(dst)+'  '+dst.name+'\n').encode('ascii')))
    log('Exported',dst,sha(dst))

def status(folder):
    every=[job(*k) for k in plan()]+[layer_job(*k) for k in layer_plan()]
    log(folder,sum((folder/f'jobs/{n}.json').is_file() for n in every),'of',len(every),'runs done')
    if (folder/'state.json').is_file():log(load(folder/'state.json'))
    if (folder/'tables/summary.txt').is_file():log((folder/'tables/summary.txt').read_text(encoding='utf8'))
    elif (folder/'lock.json').is_file():
        for line in progress(folder):log(line)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['status','data','prepare','check','run','export','worker'])
    p.add_argument('--index',type=int)
    p.add_argument('--layers',type=int)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--bf16',choices=MODELS)
    a=p.parse_args()
    folder=WORK
    if a.cmd=='status':return status(folder)
    if a.cmd=='data':return validate()
    if a.cmd=='worker':
        uid=check_lock(folder)
        require(env()==load(folder/'lock.json')['env'],'Changed environment')
        import worker
        if a.bf16:return worker.run_bf16(folder,a.bf16,uid)
        if a.repeat:return worker.run_repeat(folder,uid)
        return worker.run_job(folder,plan()[a.index],uid) if a.layers is None else worker.run_layers(folder,*layer_plan()[a.layers],uid)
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
    def do(name,extra,rows=None):
        try:
            if not (folder/f'jobs/{name}.json').exists():
                state('running',name)
                log('Starting',name)
                subprocess.run([sys.executable,'-B','-u',str(BASE/'run.py'),'worker',*extra],cwd=BASE,check=True)
            meta=read_job(folder,name,uid,rows)[0] if rows else load(folder/f'jobs/{name}.json')
            require(meta['uid']==uid,'Receipt of another run '+name)
            log('Checked',name,round(meta['seconds']),'s',round(meta['peak_mib']/1024,2),'GiB peak')
        except (Exception,KeyboardInterrupt):
            state('interrupted',name)
            raise
    for f in MODELS:do('bf16-'+f,['--bf16',f],sizes())
    g=gates(folder,uid);use=usable(g)
    for f in MODELS:log('BF16',f,{t:{k:round(v,1) if isinstance(v,float) else v for k,v in x.items()} for t,x in g[f].items()})
    if a.cmd=='run':
        do('repeat',['--repeat'])
        for k in plan(use):do(job(*k),['--index',str(plan().index(k))],sizes())
        for k in layer_plan(use):do(layer_job(*k),['--layers',str(layer_plan().index(k))],layer_sizes())
        state('report')
        export(folder)
    state('complete '+a.cmd)
    log('Completed',a.cmd)

if __name__=='__main__':main()
