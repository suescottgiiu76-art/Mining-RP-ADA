"""Durable two-stage local CUDA queue, verified ZIP between stages."""
import msvcrt
import subprocess
import traceback
from common import *
from control import active,boundary,process_started
from design import PLAN,DELIVERY,init,verify,run_path

def state(label,phase,**fields):
    js(RUN/'流水线状态.json',dict(state=label,stage=phase,time=time.time(),**fields))

def call(script,args,log):
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
             TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as fh:
        result=subprocess.run([sys.executable,'-B','-X','utf8',str(CODE/script),*args],cwd=CODE,env=env,
                              stdout=fh,stderr=subprocess.STDOUT)
    return result.returncode

def wait_gpu(need,stage,current):
    while True:
        boundary(dict(stage='wait_gpu',run=current,saved=True))
        result=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                       text=True,timeout=12)
        free=int(result.splitlines()[0])
        if free>=need:return
        state('waiting_for_GPU_memory',stage,current=current,message=f'可用显存 {free} MiB，等待 {need} MiB')
        time.sleep(10)

def read_or(path,default):
    return load(path) if path.is_file() else default

def mark(path,key,value):
    current=read_or(path,{})
    current[key]=value
    js(path,current)

def status_done(job,path):
    result=load(path/'完成.json')
    assert result['logical_steps']==job['steps']==result['optimizer_updates']
    assert result['student_sha256']==sha(path/'末轮学生.pt')
    assert result['resume_sha256']==sha(path/'恢复.pt')
    return result

def train(job,n,total):
    stage=job['stage'];identifier=job['id'];out=run_path(job)
    if (out/'完成.json').is_file():
        return status_done(job,out)
    if active(read_or(out/'工作进程.json',{})):
        raise RuntimeError(f'该任务仍有工作进程 {identifier}')
    gui=f'T{stage} · {n}/{total} · {identifier}'
    if job['query']:
        state('acquiring',stage,current=identifier,message=gui)
        wait_gpu(4000,stage,identifier)
        log=out/f'选块_{time.time_ns()}.log'
        if call('acquire.py',[identifier],log):
            raise RuntimeError(log.read_text(encoding='utf-8',errors='replace')[-2500:])
    for i,free in enumerate((7200,7500,7800)):
        wait_gpu(free,stage,identifier)
        state('running',stage,current=identifier,message=gui)
        log=out/f'控制台_{time.time_ns()}.log'
        rc=call('worker.py',[identifier],log)
        js(out/f'执行尝试_{time.time_ns()}.json',dict(returncode=rc,log=str(log)))
        if rc==0:return status_done(job,out)
        tail=log.read_text(encoding='utf-8',errors='replace')[-4500:]
        if i==2 or not any(term in tail.lower() for term in ('out of memory','winerror 5')):
            raise RuntimeError(tail)
        time.sleep(8)

def probe(model,method,stage):
    from design import build_job
    sample=build_job(0,'MineCan','HLJ' if method=='RP-ADA' else 'MineCan',20261111,method,model=model)
    path=RUN/'预检'/sample['id']
    evidence=path/'短跑结果.json'
    if not evidence.is_file():
        wait_gpu(7350,stage,'preflight')
        state('probing',stage,message=f'12 批 CUDA 短跑 · {model} {method}')
        log=path/f'短跑_{time.time_ns()}.log'
        if call('worker.py',[f'probe:{model}:{method}'],log):
            raise RuntimeError(log.read_text(encoding='utf-8',errors='replace')[-4500:])
    info=load(evidence)
    assert info['steps']==12 and info['finite'] and info['batch']==16

def step(script,stage,label):
    work=RUN/f'Stage{stage}'
    boundary(dict(stage=label,saved=True))
    state(label,stage,message=f'阶段{stage} · {script}')
    if call(script,[str(stage)],work/f'{script}.log'):
        raise RuntimeError(f'{script} failed, see {work/f"{script}.log"}')

def main():
    js(RUN/'队列进程.json',dict(pid=os.getpid(),started=process_started()))
    init()
    options=verify()
    plan=options['jobs']
    index=RUN/'训练完成索引.json'
    exceptions=RUN/'阶段异常索引.json'
    for stage in (1,2):
        work=RUN/f'Stage{stage}'
        work.mkdir(exist_ok=True)
        receipt=work/'交付包验证.json'
        if receipt.is_file():
            check=load(receipt)
            assert check['all_members_sha256_verified']
            for p in check['selected']:assert sha(p['path'])==p['sha256']
            continue
        jobs=[j for j in plan if j['stage']==stage]
        js(RUN/'训练计划.json',dict(phase=f'阶段{stage} · 固定测试矩阵',jobs=jobs))
        js(RUN/'交付包验证.json',dict(stage=stage,all_members_sha256_verified=False,selected=[]))
        state('preparing',stage,message=f'阶段{stage} 准备完成，串行运行')
        if stage==1:
            probe('b0','S0',1);probe('b0','RP-ADA',1)
        cnn_checked=False
        for n,j in enumerate(jobs,1):
            identifier=j['id']
            if j['model']=='resnet50' and not cnn_checked:
                cnn_checked=True
                try:
                    probe('resnet50','S0',2);probe('resnet50','RP-ADA',2)
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower():
                        raise
                    skip=read_or(exceptions,{})
                    for spec in jobs:
                        if spec['model']=='resnet50':skip[spec['id']]='固定 batch16 的第二骨干预检 OOM，保留失败证据'
                    js(exceptions,skip)
                    js(RUN/'second_backbone_execution.json',dict(status='probe_OOM',detail=str(error)))
            if identifier in read_or(exceptions,{}):continue
            try:
                result=train(j,n,len(jobs))
            except RuntimeError as error:
                if stage==1 or 'CAPACITY ' not in str(error):
                    raise
                mark(exceptions,identifier,str(error))
                continue
            mark(index,identifier,result['logical_steps'])
        wait_gpu(4000,stage,'evaluation')
        step('evaluate.py',stage,'frozen_evaluation')
        step('reports.py',stage,'reporting')
        step('delivery.py',stage,'packaging')
        record=load(receipt)
        assert record['all_members_sha256_verified']
        state('completed',stage,message=f'阶段{stage} ZIP 已校验',archives=record['selected'])
    archives=load(RUN/'Stage1'/'交付包验证.json')['selected']+load(RUN/'Stage2'/'交付包验证.json')['selected']
    js(RUN/'交付包验证.json',dict(all_members_sha256_verified=True,selected=archives,stage=2,time=time.time()))
    state('completed',2,message='两阶段结果 ZIP 已验证',archives=archives)

if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'队列.lock').open('a+b') as lock:
        if lock.tell()==0:
            lock.write(b'0');lock.flush()
        lock.seek(0)
        try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise SystemExit('已有本阶段队列')
        try:
            main()
        except BaseException as error:
            p=read_or(RUN/'流水线状态.json',{})
            state('failed',p.get('stage'),message='流水线停止，保留失败日志和恢复点',error=repr(error),traceback=traceback.format_exc())
            raise
