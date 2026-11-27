"""Freeze the final epoch of every eligible job; predict the whole wave before scoring."""
import math
import torch
from common import *
from control import boundary
from design import DOMAINS, PLAN, run_path
from models import make_model
import evaluate_all as evaluation
from train import setup, metrics
evaluation.js=js

ROLE='fixed_epoch20_student'

def rows_for(job):
    if job['method']!='S0':
        return [(job['target'],job['method'])]
    if job['model']=='b0':
        return [(t,'Oracle' if t==job['source'] else 'S0') for t in DOMAINS]
    return [(t,'S0') for t in ('HLJ','CUG') if job['source']=='MineCan'] or [('MineCan','S0')]

def record_jobs(stage):
    exceptions=load(RUN/'阶段异常索引.json') if (RUN/'阶段异常索引.json').exists() else {}
    admitted=[]
    for job in load(PLAN)['jobs']:
        if job['stage']!=stage or job['id'] in exceptions:
            continue
        path=run_path(job)
        ck=path/'末轮学生.pt'
        done=load(path/'完成.json')
        cfg=load(path/'配置.json')
        assert sha(ck)==done['student_sha256'] and job['steps']==done['optimizer_updates']
        assert cfg['fit_target_eval'] is False and cfg['protocol_sha256']==sha(PLAN)
        for target,method in rows_for(job):
            admitted.append(dict(job=job,source=job['source'],target=target,method=method,role=ROLE,
                                 checkpoint=str(ck),sha256=done['student_sha256'],epoch=done['epoch']))
    if stage==1:
        assert len(admitted)==117
    return admitted

def out_for(row):
    return run_path(row['job'])/'评价'/row['target']

def main(stage):
    work=RUN/f'Stage{stage}'
    index=work/'评价前冻结.json'
    jobs=record_jobs(stage)
    if index.is_file():
        mark=load(index)
        assert mark['weights']==jobs
    else:
        mark=dict(time=time.time(),weights=jobs)
        js(index,mark)
    for i,row in enumerate(jobs,1):
        state=dict(state='frozen_evaluation',stage=stage,time=time.time(),current=row['job']['id'],
                   message=f'阶段{stage} 冻结模型推理 {i}/{len(jobs)} · {row["source"]} → {row["target"]}')
        js(RUN/'流水线状态.json',state)
        boundary(dict(stage='frozen_prediction',run=row['job']['id'],saved=True))
        ck=Path(row['checkpoint'])
        assert sha(ck)==row['sha256']
        setup(row['job']['seed'])
        model=make_model(row['job']['model'],ck).eval()
        split=DOMAINS[row['target']][0]
        meta=source_rows(row['target'],split)
        keys=('sample_id','image_path','width','height','image_sha256')
        plan=[{key:r[key] for key in keys} for r in meta]
        pred=evaluation.infer(model,plan,out_for(row),row['sha256'])
        assert pred['labels_loaded_during_prediction'] is False and pred['created_time']>=mark['time']
        assert sha(out_for(row)/'预测清单.csv')==pred['prediction_manifest_sha256']
        del model
        torch.cuda.empty_cache()
    summary=[]
    for i,row in enumerate(jobs,1):
        dest=out_for(row)
        j=row['job']
        js(RUN/'流水线状态.json',dict(state='frozen_evaluation',stage=stage,time=time.time(),current=j['id'],
                                    message=f'阶段{stage} 冻结预测计分 {i}/{len(jobs)}'))
        boundary(dict(stage='score_frozen_predictions',run=j['id'],saved=True))
        tgt=row['target'];split=DOMAINS[tgt][0]
        samples=source_rows(tgt,split)
        info=evaluation.score(samples,dest,j['id']+'_'+tgt,ROLE)
        p=dest/'逐图指标.csv'
        assert sha(p)==info['per_image_csv_sha256']
        assert row['sha256']==info['prediction_checkpoint_sha256']
        per=read_csv(p)
        assert len(per)==len(samples)==len({x['sample_id'] for x in per})
        assert {x['sample_id'] for x in per}=={x['sample_id'] for x in samples}
        keys=('TN','FP','FN','TP')
        h=[sum(int(entry[key]) for entry in per) for key in keys]
        actual=metrics(h)
        assert all(math.isclose(float(info[key]),v,abs_tol=1e-12) for key,v in actual.items() if v is not None)
        cfg=load(run_path(j)/'配置.json')
        done=load(run_path(j)/'完成.json')
        summary.append(dict(id=j['id'],stage=stage,source=row['source'],target=tgt,split=split,
            seed=j['seed'],method=row['method'],backbone=j['model'],variant=j['variant'],role=ROLE,
            pixels=cfg['n_queried_pixels'],queried_images=cfg['n_queried_images'],
            queried_fg=cfg['queried_foreground_fraction'],pixel_budget_pct=j['budget'],patch=j['patch'],cap=j['cap'],
            pseudo_weight=j['weight'],n=len(per),**actual,Boundary_F1_2px=info['Boundary_F1_2px'],
            predicted_foreground=(h[1]+h[3])/sum(h),GPU_seconds=done['GPU_seconds'],
            peak_memory_MiB=done['peak_memory_MiB'],wall_minutes=done['active_wall_seconds']/60,
            batch_FPS=info['timing']['gpu_batch_FPS'],parameters=done['parameters'],
            checkpoint=row['checkpoint'],checkpoint_sha256=row['sha256'],per_image_csv=str(p),per_image_sha256=sha(p)))
    out=work/'全部评价.csv'
    write_csv(out,summary)
    js(work/'评价复核.json',dict(passed=True,n=len(summary),csv_sha256=sha(out),phase=stage))

if __name__=='__main__':
    main(int(sys.argv[1]))
