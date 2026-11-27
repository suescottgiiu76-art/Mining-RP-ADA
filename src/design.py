"""Freeze the two scientific matrices up front."""
from itertools import permutations
from math import ceil
from common import *

SEEDS = (20261111, 20261112, 20261113)
BATCH = 16
EPOCHS = 20
DOMAINS = {'MineCan': ('val', 1063, 456), 'HLJ': ('test', 1810, 261), 'CUG': ('test', 998, 428)}
DIRECTIONS = list(permutations(DOMAINS, 2))
PRE = ROOT/'04_实验/SegFormerB0_MineCan探索测速/预训练权重'
PILOT = ROOT/'04_实验/Mining_RP_ADA_区域级主动域适应'
PRIOR_CODE = ROOT/'03_代码/mining_rp_ada'
DELIVERY = ROOT/'07_交付'/RUN.name
PLAN = RUN/'固定计划.json'
KEYS = ('dataset','sample_id','official_split','image_path','width','height','image_sha256','pixel_sha256')

BASELINES = {
    'RIPU-Lite':'whole','Random-Region':'random','Entropy-Region':'entropy',
    'RIPU-Region':'ripu','RP-ADA':'rp',
}

def build_job(stage, source, target, seed, method, *, model='b0', query=None, mix=None, align=None,
              pseudo=None, weight=.25, cap=8, patch=64, budget=2., variant=''):
    if query is None:
        query=BASELINES.get(method)
    full=method=='RP-ADA'
    key=f'{model}_{method}_{source}_{target}_s{seed}'+('_'+variant if variant else '')
    batches=ceil(DOMAINS[source][1]/BATCH)
    return dict(id=key, stage=stage, source=source, target=target, seed=seed, method=method, model=model,
                query=query, mix=full if mix is None else mix,align=full if align is None else align,
                pseudo=('both' if full else 'none') if pseudo is None else pseudo,weight=weight,
                cap=cap, patch=patch,budget=budget if query else 0.,variant=variant,epochs=EPOCHS,
                batches=batches,steps=EPOCHS*batches)

def matrix(cnn_path):
    main=[build_job(1,s,s,seed,'S0') for seed in SEEDS for s in DOMAINS]
    main.extend(build_job(1,s,t,seed,m) for seed in SEEDS for s,t in DIRECTIONS for m in BASELINES)
    stage2=[]
    for seed in SEEDS:
        for t in ('HLJ','CUG'):
            for name,mix,align,pseudo in [('b',False,False,'none'),('c',True,False,'none'),
                  ('d',True,True,'none'),('e',True,True,'one')]:
                stage2.append(build_job(2,'MineCan',t,seed,f'Ablation-{name}',query='rp',mix=mix,align=align,pseudo=pseudo))
    for t in ('HLJ','CUG'):
        for p in (.5,1.,5.):
            for name in ('RIPU-Region','RP-ADA'):
                stage2.append(build_job(2,'MineCan',t,SEEDS[0],name,budget=p,variant=f'budget{p:g}'))
        for patch in (32,128):
            stage2.append(build_job(2,'MineCan',t,SEEDS[0],'RP-ADA',patch=patch,variant=f'patch{patch}'))
    for weight in (.1,.5):
        stage2.append(build_job(2,'MineCan','HLJ',SEEDS[0],'RP-ADA',weight=weight,variant=f'weight{weight:g}'))
    for cap in (4,16):
        stage2.append(build_job(2,'MineCan','HLJ',SEEDS[0],'RP-ADA',cap=cap,variant=f'cap{cap}'))
    if cnn_path:
        stage2.extend(build_job(2,s,s,SEEDS[0],'S0',model='resnet50') for s in ('MineCan','CUG'))
        stage2.extend(build_job(2,s,t,SEEDS[0],m,model='resnet50')
                      for s,t in [('MineCan','HLJ'),('MineCan','CUG'),('CUG','MineCan')]
                      for m in ('RIPU-Lite','RIPU-Region','RP-ADA'))
    assert len(main)==99 and len(stage2) in (44,55)
    assert len({j['id'] for j in main+stage2})==len(main+stage2)
    return main+stage2

def offline_cnn():
    directories=[]
    if os.environ.get('TORCH_HOME'):
        directories.append(Path(os.environ['TORCH_HOME'])/'hub/checkpoints')
    directories.append(Path.home()/'.cache/torch/hub/checkpoints')
    for path in directories:
        for name in ('resnet50-11ad3fa6.pth','resnet50-0676ba61.pth'):
            candidate=path/name
            if candidate.is_file() and sha(candidate).startswith(name.split('-')[-1][:-4]):
                return candidate
    return None

def dependencies():
    paths=[PRE/'pytorch_model.bin',PRE/'config.json',PRIOR_CODE/'region_algorithm.py',
           ROOT/'03_代码/exploratory/cuda_model.py',PHASE1/'train.py',PHASE1/'evaluate_all.py',
           ROOT/'03_代码/统一监控/packaging_progress.py']
    paths.extend(CODE.glob('*.py'))
    for domain,(split,size,n) in DOMAINS.items():
        paths.extend(manifest(domain,key) for key in ('train',split,'target_train_images_ONLY'))
        rows=source_rows(domain,'train')
        imgs=source_rows(domain,'target_train_images_ONLY')
        ev=source_rows(domain,split)
        assert len(rows)==len(imgs)==size and len(ev)==n
        assert len({(r['width'],r['height']) for r in ev})==1
        assert all(tuple(sorted(r))==tuple(sorted(KEYS)) for r in imgs)
        for key in ('sample_id','image_sha256','pixel_sha256'):
            assert {r[key] for r in rows}=={r[key] for r in imgs}
            assert {r[key] for r in rows}.isdisjoint(r[key] for r in ev)
        for src in DOMAINS:
            train=source_rows(src,'train')
            for key in ('image_sha256','pixel_sha256'):
                assert {r[key] for r in train}.isdisjoint(r[key] for r in ev)
    return paths

def historical_audit():
    rows=read_csv(PILOT/'核心评价.csv')
    checks=[]
    for row in rows:
        if row['role']!='fixed_epoch20_student':
            continue
        folder=Path(row['checkpoint']).parent
        cfg=load(folder/'配置.json')
        original=Path(cfg['source_initial'])
        assert sha(original)==cfg['source_initial_sha256']
        assert sha(row['checkpoint'])==row['checkpoint_sha256']
        assert sha(row['per_image_csv'])==row['per_image_sha256']
        assert int(cfg['batch'])==16
        checks.append(dict(id=row['id'],source=cfg['source'],source_initial=str(original),source_sha256=sha(original),
                           old_checkpoint_sha256=row['checkpoint_sha256'],previous_mine_IoU=float(row['mine_IoU']),
                           main_table_eligible=False,reason='历史 S0 batch12，初始化协议与新 BF16 batch16 S0 不同'))
    assert len(checks)==6
    write_csv(RUN/'历史复用核查.csv',checks)

def init():
    if PLAN.is_file():
        verify()
        return
    deps=dependencies()
    assert sha(CODE/'region_algorithm.py')==sha(PRIOR_CODE/'region_algorithm.py')
    cnn=offline_cnn()
    historical_audit()
    if cnn:
        deps.append(cnn)
    else:
        js(RUN/'second_backbone_skipped_offline.json',dict(reason='No supported SHA-256-verified ResNet-50 encoder cache',download_attempted=False))
    body=dict(jobs=matrix(cnn),seeds=SEEDS,second_encoder=str(cnn) if cnn else None,epochs=EPOCHS,
              weight_path=str(PRE/'pytorch_model.bin'),batch=BATCH,precision='native BF16',tf32=True,cudnn_benchmark=True,
              optimizer='fused AdamW',weight_decay=.01,lr=8e-5,lr_min=8e-7,clip=1.,warmup=5,
              patch=64,cap=8,conf=.95,ema=.999,proto_momentum=.99,mix_probability=.5,alignment_max=.1,pseudo_max=.25,
              official_labels=True,site_independence_verified=False,output_role='fixed_epoch20_student',
              oracle='reuse identical supervised target-domain S0 and evaluate on held-out domain split',
              second_backbone='local ResNet-50 encoder, offline initialized two-class lightweight DeepLabV3+ decoder',
              whole_budget='round(0.02*N) whole images; report exact pixels for comparison',
              region_budget='round(fraction*N*(512/patch)**2) tiles; top-2K strict RP cap; no fallback',
              statistics='direction-level paired two-sided exact sign permutation over three seeds; sample SD',
              evidence=[dict(path=str(p),sha256=sha(p)) for p in sorted(set(deps))])
    js(PLAN,body)
    verify()

def verify():
    full=load(PLAN)
    for rec in full['evidence']:
        if sha(rec['path'])!=rec['sha256']:
            raise RuntimeError(f"冻结依赖变化 {rec['path']}")
    return full

def job_by_id(run_id):
    return next(j for j in load(PLAN)['jobs'] if j['id']==run_id)

def s0_job(job):
    return next(j for j in load(PLAN)['jobs'] if j['method']=='S0' and j['model']==job['model']
                and j['source']==job['source'] and j['seed']==job['seed'])

def run_path(job):
    return RUN/'运行'/job['id']

def s0_checkpoint(job):
    path=run_path(s0_job(job))
    weight=path/'末轮学生.pt'
    assert sha(weight)==load(path/'完成.json')['student_sha256']
    return weight

if __name__=='__main__':
    init()
