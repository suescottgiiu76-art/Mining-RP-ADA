"""Write paired results and secondary tables from verified rows."""
from itertools import product
from statistics import mean, stdev
from common import *
from design import BASELINES,DIRECTIONS,SEEDS

KEY_METRICS=('mine_IoU','mIoU','Precision','Recall','F1','Boundary_F1_2px','predicted_foreground','GPU_seconds',
             'peak_memory_MiB','batch_FPS')

def read_verified(stage):
    path=RUN/f'Stage{stage}'/'全部评价.csv'
    assert sha(path)==load(path.parent/'评价复核.json')['csv_sha256']
    return read_csv(path)

def stats(values):
    return (mean(values),stdev(values) if len(values)>1 else None) if values else (None,None)

def paired_p(values):
    observed=abs(sum(values))
    perm=[abs(sum(d*sign for d,sign in zip(values,signs))) for signs in product((-1,1),repeat=len(values))]
    return sum(value>=observed-1e-12 for value in perm)/len(perm)

def aggregate(head,rows,keys=KEY_METRICS):
    record=dict(head,n_seeds=len({x['seed'] for x in rows}),seeds=';'.join(sorted({x['seed'] for x in rows})))
    for key in keys:
        values=[float(x[key]) for x in rows if x[key]!='']
        record[key+'_mean'],record[key+'_sd']=stats(values)
        record[key+'_n']=len(values)
    return record

def get(rows,s,t,m):
    return [r for r in rows if r['source']==s and r['target']==t and r['method']==m]

def stage1():
    rows=read_verified(1)
    assert len(rows)==117
    ans=[]
    for src,tgt in DIRECTIONS:
        for method in ('S0',*BASELINES,'Oracle'):
            samples=get(rows,tgt,tgt,'Oracle') if method=='Oracle' else get(rows,src,tgt,method)
            assert set(int(x['seed']) for x in samples)==set(SEEDS)
            assert all(x['role']=='fixed_epoch20_student' for x in samples)
            row=aggregate(dict(source=src,target=tgt,method=method),samples)
            for comparator in ('RIPU-Region','RIPU-Lite'):
                key='paired_vs_'+comparator.replace('-','_')
                row.update({key+'_mean':None,key+'_sd':None,key+'_p_exact_two_sided':None,key+'_seed_deltas':None})
                if method=='RP-ADA':
                    actual={x['seed']:float(x['mine_IoU']) for x in samples}
                    old={x['seed']:float(x['mine_IoU']) for x in get(rows,src,tgt,comparator)}
                    diffs=[actual[str(seed)]-old[str(seed)] for seed in SEEDS]
                    row.update({key+'_mean':mean(diffs),key+'_sd':stdev(diffs),
                                key+'_p_exact_two_sided':paired_p(diffs),
                                key+'_seed_deltas':';'.join(format(x,'.10g') for x in diffs)})
            row['real_pixel_budgets']=';'.join(sorted({r['pixels'] for r in samples}))
            ans.append(row)
    out=RUN/'Stage1'
    write_csv(out/'Table1_6方向3种子均值标准差.csv',ans)
    header=['# 第一阶段主表','',
      '统一采用 SegFormer-B0、ImageNet 编码器离线权重、相同的 BF16/batch16、融合 AdamW、固定20轮末轮学生。',
      'S0 与 Oracle 共享同域同训练数据的监督权重。S0 评估跨域；Oracle 在该目标域留出集评估，独立结果见 全部评价.csv。',
      '旧六组权重和逐图指标已通过 SHA-256 核验，但源模型使用历史 batch12。主表共 99 次训练，旧六组另作历史记录。','',
      '| 源域→目标域 | RP-ADA 矿山 IoU | 对 RIPU-Region | 对 RIPU-Lite |',
      '|---|---:|---:|---:|']
    for r in ans:
        if r['method']=='RP-ADA':
            header.append(f"| {r['source']} → {r['target']} | {r['mine_IoU_mean']:.2%} ± {r['mine_IoU_sd']:.2%} | "
                f"{100*r['paired_vs_RIPU_Region_mean']:+.2f} pp | {100*r['paired_vs_RIPU_Lite_mean']:+.2f} pp |")
    header+=['','p 值按方向对三个预设种子的配对差值执行双侧精确符号置换，最小可能 p=0.25。逐项 p 值作为描述性证据。',
             '整图基线按张数取整；区域方法按块数取整。实际像素预算及名义差异见表。',
             '评价图像曾用于项目开发。本阶段所有设置已同时预冻结，未验证空间独立性、独立盲测或标签定义完全一致。']
    (out/'Stage1_主表报告.md').write_text('\n'.join(header)+'\n',encoding='utf-8')

def stage2():
    from figures import build_figures
    old=read_verified(1)
    new=read_verified(2)
    out=RUN/'Stage2'
    ablations=[]
    for target in ('HLJ','CUG'):
        for code,method in zip('abcdef',('RIPU-Region','Ablation-b','Ablation-c','Ablation-d','Ablation-e','RP-ADA')):
            cases=get(old if code in 'af' else new,'MineCan',target,method)
            ablations.append(aggregate(dict(source='MineCan',target=target,module=code,method=method),cases))
    write_csv(out/'Table2_消融汇总.csv',ablations)
    references=[r for r in old if r['source']=='MineCan' and r['target'] in ('HLJ','CUG') and int(r['seed'])==SEEDS[0]
                and r['method'] in ('S0','RIPU-Region','RP-ADA')]
    sensitivity=[]
    for r in references+[r for r in new if r['backbone']=='b0' and r['variant']]:
        sensitivity.append(dict(r,source_stage='Stage1' if r in references else 'Stage2'))
    write_csv(out/'Table3_灵敏度汇总.csv',sensitivity)
    backbone=[r for r in new if r['backbone']!='b0']
    if backbone:
        pairs={(r['source'],r['target'],r['method'],r['seed']) for r in backbone}
        matches=[dict(r,source_stage='Stage1') for r in old if (r['source'],r['target'],r['method'],r['seed']) in pairs]
        write_csv(out/'Table4_跨骨干汇总.csv',matches+[dict(r,source_stage='Stage2') for r in backbone])
    else:
        write_csv(out/'Table4_跨骨干汇总.csv',[dict(status='未获得兼容的离线骨干结果')])
    table=[]
    for r in old+new:
        table.append({k:r[k] for k in ('id','stage','source','target','seed','method','backbone','variant',
                                      'parameters','peak_memory_MiB','GPU_seconds','wall_minutes','batch_FPS')})
    write_csv(out/'Table5_效率汇总.csv',table)
    build_figures(old,sensitivity)
    failure=load(RUN/'阶段异常索引.json') if (RUN/'阶段异常索引.json').exists() else {}
    text=['# 第二阶段支撑实验','','消融为按路径增加模块。a/b 只换选块器；e/f 固定其它训练配置，只更改伪标签门控对背景的响应。',
          '引入伪标签分支包括其冻结的强增强流程。因果解释限定在指定的增量路径。',
          f'第二阶段实际评价记录 {len(new)} 项。跨骨干记录 {len(backbone)} 项。异常轨迹 {len(failure)} 项。',
          '灵敏度参数在第一阶段之前冻结；任何结果均未用于回调主表。表列出了实际查询预算、参数和源训练耗时。',
          't-SNE 为联合拟合的描述性可视化。典型难样本按 S0 的逐图 IoU 固定筛选，样本选择仅用于出图。',
          '所有图以 300 dpi 导出，底层 CSV/NPZ 与权重、逐图、预测路径及 SHA-256 可追溯。', '']
    text.extend(f'- {identifier}，{message}' for identifier,message in failure.items())
    (out/'Stage2_支撑实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':
    (stage1 if int(sys.argv[1])==1 else stage2)()
