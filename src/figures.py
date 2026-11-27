"""300 dpi figures with explicit numeric and visual inputs."""
from pathlib import Path
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from common import *
from design import SEEDS,job_by_id
from acquire import selection_path

OUT=RUN/'Stage2'/'图与源数据'
SEED=SEEDS[0]
TARGETS=('HLJ','CUG')
METHODS=('Random-Region','RIPU-Region','RP-ADA')
COLORS=['#93abc8','#497fa7','#22578f']

def one(rows,target,method):
    row,=[r for r in rows if r['source']=='MineCan' and r['target']==target and r['method']==method and int(r['seed'])==SEED]
    return row

def spatial(old):
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.4),layout='constrained')
    source=[]
    enriched=[]
    for i,tgt in enumerate(TARGETS):
        for j,method in enumerate(METHODS):
            row=one(old,tgt,method)
            selection=selection_path(job_by_id(row['id']))
            chosen=read_csv(selection/'选块索引.csv')
            grid=np.bincount([int(r['region']) for r in chosen],minlength=64).reshape(8,8)
            ax=axes[i,j]
            image=ax.imshow(grid/len(chosen)*100,cmap='Blues',vmin=0,vmax=4)
            ax.set(title=f'{tgt} · {method}',xlabel='Tile column',ylabel='Tile row')
            fig.colorbar(image,ax=ax,shrink=.72,label='Share (%)')
            for y in range(8):
                for x in range(8):
                    source.append(dict(target=tgt,method=method,row=y,col=x,tiles=int(grid[y,x]),total=len(chosen),
                                       selection_sha256=sha(selection/'选块索引.csv')))
            enriched.append(dict(target=tgt,method=method,foreground_fraction=float(row['queried_fg']),
                                 labeled_pixels=int(row['pixels']),id=row['id'],selected_images=row['queried_images']))
    write_csv(OUT/'选块空间分布.csv',source)
    fig.savefig(OUT/'选块空间分布.png',dpi=300)
    plt.close(fig)
    write_csv(OUT/'前景富集.csv',enriched)
    fig,ax=plt.subplots(figsize=(6,3.3),layout='constrained')
    for j,method in enumerate(METHODS):
        bars=ax.bar(np.arange(2)+(j-1)*.25,[r['foreground_fraction']*100 for r in enriched if r['method']==method],
                    .24,label=method,color=COLORS[j])
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    ax.set(xticks=np.arange(2),xticklabels=[f'MineCan → {t}' for t in TARGETS],ylabel='Queried foreground (%)')
    ax.legend(frameon=False,ncols=3)
    fig.savefig(OUT/'前景富集.png',dpi=300)
    plt.close(fig)

def budget(sensitivity):
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained',sharey=True)
    rows=[]
    for ax,tgt in zip(axes,TARGETS):
        base=next(r for r in sensitivity if r['target']==tgt and r['method']=='S0')
        for i,method in enumerate(METHODS[1:],1):
            series=[base]+[r for r in sensitivity if r['target']==tgt and r['method']==method
                             and (not r['variant'] or r['variant'].startswith('budget'))]
            series.sort(key=lambda r:float(r['pixel_budget_pct']))
            x=[float(r['pixel_budget_pct']) for r in series]
            y=[100*float(r['mine_IoU']) for r in series]
            ax.plot(x,y,'o-',color=COLORS[i],label=method)
            rows.extend(dict(target=tgt,curve=method,nominal_budget=r['pixel_budget_pct'],pixels=r['pixels'],
                             mine_IoU=r['mine_IoU'],id=r['id']) for r in series)
        ax.set(title=f'MineCan → {tgt}',xlabel='Nominal queried pixels (%)',xticks=[0,.5,1,2,5])
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Mining IoU (%)')
    axes[0].legend(frameon=False)
    write_csv(OUT/'多预算曲线.csv',rows)
    fig.savefig(OUT/'多预算曲线.png',dpi=300)
    plt.close(fig)

def sqdist(x):
    norm=(x*x).sum(1)
    result=np.maximum(norm[:,None]+norm[None,:]-2*x@x.T,0)
    np.fill_diagonal(result,0)
    return result

def exact_tsne(values,perplexity=20):
    """Joint exact t-SNE with fixed PCA initialization and CPU momentum."""
    x=values-values.mean(0)
    x=x/np.maximum(x.std(0),1e-7)
    dist=sqdist(x.astype(np.float64))
    n=len(x)
    assert n>perplexity
    conditional=np.zeros((n,n))
    goal=np.log(perplexity)
    for i in range(n):
        mask=np.arange(n)!=i
        d=dist[i,mask].copy()
        d-=d.min()
        beta=1.;low=0.;high=float('inf')
        for _ in range(55):
            e=np.exp(-d*beta)
            z=e.sum()
            h=np.log(z)+beta*(d*e).sum()/z
            if abs(h-goal)<1e-6:break
            if h>goal:
                low=beta
                beta=(beta+high)/2 if np.isfinite(high) else 2*beta
            else:
                high=beta
                beta=(beta+low)/2
        conditional[i,mask]=e/z
    p=(conditional+conditional.T)/(2*n)
    _,_,components=np.linalg.svd(x,full_matrices=False)
    y=(x@components[:2].T).astype(np.float64)
    y*=1e-4/max(y[:,0].std(),1e-7)
    velocity=np.zeros_like(y)
    gains=np.ones_like(y)
    for step in range(650):
        weights=1/(1+sqdist(y))
        np.fill_diagonal(weights,0)
        q=weights/weights.sum()
        a=((4 if step<150 else 1)*p-q)*weights
        grad=4*(a.sum(1)[:,None]*y-a@y)
        gains=np.maximum(np.where(np.sign(grad)!=np.sign(velocity),gains+.2,gains*.8),.01)
        velocity=(.5 if step<150 else .8)*velocity-100*gains*grad
        y+=velocity;y-=y.mean(0)
    assert np.isfinite(y).all()
    return y

def feature_views(old):
    import torch
    from evaluate_all import InferenceImages
    from models import make_model
    from train import setup
    import random
    from torch.utils.data import DataLoader

    data=[];header=[]
    tgt='HLJ'
    names=('S0','RIPU-Region','RP-ADA')
    for method in names:
        row=one(old,tgt,method)
        assert sha(row['checkpoint'])==row['checkpoint_sha256']
        setup(SEED)
        model=make_model('b0',row['checkpoint']).eval()
        for domain in ('MineCan',tgt):
            rows=sorted(source_rows(domain,'target_train_images_ONLY'),key=lambda r:r['sample_id'])
            indices=sorted(random.Random(SEED).sample(range(len(rows)),40))
            subset=[rows[i] for i in indices]
            loader=DataLoader(InferenceImages(subset),batch_size=8,num_workers=0)
            with torch.inference_mode():
                for x,ids in loader:
                    with torch.autocast('cuda',dtype=torch.float16):
                        y=model(pixel_values=x.cuda(),output_hidden_states=True)
                    vec=y.hidden_states[-1].float().mean((-1,-2)).cpu().numpy()
                    data.extend(vec)
                    header.extend(dict(method=method,domain=domain,sample_id=subset[int(i)]['sample_id'],
                                       image_sha256=subset[int(i)]['image_sha256'],source_id=row['id'],
                                       checkpoint_sha256=row['checkpoint_sha256']) for i in ids)
        del model
    features=np.stack(data)
    y=exact_tsne(features)
    np.savez_compressed(OUT/'tSNE特征矩阵.npz',features=features)
    coords=[dict(row,x=float(a),y=float(b)) for row,(a,b) in zip(header,y)]
    write_csv(OUT/'tSNE坐标及索引.csv',coords)
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.5),sharex=True,sharey=True,layout='constrained')
    for ax,method in zip(axes,names):
        for d,c in [('MineCan','#255d9a'),(tgt,'#b76b39')]:
            points=[(r['x'],r['y']) for r in coords if r['method']==method and r['domain']==d]
            ax.scatter(*np.asarray(points).T,s=13,alpha=.75,label=d,color=c)
        ax.set(title=method,xticks=[],yticks=[])
    axes[0].legend(frameon=False,loc='best')
    fig.savefig(OUT/'tSNE特征对齐.png',dpi=300)
    plt.close(fig)

def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image).copy()

def difficult(old):
    for tgt in TARGETS:
        repeated=('S0','RIPU-Lite','RIPU-Region','RP-ADA')
        choices={m:one(old,tgt,m) for m in repeated}
        all_samples={m:{r['sample_id']:r for r in read_csv(v['per_image_csv'])} for m,v in choices.items()}
        subset=[r for r in all_samples['S0'].values() if float(r['gt_fraction'])>=.01 and r['mine_IoU']!='']
        harder=min(subset,key=lambda r:(float(r['mine_IoU']),r['sample_id']))
        sid=harder['sample_id']
        image=read_image(harder['image_path'])
        gt=read_image(harder['truth_path']).astype(bool)
        preds=[read_image(all_samples[m][sid]['prediction_path']).astype(bool) for m in repeated]
        errors=(preds[0]!=gt)
        height,width=gt.shape
        step=max(1,min(height,width)//4)
        bbox=max(((int(errors[y:min(y+step,height),x:min(x+step,width)].sum()),-y,-x)
                 for y in range(0,height,step) for x in range(0,width,step)))[1:]
        y,x=(-bbox[0],-bbox[1])
        crop=(slice(y,min(y+step,height)),slice(x,min(x+step,width)))
        fig,axes=plt.subplots(2,6,figsize=(13,4.5),layout='constrained')
        labels=('Image','Ground truth',*repeated)
        for i,arr in enumerate([image,gt,*preds]):
            axes[0,i].imshow(arr,cmap='gray',vmin=0,vmax=1)
            axes[0,i].add_patch(Rectangle((x,y),step,step,fill=False,color='#e04243',linewidth=1.5))
            axes[0,i].set_title(labels[i])
        for i,arr in enumerate([image,gt,*preds]):
            if i>=2:
                rgb=np.zeros((*gt.shape,3),dtype=np.uint8)+26
                rgb[arr&gt]=[80,163,113]
                rgb[arr&~gt]=[210,68,67]
                rgb[~arr&gt]=[93,157,227]
                arr=rgb
            axes[1,i].imshow(arr[crop],cmap='gray',vmin=0,vmax=1)
        for ax in axes.ravel():ax.axis('off')
        fig.suptitle(f'MineCan → {tgt}   ·   Zoom   TP green / FP red / FN blue',fontsize=12)
        fig.savefig(OUT/f'难样本_{tgt}.png',dpi=300)
        plt.close(fig)
        np.savez_compressed(OUT/f'难样本_{tgt}_像素.npz',image=image,truth=gt,predictions=np.stack(preds))
        write_csv(OUT/f'难样本_{tgt}_索引.csv',[dict(method=m,id=choices[m]['id'],sample_id=sid,crop_x=x,crop_y=y,crop_size=step,
              recorded_iou=all_samples[m][sid]['mine_IoU'],truth_sha256=harder['truth_sha256'],image_sha256=sha(harder['image_path']),
              prediction_sha256=all_samples[m][sid]['prediction_sha256']) for m in repeated])

def build_figures(old,sensitivity):
    OUT.mkdir(parents=True,exist_ok=True)
    spatial(old)
    budget(sensitivity)
    feature_views(old)
    difficult(old)
