"""Image-only query; reveal only the frozen tile coordinates from official target train."""
from collections import Counter, defaultdict
from random import Random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import *
from common import _replace_retry
from control import boundary
from design import DOMAINS, s0_checkpoint
from models import make_model
from region_algorithm import entropy, region_scores_and_protos

def query_key(job):
    return f"{job['query']}_p{job['patch']}_c{job['cap']}_b{job['budget']:g}"

def query_pool(job):
    return RUN/'选块'/f"{job['model']}_{job['source']}_{job['target']}_s{job['seed']}"

def selection_path(job):
    return query_pool(job)/query_key(job)

def image_only_rows(target):
    return sorted(source_rows(target,'target_train_images_ONLY'),key=lambda r:r['sample_id'])

def pooling(logits,hidden,patch):
    if patch==64:
        ripu,features=region_scores_and_protos(logits,hidden)
    prob=F.interpolate(logits.float(),(512,512),mode='bilinear',align_corners=False).softmax(1)[:,1:2]
    h=entropy(prob)
    if patch!=64:
        def avg(x):
            row=F.avg_pool2d(x,(1,31),1,(0,15),count_include_pad=False)
            return F.avg_pool2d(row,(31,1),1,(15,0),count_include_pad=False)
        score=entropy(avg((prob>.5).float()).clamp(0.,1.))*avg(h)
        ripu=F.avg_pool2d(score,patch,patch).flatten(1)
        grid=512//patch
        features=F.normalize(F.adaptive_avg_pool2d(hidden.float(),(grid,grid)).flatten(2).transpose(1,2),dim=-1)
    return ripu,F.avg_pool2d(h,patch,patch).flatten(1),features

@torch.inference_mode()
def scores(job,rows):
    from train import setup
    from evaluate_all import InferenceImages
    checkpoint=s0_checkpoint(job)
    pool=query_pool(job)
    pool.mkdir(parents=True,exist_ok=True)
    patch=job['patch']
    cache=pool/f'评分与原型_{patch}.npz'
    stamp=pool/f'评分与原型_{patch}.json'
    digest=sha(checkpoint)
    if stamp.is_file():
        old=load(stamp)
        assert digest==old['weight_sha256'] and sha(cache)==old['sha256']
        return cache
    setup(job['seed'])
    model=make_model(job['model'],checkpoint).eval()
    loader=DataLoader(InferenceImages(rows),batch_size=8,num_workers=0)
    r=[];h=[];v=[]
    for i,(x,_) in enumerate(loader,1):
        with torch.autocast('cuda',dtype=torch.float16):
            z=model(pixel_values=x.cuda(),output_hidden_states=True)
        rp,en,features=pooling(z.logits,z.hidden_states[-1],patch)
        r.append(rp.cpu().numpy())
        h.append(en.cpu().numpy())
        v.append(features.cpu().numpy())
        if i%16==0 or i==len(loader):
            state=load(RUN/'流水线状态.json')
            state.update(state='acquiring',message=f"{job['source']} → {job['target']} 无标签区域评分 {i}/{len(loader)} 批",time=time.time())
            js(RUN/'流水线状态.json',state)
            boundary(dict(stage='query_scores',run=job['id'],batch=i,saved=False))
    data=[np.concatenate(series) for series in (r,h,v)]
    assert all(np.isfinite(a).all() for a in data)
    tmp=cache.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez(handle,ripu=data[0],entropy=data[1],features=data[2])
    _replace_retry(tmp,cache)
    js(stamp,dict(weight_sha256=digest,image_manifest_sha256=sha(manifest(job['target'],'target_train_images_ONLY')),
                  sha256=sha(cache),bytes=cache.stat().st_size,masks_loaded=False,patch=patch))
    return cache

def select(job,rows,ripu,uncertainty,vectors,device='cuda'):
    kind=job['query'];patch=job['patch'];n,regions=ripu.shape
    assert regions==(512//patch)**2
    ids=[r['sample_id'] for r in rows]
    if kind=='whole':
        count=round(job['budget']/100*n)
        means=ripu.mean(1)
        order=sorted(range(n),key=lambda i:(-float(means[i]),ids[i]))
        return [(i,j,float(means[i])) for i in order[:count] for j in range(regions)]
    k=round(job['budget']/100*n*regions)
    scores=(uncertainty if kind=='entropy' else ripu).reshape(-1)
    if kind=='random':
        order=Random(job['seed']).sample(range(n*regions),k)
    else:
        order=sorted(range(n*regions),key=lambda i:(-float(scores[i]),ids[i//regions],i%regions))
    if kind=='rp':
        pool=order[:2*k]
        cap=job['cap']
        image_ids=[i//regions for i in pool]
        capacity=sum(min(cap,count) for count in Counter(image_ids).values())
        if capacity<k:
            raise ValueError(f"CAPACITY {job['id']}: top-2K at cap {cap} supplies {capacity} / {k} tiles")
        imgs=torch.tensor(image_ids,device=device)
        s=torch.as_tensor(scores[pool],device=device)
        s=s/(s.max()+1e-12)
        v=torch.as_tensor(vectors.reshape(-1,vectors.shape[-1])[pool],device=device)
        used=torch.zeros(len(pool),dtype=torch.bool,device=device)
        counts=torch.zeros(n,dtype=torch.long,device=device)
        used[0]=True
        counts[imgs[0]]=1
        nearest=v@v[0]
        selected=[0]
        for _ in range(1,k):
            chosen=int((s*(1-nearest).clamp_min(0)).masked_fill(used|(counts[imgs]>=cap),-1e9).argmax())
            used[chosen]=True
            counts[imgs[chosen]]+=1
            nearest=torch.maximum(nearest,v@v[chosen])
            selected.append(chosen)
        order=[pool[i] for i in selected]
        assert max(Counter(i//regions for i in order).values())<=cap
    picked=order[:k]
    assert len(picked)==len(set(picked))==k
    return [(i//regions,i%regions,float(scores[i])) for i in picked]

def materialize(job):
    directory=selection_path(job)
    directory.mkdir(parents=True,exist_ok=True)
    pick=directory/'选块索引.csv'
    marker=directory/'选块冻结.json'
    sparse=directory/'稀疏标签索引.csv'
    ready=directory/'稀疏掩膜冻结.json'
    if ready.is_file():
        record=load(ready)
        assert sha(pick)==record['selection_sha256'] and sha(sparse)==record['sparse_sha256']
        return
    rows=image_only_rows(job['target'])
    patch=job['patch'];grid=512//patch
    if not marker.is_file():
        with np.load(scores(job,rows),allow_pickle=False) as d:
            chosen=select(job,rows,d['ripu'],d['entropy'],d['features'])
        write_csv(pick,[dict(rank=rank,sample_id=rows[i]['sample_id'],image_sha256=rows[i]['image_sha256'],
                  region=r,row=r//grid,col=r%grid,patch=patch,pixel_x=(r%grid)*patch,pixel_y=(r//grid)*patch,score=score)
                  for rank,(i,r,score) in enumerate(chosen,1)])
        js(marker,dict(sha256=sha(pick),checkpoint_sha256=sha(s0_checkpoint(job)),masks_opened=False,tiles=len(chosen)))
    record=load(marker)
    assert record['sha256']==sha(pick) and not record['masks_opened']
    chosen=read_csv(pick)
    by_id=defaultdict(list)
    metas={row['sample_id']:row for row in source_rows(job['target'],'train')}
    for r in chosen:
        assert metas[r['sample_id']]['image_sha256']==r['image_sha256']
        by_id[r['sample_id']].append((int(r['pixel_y']),int(r['pixel_x'])))
    assert len(by_id)>=8
    masks=directory/'掩膜'
    masks.mkdir(exist_ok=True)
    sparse_index=[]
    for no,(sid,coords) in enumerate(sorted(by_id.items())):
        raw=Path(metas[sid]['processed_mask_path'])
        digest=sha(raw)
        assert digest==metas[sid]['processed_mask_sha256']
        with Image.open(raw) as img:
            mask=np.asarray(img.resize((512,512),Image.Resampling.NEAREST))
        y=np.full((512,512),255,dtype=np.uint8)
        for a,b in coords:
            tile=mask[a:a+patch,b:b+patch]
            assert tile.shape==(patch,patch) and np.isin(tile,(0,1)).all()
            y[a:a+patch,b:b+patch]=tile
        path=masks/f'{no:05d}.png'
        Image.fromarray(y).save(path)
        valid=int((y!=255).sum())
        assert valid==len(coords)*patch**2
        sparse_index.append(dict(sample_id=sid,sparse_path=str(path),sparse_sha256=sha(path),
            original_mask_sha256=digest, valid_pixels=valid,fg_pixels=int((y==1).sum()),regions=len(coords)))
    pixels=sum(r['valid_pixels'] for r in sparse_index)
    assert pixels==len(chosen)*patch**2
    write_csv(sparse,sparse_index)
    js(ready,dict(selection_sha256=sha(pick),sparse_sha256=sha(sparse),queried_pixels=pixels,ignore_index=255))

if __name__=='__main__':
    from design import job_by_id
    materialize(job_by_id(sys.argv[1]))
