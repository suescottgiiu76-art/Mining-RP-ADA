"""Seeded shared workers for like-for-like training."""
from functools import lru_cache
import multiprocessing as mp

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from loader_fast import Source, cached_decoded, rng_for, tensor
from design import BATCH, source_rows

@lru_cache(maxsize=64)
def sparse_mask(path):
    with Image.open(path) as im:
        return im.copy()

class Target(Dataset):
    def __init__(self, rows, sparse, job):
        self.rows=rows
        self.sparse=sparse
        self.seed=job['seed']
        self.strong=job['pseudo']!='none'
        self.epoch=mp.Value('i',0)
        self.empty=Image.new('L',(512,512),255)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        sid=row['sample_id']
        assert 'processed_mask_path' not in row
        img=cached_decoded(row['image_path'],False)
        mask=sparse_mask(self.sparse[sid]) if sid in self.sparse else self.empty
        rng=rng_for(self.seed,self.epoch.value,sid)
        for flip in (ImageOps.mirror,ImageOps.flip):
            if rng.random()<.5:
                img=flip(img)
                mask=flip(mask)
        result={'weak':tensor(img),'y_sparse':torch.from_numpy(np.array(mask,dtype=np.uint8,copy=True))}
        if self.strong:
            strong=ImageEnhance.Brightness(img).enhance(rng.uniform(.7,1.3))
            strong=ImageEnhance.Contrast(strong).enhance(rng.uniform(.7,1.3))
            strong=ImageEnhance.Color(strong).enhance(rng.uniform(.7,1.3))
            result['strong']=tensor(strong)
        return result

class Paired(Dataset):
    def __init__(self,source,target):
        self.source=source
        self.target=target
    def __len__(self):
        return len(self.source)
    def __getitem__(self,indices):
        a,b=indices
        return (default_collate([self.source[i] for i in a]),
                default_collate([self.target[i] for i in b]) if self.target else None)

class JobsSampler:
    def __init__(self,dataset,seed):
        self.data=dataset
        self.seed=seed
        self.epoch=0
        if dataset.target:
            self.anchors=[i for i,row in enumerate(dataset.target.rows) if row['sample_id'] in dataset.target.sparse]
            assert len(self.anchors)>=8
    def __len__(self):
        return (len(self.data)+BATCH-1)//BATCH
    def set_epoch(self,epoch):
        self.epoch=epoch
        self.data.source.epoch.value=epoch
        if self.data.target:
            self.data.target.epoch.value=epoch
    @staticmethod
    def stream(indices,seed):
        rng=torch.Generator().manual_seed(seed)
        while True:
            yield from (indices[i] for i in torch.randperm(len(indices),generator=rng).tolist())
    @staticmethod
    def take(stream,n,seen):
        out=[]
        while len(out)<n:
            i=next(stream)
            if i not in seen:
                out.append(i)
                seen.add(i)
        return out
    def __iter__(self):
        seed=self.seed+self.epoch*1009
        src=torch.randperm(len(self.data),generator=torch.Generator().manual_seed(seed)).tolist()
        if self.data.target:
            anchors=self.stream(self.anchors,seed+1)
            overall=self.stream(range(len(self.data.target)),seed+2)
        for j in range(0,len(src),BATCH):
            target=[]
            if self.data.target:
                seen=set()
                target=self.take(anchors,8,seen)+self.take(overall,8,seen)
            yield src[j:j+BATCH],target

def build_loader(job,sparse):
    source=Source(source_rows(job['source'],'train'),job['seed'],train=True)
    target=Target(sorted(source_rows(job['target'],'target_train_images_ONLY'),key=lambda r:r['sample_id']),
                  sparse,job) if job['query'] else None
    dataset=Paired(source,target)
    sampler=JobsSampler(dataset,job['seed'])
    generator=torch.Generator().manual_seed(job['seed']+24681357)
    data=DataLoader(dataset,batch_size=None,sampler=sampler,num_workers=4,pin_memory=True,
                    persistent_workers=True,prefetch_factor=2,timeout=120,generator=generator)
    return data,sampler
