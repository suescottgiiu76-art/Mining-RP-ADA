"""Windows-spawn lightweight datasets and legacy sampler state compatibility."""
from common import *
import hashlib,random
from functools import lru_cache
import numpy as np
from PIL import Image,ImageEnhance,ImageOps
import torch
from torch.utils.data import DataLoader,Dataset,RandomSampler

MEAN=torch.tensor([.485,.456,.406])[:,None,None];STD=torch.tensor([.229,.224,.225])[:,None,None]
def rng_for(seed,epoch,sid):return random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{sid}'.encode()).digest()[:8],'little'))
def tensor(im):return (torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float().div_(255)-MEAN)/STD
def decoded(path,is_mask):
    with Image.open(path) as im:
        if is_mask:
            return im.resize((512,512),Image.Resampling.NEAREST)
        return im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)

cached_decoded=lru_cache(maxsize=64)(decoded)

class Source(Dataset):
 def __init__(self,rows,seed,train=False,reference=False):
  import multiprocessing as mp
  self.rows=rows;self.seed=seed;self.train=train;self.reference=reference;self.epoch=mp.Value('i',0)
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]
  if self.reference or not self.train:
   im=decoded(r['image_path'],False)
   with Image.open(r['processed_mask_path']) as raw:mask=raw.copy()
   native=np.array(mask,dtype=np.uint8,copy=True);assert set(np.unique(native)).issubset({0,1})
   mask=mask.resize((512,512),Image.Resampling.NEAREST)
  else:
   im=cached_decoded(r['image_path'],False)
   mask=cached_decoded(r['processed_mask_path'],True)
  if self.train:
   rg=rng_for(self.seed,self.epoch.value,r['sample_id'])
   if rg.random()<.5:im=ImageOps.mirror(im);mask=ImageOps.mirror(mask)
   if rg.random()<.5:im=ImageOps.flip(im);mask=ImageOps.flip(mask)
  result={'x':tensor(im),'y':torch.from_numpy(np.array(mask,dtype=np.int64,copy=True)),'i':i}
  if not self.train:result['native']=torch.from_numpy(native.astype(np.int64))
  return result
class TargetImagesOnly(Dataset):
 def __init__(self,rows,seed,reference=False):
  import multiprocessing as mp
  assert all(set(r).issubset({'dataset','sample_id','official_split','image_path','width','height','image_sha256','pixel_sha256'}) for r in rows)
  self.rows=rows;self.seed=seed;self.reference=reference;self.epoch=mp.Value('i',0)
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];rg=rng_for(self.seed,self.epoch.value,r['sample_id'])
  im=(decoded if self.reference else cached_decoded)(r['image_path'],False)
  if rg.random()<.5:im=ImageOps.mirror(im)
  if rg.random()<.5:im=ImageOps.flip(im)
  strong=ImageEnhance.Brightness(im).enhance(rg.uniform(.7,1.3));strong=ImageEnhance.Contrast(strong).enhance(rg.uniform(.7,1.3));strong=ImageEnhance.Color(strong).enhance(rg.uniform(.7,1.3))
  return {'weak':tensor(im),'strong':tensor(strong),'i':i}

class LegacyShuffle(RandomSampler):
    def __iter__(self):
        # The legacy single-worker DataLoader drew one int64 worker base seed
        # from the same generator before every sampler iteration.
        torch.empty((),dtype=torch.int64).random_(generator=self.generator)
        return super().__iter__()


class PairedDataset(Dataset):
    def __init__(self,source,anchor,unlabeled):
        self.datasets=(source,anchor,unlabeled)

    def __getitem__(self,index_batches):
        from torch.utils.data import default_collate
        return tuple(default_collate([ds[i] for i in ids]) if ds is not None else None
                     for ds,ids in zip(self.datasets,index_batches))

    def __len__(self):
        return len(self.datasets[0])

class StepSampler:
    def __init__(self,dataset,seed):
        from torch.utils.data import BatchSampler
        self.datasets=dataset.datasets
        self.seed=seed
        self.generators=[torch.Generator() if ds is not None else None for ds in self.datasets]
        self.batches=[BatchSampler(LegacyShuffle(ds,generator=g),bs,drop_last=False) if ds is not None else None
                      for ds,g,bs in zip(self.datasets,self.generators,(12,4,12))]

    def set_epoch(self,epoch):
        for i,(ds,g,increment) in enumerate(zip(self.datasets,self.generators,(1009,1013,1019))):
            if ds is not None:
                ds.epoch.value=epoch
                g.manual_seed(self.seed+i+epoch*increment)

    def __len__(self):
        return len(self.batches[0])

    def __iter__(self):
        def cycles(sampler):
            while True:
                if sampler is None:
                    yield None
                else:
                    yield from sampler
        anchors,unlabeled=map(cycles,self.batches[1:])
        for source in self.batches[0]:
            yield source,next(anchors),next(unlabeled)

def paired_loader(source,anchor,unlabeled,seed,reference=False):
    dataset=PairedDataset(source,anchor,unlabeled)
    sampler=StepSampler(dataset,seed)
    workers=torch.Generator().manual_seed(seed+24681357)
    dataloader=DataLoader(dataset,batch_size=None,sampler=sampler,num_workers=4,pin_memory=True,
                          persistent_workers=True,prefetch_factor=1 if reference else 2,timeout=120,generator=workers)
    return dataloader,sampler
