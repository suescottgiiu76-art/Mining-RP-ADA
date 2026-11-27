"""Local models exposing the same B0 training and feature interface."""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F

from design import PLAN, PRE, load

class Bottleneck(nn.Module):
    expansion=4
    def __init__(self,in_ch,ch,stride):
        super().__init__()
        self.conv1=nn.Conv2d(in_ch,ch,1,bias=False)
        self.bn1=nn.BatchNorm2d(ch)
        self.conv2=nn.Conv2d(ch,ch,3,stride=stride,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(ch)
        self.conv3=nn.Conv2d(ch,ch*4,1,bias=False)
        self.bn3=nn.BatchNorm2d(ch*4)
        self.downsample=(nn.Sequential(nn.Conv2d(in_ch,ch*4,1,stride=stride,bias=False),nn.BatchNorm2d(ch*4))
                         if stride!=1 or in_ch!=ch*4 else None)
    def forward(self,x):
        identity=x if self.downsample is None else self.downsample(x)
        x=F.relu(self.bn1(self.conv1(x)),inplace=True)
        x=F.relu(self.bn2(self.conv2(x)),inplace=True)
        return F.relu(self.bn3(self.conv3(x))+identity,inplace=True)

class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,64,7,stride=2,padding=3,bias=False)
        self.bn1=nn.BatchNorm2d(64)
        inp=64
        for idx,(planes,n) in enumerate(zip((64,128,256,512),(3,4,6,3)),1):
            stride=1 if idx==1 else 2
            block=[Bottleneck(inp,planes,stride)]
            inp=planes*4
            block.extend(Bottleneck(inp,planes,1) for _ in range(n-1))
            setattr(self,f'layer{idx}',nn.Sequential(*block))
    def forward(self,x):
        x=F.max_pool2d(F.relu(self.bn1(self.conv1(x)),inplace=True),3,stride=2,padding=1)
        low=self.layer1(x)
        return low,self.layer4(self.layer3(self.layer2(low)))

def project(input_ch,out_ch,size=1,dilation=1):
    return nn.Sequential(nn.Conv2d(input_ch,out_ch,size,padding=dilation if size==3 else 0,dilation=dilation,bias=False),
                         nn.GroupNorm(8,out_ch),nn.ReLU(inplace=True))

class DeepLabLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=ResNet50()
        self.low=project(256,32)
        self.representation=project(2048,256)
        self.context=nn.ModuleList([project(256,64),*[project(256,64,3,d) for d in (3,6,9)]])
        self.pool=project(256,64)
        self.merge=project(320,96)
        self.mask=nn.Sequential(project(128,64,3),nn.Dropout(.1),nn.Conv2d(64,2,1))
    def forward(self,pixel_values,output_hidden_states=False):
        low,x=self.encoder(pixel_values)
        x=self.representation(x)
        all_context=[part(x) for part in self.context]
        pooling=self.pool(F.adaptive_avg_pool2d(x,1)).expand(-1,-1,*x.shape[-2:])
        z=self.merge(torch.cat([*all_context,pooling],dim=1))
        z=F.interpolate(z,size=low.shape[-2:],mode='bilinear',align_corners=False)
        result=self.mask(torch.cat([z,self.low(low)],dim=1))
        return SimpleNamespace(logits=result,hidden_states=(x,) if output_hidden_states else None)

def make_model(backbone, checkpoint=None):
    if backbone=='b0':
        if checkpoint is None:
            from cuda_model import load_segformer_b0
            return load_segformer_b0(PRE)[0].cuda()
        from evaluate_all import model_from
        return model_from(checkpoint)[0]
    model=DeepLabLocal()
    if checkpoint is None:
        p=Path(load(PLAN)['second_encoder'])
        raw=torch.load(p,map_location='cpu',weights_only=True)
        model.encoder.load_state_dict({k:v for k,v in raw.items() if not k.startswith('fc.')},strict=True)
    else:
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    return model.cuda()
