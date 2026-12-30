"""A D4 and normal-sign ensemble for oriented scans.

A turn acts on both the sampled field and the components of its structure
tensor. The last two directional planes are trace-free in-plane components.
"""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from functools import lru_cache
import numpy as np,json
from observer import L,AUX,DIM,check
def spatial(x,k,h,inverse=False):
    if inverse:
        x=torch.rot90(x,-k,(1,2))
        return x.flip(2) if h else x
    return torch.rot90(x.flip(2) if h else x,k,(1,2))
@lru_cache(maxsize=32)
def action(k,h,s):
    check(k in range(4) and h in (0,1) and s in (-1,1),'transform')
    m=np.arange(DIM)
    sign=np.ones(DIM,dtype='f4')
    idx=m[:AUX].reshape(8,L)
    factor=sign[:AUX].reshape(8,L)
    if s<0:
        idx[:]=idx[:,::-1].copy()
        factor[4:6]*=-1
        sign[AUX:AUX+2]=-1
    if h:
        factor[5]*=-1
        factor[7]*=-1
    for step in range(k):
        idx[[4,5]]=idx[[5,4]]
        factor[[4,5]]=factor[[5,4]]
        factor[4]*=-1
        factor[6:8]*=-1
    return torch.from_numpy(m),torch.from_numpy(sign)
def transform(x,k,h,s):
    m,sign=action(k,h,s)
    return spatial(x,k,h).index_select(-1,m.to(x.device))*sign.to(x.device)
class Res(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(w,w,3,1,1,bias=False),nn.GroupNorm(w//8,w),nn.SiLU(),
                             nn.Conv2d(w,w,3,1,1,bias=False),nn.GroupNorm(w//8,w))
    def forward(self,x):return F.silu(x+.55*self.f(x))
def channels(mode):
    groups={'signals':range(8),'nodisp':range(8),'axial':(0,1,2,3),'slopes':(2,3,4,5,6,7),'narrow':range(8),'geometry':()}[mode]
    idx=[]
    for k in groups:
        depth=np.arange(L)
        if mode=='narrow':depth=depth[4:-4]
        idx.extend(list(L*k+depth))
    offset=1 if mode in ('nodisp','geometry') else 0
    return torch.tensor(idx+list(range(AUX+offset,DIM)),dtype=torch.long)
class FlowNet(nn.Module):
    def __init__(self,mode='signals',width=32,depth=3,anchor=.65,limit=8.):
        super().__init__()
        self.config=dict(mode=mode,width=width,depth=depth,anchor=anchor,limit=limit)
        self.anchor=anchor
        self.limit=limit
        if mode in ('nodisp','geometry'):check(anchor==0,'anchor would leak displacement')
        w=width
        self.register_buffer('cols',channels(mode),persistent=False)
        self.net=nn.Sequential(
            nn.Conv2d(len(self.cols),w,1),nn.SiLU(),
            *[Res(w) for _ in range(depth)],
            nn.Conv2d(w,2*w,3,2,1,bias=False),nn.GroupNorm(w//4,2*w),nn.SiLU(),
            *[Res(2*w) for _ in range(depth)],
            nn.Conv2d(2*w,1,3,1,1))
        nn.init.normal_(self.net[-1].weight,std=.003)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        z=x[:,2:-2:2,2:-2:2,AUX]*self.anchor
        raw=self.net(x.index_select(-1,self.cols).permute(0,3,1,2))[:,0,1:-1,1:-1]
        return self.limit*torch.tanh((raw+z)/self.limit)
def ensemble(net,x,count=16):
    check(count in (1,2,4,8,16),'TTA')
    poses=[(k,h,s) for k,h in [(0,0),(2,1),(3,0),(1,1),(2,0),(0,1),(1,0),(3,1)] for s in [1,-1]]
    return torch.stack([spatial(net(transform(x,k,h,s)),k,h,True)*s for k,h,s in poses[:count]],0).mean(0)
def save(net,path,info):
    weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    meta=json.dumps(dict(info,net=net.config),sort_keys=True,allow_nan=False)
    np.savez_compressed(path,**weights,config=meta)
def load(path):
    with np.load(path,allow_pickle=False) as d:
        cfg=json.loads(str(d['config']))
        model=FlowNet(**cfg['net'])
        model.load_state_dict({k:torch.from_numpy(d[k]) for k in d if k!='config'},strict=True)
    return model.to(memory_format=torch.channels_last).eval(),cfg
