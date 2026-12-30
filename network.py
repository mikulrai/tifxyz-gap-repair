"""A small 2-D surface-context regressor, including signed normal reversal and D4 views."""
import numpy as np
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
AUX=100
def channels(mode):
    chans=list(range(50))+list(range(AUX,106))
    if mode=='wide':chans=list(range(106))
    if mode=='minimal':chans=list(range(25))+list(range(AUX,106))
    if mode=='photo':chans=[i for i in chans if i!=100]
    if mode=='geometry':chans=list(range(101,106))
    return chans
def symmetry(x,sign):
    # A reflection of the scanner depth direction reverses the signs of
    # signed control-point displacements and the curvature in the same frame.
    a=x[:,:,:,:100].reshape(*x.shape[:3],4,25)
    if sign==1:return x
    return torch.cat([a.flip(-1).flatten(-2),-x[:,:,:,100:102],x[:,:,:,102:]],-1)
def rotate(x,k,reflect,inverse=False):
    if inverse:
        x=torch.rot90(x,-k,dims=(1,2))
        return x.flip(2) if reflect else x
    return torch.rot90(x.flip(2) if reflect else x,k,dims=(1,2))
class Residual(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.path=nn.Sequential(nn.Conv2d(w,w,3,1,1,bias=False),nn.GroupNorm(4,w),nn.SiLU(),
                                nn.Conv2d(w,w,3,1,1,bias=False),nn.GroupNorm(4,w))
    def forward(self,x):return F.silu(x+.45*self.path(x))
class Model(nn.Module):
    def __init__(self,width=24,mode='standard',depth=2,anchor=0.,scale=6.):
        super().__init__()
        self.options=dict(width=width,mode=mode,depth=depth,anchor=anchor,scale=scale)
        self.anchor=anchor;self.scale=scale
        w=width
        self.register_buffer('cols',torch.tensor(channels(mode)),persistent=False)
        self.net=nn.Sequential(
            nn.Conv2d(len(self.cols),w,1),nn.SiLU(),
            nn.Conv2d(w,w,3,2,1,bias=False),nn.GroupNorm(4,w),nn.SiLU(),
            *[Residual(w) for _ in range(depth)],
            nn.Conv2d(w,2*w,3,2,1,bias=False),nn.GroupNorm(8,2*w),nn.SiLU(),
            *[Residual(2*w) for _ in range(depth)],
            nn.Conv2d(2*w,1,3,1,1))
        nn.init.normal_(self.net[-1].weight,std=.005)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        # NHWC input, 33 → 17 → 9 mesh nodes. Outer knots retained only as context.
        p=x[:,:,:,100][:,4:-4:4,4:-4:4]*self.anchor
        x=torch.index_select(x,3,self.cols).permute(0,3,1,2)
        y=self.net(x)[:,0,1:-1,1:-1]
        return self.scale*torch.tanh((y+p)/self.scale)
def estimate(net,x,passes=1):
    if passes not in (1,2,4,8,16):raise ValueError('number of views')
    views=[(k,j,s) for k,j in [(0,False),(2,False),(1,True),(3,True),(1,False),(3,False),(0,True),(2,True)] for s in [1,-1]]
    preds=[]
    for k,f,s in views[:passes]:
        p=net(symmetry(rotate(x,k,f),s))
        preds.append(rotate(p,k,f,True)*s)
    return torch.stack(preds).mean(0)
def save(net,path,meta):
    raw={k:v.cpu().detach().numpy() for k,v in net.state_dict().items()}
    j=json.dumps(dict(meta,net=net.options),sort_keys=True,allow_nan=False)
    np.savez_compressed(path,**raw,config=j)
def restore(path,device='cpu'):
    with np.load(path,allow_pickle=False) as d:
        cfg=json.loads(str(d['config']))
        model=Model(**cfg['net'])
        model.load_state_dict({k:torch.from_numpy(d[k]) for k in d if k!='config'},strict=True)
    return model.to(device).eval(),cfg
