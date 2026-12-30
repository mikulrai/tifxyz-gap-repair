"""Chart-centered depth, local structure tensors and geometric constraints.

An input is a complete prior and a binary mask denoting the vertices estimated
by that prior. Every measurement uses only this surface and CT values.
"""
from functools import lru_cache
import hashlib, json
from pathlib import Path
import numpy as np
import slopes as s
D=Path(__file__).resolve().parent
L=21
AUX=8*L
DIM=AUX+8
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normals(base):
    u,v=np.gradient(base.astype('f8'),axis=(-3,-2))
    return s._unit(np.cross(u,v))
def planes(x,signal,r,y,mask,cfg):
    # x is where CT was sampled. y is the output of a fixed analytic
    # inclination estimator. Only normal residuals from y enter.
    n=normals(x)
    h=np.sum((y-x)*n,axis=2)
    H=s._spline(2)[0]
    hi=s._projection(cfg.subdivisions,cfg.width)
    zm=hi@(hi@r.reshape(len(r),-1)).reshape(17,len(r),-1)
    zm=zm.reshape(17,17,L)
    center=zm.mean();scale=max(3.,float(zm.std()))
    z=(zm-center)/scale
    cm=np.abs(H)@mask.astype(float)@np.abs(H).T
    known=cm<1e-8
    check(known.sum()>=64,'known reference profiles')
    ref=np.broadcast_to(z[known].mean(0),z.shape)
    xx,xy,yy,xz,yz,zz=signal.reshape(6,17,17,L)
    energy=max(.1,float(zz.mean()));den=zz+energy*.20
    def energy_map(t):return np.log(1.+3.*t/energy)-1.
    fields=[z,ref,energy_map(zz),energy_map(xx+yy),
            xz/den*4,yz/den*4,(xx-yy)/(xx+yy+energy*.15)*3,xy/(xx+yy+energy*.15)*6]
    u,v=np.gradient(x,axis=(0,1))
    pitch=(np.linalg.norm(u,axis=2)+np.linalg.norm(v,axis=2))*.5
    curvature=np.zeros((11,11))
    curvature[1:-1,1:-1]=((x[1:-1,2:]+x[1:-1,:-2]+x[2:,1:-1]+x[:-2,1:-1]-4*x[1:-1,1:-1])*n[1:-1,1:-1]).sum(-1)
    spread=np.sqrt(((u*n).sum(-1)**2+(v*n).sum(-1)**2)) # numerical orthogonality only
    check(spread.max()<1.e-5,'parallel frame')
    bend=(np.linalg.norm(np.gradient(n,axis=0),axis=2)+np.linalg.norm(np.gradient(n,axis=1),axis=2))
    _,rough,med=s._rim(x,mask,n,s._layout(mask.tobytes()))
    local=[H@h@H.T,(H@curvature@H.T)*.3,H@mask.astype(float)@H.T,
           np.minimum(cm,1.),known,(H@pitch@H.T-15.)/5.,H@bend@H.T*6.,np.full((17,17),rough*.5)]
    data=np.concatenate(fields+[np.stack(local,axis=-1)],axis=-1)
    check(data.shape==(17,17,DIM) and np.isfinite(data).all(),'invalid feature vector')
    return np.clip(data,-8.,8.).astype('f2')
def measure(p,m,ct,origin,cfg=s.Settings()):
    x,mask=s._validate(p,m)
    skip=(None,p.astype('f4'),0.)
    if ct is None or not mask.any():return skip
    if ct.dtype!=np.uint8 or ct.ndim!=3 or not np.isfinite(origin).all():raise ValueError('scan')
    r=s._rays(x,ct,np.asarray(origin,float),cfg)
    if r is None:return skip
    signal=s._signal(r,cfg)
    y,scale=s._reconstruct(x,mask,r,signal,cfg)
    feats=planes(x,signal,r,y,mask,cfg)
    check(np.array_equal(y[~mask],x[~mask]),'proposal moved known vertices')
    return feats,y.astype('f4'),float(scale)
def apply(base,mask,step,relax=True):
    check(step.shape==(7,7) and np.isfinite(step).all(),'invalid normal corrections')
    x=base.astype(float)
    full=np.pad(step.astype(float),2)
    n=normals(x)
    y=x.copy()
    y[mask]+=full[mask,None]*n[mask]
    if relax:
        u,v=np.gradient(x,axis=(0,1))
        layout=s._layout(mask.tobytes())
        ratio,_,med=s._rim(x,mask,n,layout)
        y[mask]+=ratio**2*s._metric_update(y,n,u,mask,layout,med)
    z,a=s._safe(x,mask,y)
    out=z.astype('f4')
    check(np.array_equal(out[~mask],base[~mask]) and np.isfinite(out).all(),'output')
    return out,a
def dataset(path,partial=False):
    ledger=path/'complete.json'
    if partial:files={p.name:sha(p) for p in sorted(path.glob('[0-9]*.json'))}
    else:files=json.loads(ledger.read_text())
    start=0
    for fname,checksum in sorted(files.items()):
        f=path/fname
        check(sha(f)==checksum,'chunk metadata')
        rec=json.loads(f.read_text())
        check(rec['program']==sha(Path(__file__)) and rec['tilt']==sha(D/'slopes.py'),'observer changed')
        part=f.with_suffix('.npz')
        check(sha(part)==rec['output'],'feature digest')
        d=dict(np.load(part,allow_pickle=False))
        stop=start+len(d['id'])
        np.testing.assert_array_equal(d['sample'],np.arange(start,stop))
        check(rec['start']==start and rec['stop']==stop,'order')
        yield d,rec
        start=stop
