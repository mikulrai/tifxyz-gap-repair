import numpy as np
from mesh.subgrid import support,probe

def require(x,s):
    if not x:raise ValueError(s)

def unit(x):return x/np.maximum(1.e-8,np.linalg.norm(x,axis=-1,keepdims=True))

def normal_maps(x):
    u,v=np.gradient(x,axis=(1,2))
    n=unit(np.cross(v,u))
    r=np.linalg.norm(u,axis=-1)
    c=np.linalg.norm(v,axis=-1)
    curv=np.zeros_like(r)
    c1=x[:,2:,1:-1]+x[:,:-2,1:-1]+x[:,1:-1,2:]+x[:,1:-1,:-2]-4*x[:,1:-1,1:-1]
    curv[:,1:-1,1:-1]=np.sum(c1*n[:,1:-1,1:-1],axis=-1)
    return n,curv,(r+c)*.5

def view(d):
    # Compute only observed geometry, prediction and scan features.
    a=d['infill'].astype('f8')
    q=d['infill_ct'].astype('f8')
    m=d['mask'].astype(bool)
    require(len(a)>0 and a.shape[1:]==(11,11,3) and q.shape==a.shape and m.shape==a.shape[:-1],'input shapes')
    require(np.isfinite(a+q).all() and np.array_equal(a[~m],q[~m]),'bad geometry')
    rr=d['profiles']
    require(rr.shape==(len(a),3,33,33,49) and rr.dtype==np.uint8,'profile shape')
    avg=rr[:,0,:,:,::2].astype('f4')
    sd=rr[:,1,:,:,::2].astype('f4')
    center=rr[:,2,:,:,::2].astype('f4')
    n,h,pitch=normal_maps(a)
    qstep=np.sum((q-a)*n,axis=-1).astype('f4')
    P=support(7)[0].astype('f4')
    def dense(v):return (P@v.astype('f4')@P.T).astype('f4')
    aP=abs(P)
    r=aP@m.astype('f4')@aP.T
    known=(r==0)[...,None]
    mean=np.sum(known*avg,axis=(1,2),keepdims=True)/np.maximum(1,known.sum(axis=(1,2),keepdims=True))
    mean=mean.astype('f4')
    ref=np.broadcast_to(mean,avg.shape)
    # The log-intensity zero point is different across acquisitions. Normalize
    # against each chart rather than absolute scan brightness.
    mu=ref.mean(axis=3,keepdims=True)[:,:1,:1]
    s=np.maximum(8.,avg.std(axis=(1,2,3),keepdims=True)).astype('f4')
    scans=np.concatenate([(avg-mu)/s,(ref-mu)/s,sd/s,(center-avg)/s],axis=-1)
    hints=np.stack([dense(qstep),dense(h)*.33,dense(m),np.minimum(1.,r),known[...,0],(dense(pitch)-15)*.2],axis=-1)
    inputs=np.concatenate([scans,hints],axis=-1)
    require(inputs.shape==(len(a),33,33,106) and np.isfinite(inputs).all(),'features')
    return np.clip(inputs,-6.,6.).astype('f4'),n,qstep


def evidence(a,ct,origin):
    if ct is None:return None
    try:raw=probe(a,ct,origin)[0]
    except ValueError as err:
        if 'Insufficient CT margin' in str(err):return None
        raise
    feats=np.stack([raw.mean(-1),raw.std(-1),raw[:,:,0]],0)
    return np.clip(np.rint(feats.reshape(3,33,33,49)),0,255).astype('u1')
