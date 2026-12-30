"""Physical collar measurement. Never infer actual spacing from the file's scale metadata."""
import numpy as np
def pitch(x,m):
    g=np.asarray(x,float);m=np.asarray(m,bool)
    if x.shape!=m.shape+(3,) or m.ndim!=2 or not m.any():raise ValueError('shape or empty hole')
    ii,jj=np.where(m)
    if min(ii.min(),jj.min(),m.shape[0]-1-ii.max(),m.shape[1]-1-jj.max())<2:raise ValueError('missing collar')
    crop=np.s_[ii.min()-2:ii.max()+3,jj.min()-2:jj.max()+3]
    g=g[crop];seen=~m[crop]
    if not np.isfinite(g[seen]).all() or np.min(g[seen])<0:raise ValueError('invalid known vertices')
    delta=[]
    for axis in (0,1):
        u=np.swapaxes(g,0,axis);v=np.swapaxes(seen,0,axis)
        ok=v[1:]&v[:-1]
        d=np.linalg.norm(u[1:][ok]-u[:-1][ok],axis=1)
        if not len(d):raise ValueError('no usable edges')
        delta.append(float(np.median(d)))
    return tuple(delta)
def allowed(x,m):
    return all(15.<=d<=25. for d in pitch(x,m))
