"""Pure inference. The same routine is used by research comparisons and the TifXYZ operator.

Height conventions are explicit. Positive is row-tangent crossed with
column-tangent. The profile network was trained with the opposite sign.
"""
from pathlib import Path
import json
import numpy as np
from observer import D,check,sha,apply,normals,DIM
from spacing import pitch
def load_recipe(path,check_training=False):
    import torch
    info=json.loads(path.read_text())
    nets={}
    for name,item in info['models'].items():
        location=(path.parent/item['path']).resolve()
        check(name.isidentifier() and item['kind'] in ('profiles','flow'),'model key')
        check(sha(location)==item['sha256'],'checkpoint digest mismatch '+name)
        if item['kind']=='flow':
            from model import load
            net,meta=load(location)
            deps=meta['source']
            check(deps['slopes.py']==sha(D/'slopes.py') and deps['observer.py']==sha(D/'observer.py') and deps['model.py']==sha(D/'model.py'),'flow feature code')
            if check_training:
                check(all(sha(D/k)==v for k,v in deps.items()),'training source changed')
        else:
            from network import restore
            net,meta=restore(location)
            net=net.to(memory_format=torch.channels_last)
            if check_training:
                check(all(sha(D.parent/'profilefit'/k)==v for k,v in meta['sources'].items()),'profile code')
        check(not meta['partial'],'training incomplete')
        nets[name]=(net,meta)
    for name,cfg in info['methods'].items():
        check(name.isidentifier() and name not in ('tilt','infill'),'method name')
        check(cfg['pitch'] in ('all','gate','shrink'),'pitch strategy')
        q=cfg['weights']
        check(all(k in nets or k=='tilt' for k in q) and np.isclose(sum(q.values()),1.) and min(q.values())>=0,'weights')
    return info,nets
def common(d):
    x=d['infill'];m=d['mask']
    check(x.dtype==np.float32 and x.shape[1:]==(11,11,3),'geometry')
    check(m.dtype==bool and m.shape==x.shape[:3] and m[:,2:9,2:9].sum()==m.sum(),'mask')
    check(np.isfinite(x).all() and (x>=0).all(),'invalid prior')
    check(d['available'].dtype==bool and len(d['available'])==len(x),'availability')
    check(d['x'].shape==(len(x),17,17,DIM) and np.isfinite(d['x']).all(),'slope representation')
    check(d['p_tilt'].shape==x.shape and np.array_equal(d['p_tilt'][~m],x[~m]),'initial conditions')
    spacing=np.array([pitch(x0,m0) for x0,m0 in zip(x,m)])
    allowed=np.all((spacing>=15.)&(spacing<=25.),axis=1)
    ok=d['available']
    return dict(pitch=spacing,coarse=allowed,available=ok)
def steps(bundle,d,allow_overlap=False):
    import torch
    info,nets=bundle
    pred={};masks={}
    x=torch.from_numpy(d['x'].astype('f4'))
    active=d['available']
    if 'p_tilt' in d:
        raw=d['p_tilt'].astype(float)-d['infill'].astype(float)
        pred['tilt']=(raw*normals(d['infill'])).sum(-1)[:,2:9,2:9]
        masks['tilt']=active
    xx=None
    with torch.inference_mode():
        for name,(net,meta) in nets.items():
            cfg=info['models'][name];k=cfg['kind']
            count=cfg.get('views',info.get('views',16))
            if not allow_overlap:
                check('id' in d and not set(d['id']).intersection(meta['train_ids']),'training ID present')
            if k=='flow':
                from model import ensemble
                v=ensemble(net,x,count).numpy();ok=active
            else:
                from network import estimate
                from features import view
                if 'infill_ct' not in d and (meta['net']['mode'] not in ('photo','geometry') or meta['net']['anchor']):
                    raise ValueError('profile control requires the dense proposal')
                if xx is None:
                    r=d if 'infill_ct' in d else dict(d,infill_ct=d['infill'])
                    xx=torch.from_numpy(view(r)[0])
                v=-estimate(net,xx,count).numpy();ok=d['base_ok']
            check(np.isfinite(v).all() and v.shape==(len(x),7,7),'height prediction')
            pred[name]=v.astype('f8');masks[name]=ok
    return pred,masks
def combine(d,meta,pred,masks,cfg):
    x=d['infill'];m=d['mask']
    z=sum(w*pred[k] for k,w in cfg['weights'].items())
    active=np.logical_and.reduce([masks[k] for k in cfg['weights']])
    if cfg['pitch']=='gate':active=active&meta['coarse']
    if cfg['pitch']=='shrink':
        gain=np.clip(np.sqrt(np.prod(meta['pitch'],1))/20.,0.,1.)
        z=z*gain[:,None,None]**2
    z=z*float(cfg.get('gain',1.))
    y=x.copy();scales=np.zeros(len(x))
    for i in np.flatnonzero(active):
        y[i],scales[i]=apply(x[i],m[i],z[i],cfg.get('plane',True))
    check(np.isfinite(y).all() and np.array_equal(y[~m],x[~m]),'changed visible cell')
    np.testing.assert_array_equal(y[~active],x[~active])
    return y,scales
def predict(bundle,d,allow_overlap=False,heights=False):
    info,nets=bundle
    result=common(d)
    pred,masks=steps(bundle,d,allow_overlap)
    for name,cfg in info['methods'].items():
        y,amount=combine(d,result,pred,masks,cfg)
        result['p_'+name]=y
        result['scale_'+name]=amount
    if heights:
        for name,y in pred.items():
            result['z_'+name]=y.astype('f4')
            result['available_'+name]=masks[name]
    return result
