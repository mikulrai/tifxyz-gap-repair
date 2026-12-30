import numpy as np
from observer import check
from mesh.geometry import valid

def windows(h,w):
    check(1<=h<=7 and 1<=w<=7,'span')
    v,u=(7-h)//2,(7-w)//2
    starts=[(a,b) for a in range(8-h) for b in range(8-w)]
    return sorted(starts,key=lambda z:(abs(z[0]-v)+abs(z[1]-u),z))

def expand(roi,h,w):
    # The tight upper left of the hole is at [12,12].
    gap=~valid(roi[12:12+h,12:12+w])
    for tries,(v,u) in enumerate(windows(h,w)):
        z=roi[10-v:21-v,10-u:21-u]
        m=np.zeros((11,11),bool)
        m[2+v:2+v+h,2+u:2+u+w]=gap
        if np.array_equal(~valid(z),m):return z.copy(),m,v,u,tries
    return None
