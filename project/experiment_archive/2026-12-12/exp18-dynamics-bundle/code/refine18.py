"""Second pass with updated motion and a quadratic within-frame warp."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from data18 import inputs, path, OUT
from solver import fit
from long_view import frames, correspond


def aligned(i, offset):
    t, R, _ = inputs(i)
    with np.load(path(i)) as f:
        rm = f['range_meter']
        times = f['timestamps']
    return t, R, np.interp(times+offset, *rm.T)*R[:,2,2]


def refine(i):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    split = 'train' if i < 28 else 'test'
    with np.load(OUT / f'long_{split}.npz') as f:
        initial, points = f[f'v{i}'], f[f's3_{i}']
    t,R,h = aligned(i,.1)
    v,_ = fit(t,R,h,points,initial,parallel=.3,noise=.12,burn=.25,tv=1.,stride=3,slope=.02)
    fr = frames(t,R,h,v,i,second_order=True)
    return v, *(correspond(fr,t,R,h,v,s) for s in (2,3,6))


if __name__ == '__main__':
    import sys
    split = sys.argv[1]
    ids = {'train':range(28), 'test':range(28,93)}[split]
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for i, (v,p,q,r) in zip(ids,pool.map(refine,ids)):
            rows.update({f'v{i}':v, f's2_{i}':p, f's3_{i}':q, f's6_{i}':r})
            print(i,len(p),len(q),len(r),flush=True)
    np.savez_compressed(OUT / f'refined_{split}.npz', **rows)
