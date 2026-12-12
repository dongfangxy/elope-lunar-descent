"""Re-match distant event frames after compensating for motion and perspective."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid

from data18 import inputs, path, OUT, ROOT, OLD, load
from solver import fit, C, F

K = np.array([[F, 0., C], [0., F, C], [0., 0., 1.]])
INV = np.linalg.inv(K)


def prior_all():
    base = load(ROOT / 'outputs/submission_opt1_cmax_smooth.json')
    with np.load(OLD / 'exp01-vertical-observation/results/train_pair.npz') as f:
        train = f['baseline']
    return np.concatenate((train, np.array([[base[str(i)][k] for k in ('vx','vy','vz')]
                                           for i in range(28, 93)]).transpose(0,2,1)))


def homography(ra, rb, height, delta):
    return K @ rb.T @ (np.eye(3) - np.outer(delta/height, [0.,0.,1.])) @ ra @ INV


def frames(t, R, h, v, i, second_order=False, events=None):
    # Warp events to their timestamp by a first-order pixel velocity,
    # with bilinear splatting into two polarity channels.
    with np.load(path(i)) as f:
        e = f['events'] if events is None else events
        ts = f['timestamps']
    t_us = np.ascontiguousarray(e['t'])
    dt = np.diff(t).mean()
    half = min(.45, dt*.95)
    left, right = np.searchsorted(t_us, (ts+np.array([[-half],[half]]))*1e6)
    derivative = np.gradient(R, t, axis=0)
    second = np.gradient(derivative, t, axis=0)
    acc = np.gradient(v, t, axis=0)
    output = []
    for k in range(len(t)):
        seg = e[left[k]:right[k]]
        ds = seg['t'].astype(float)*1e-6-ts[k]
        # H(t+ds -> t) for static points on a local plane.
        M = K @ R[k].T @ (derivative[k]+np.outer(v[k]/h[k], R[k,2])) @ INV
        x, y = seg['x'].astype(float), seg['y'].astype(float)
        z = 1 + ds*(M[2,0]*x+M[2,1]*y+M[2,2])
        u = x + ds*(M[0,0]*x+M[0,1]*y+M[0,2])
        w = y + ds*(M[1,0]*x+M[1,1]*y+M[1,2])
        if second_order:
            # Second-order expansion of (I + delta e_z^T / (h-delta_z)) R(t+ds).
            dv = acc[k]*.5 + v[k]*v[k,2]/h[k]
            B = K @ R[k].T @ (second[k]*.5 + np.outer(dv/h[k],R[k,2]) +
                              np.outer(v[k]/h[k],derivative[k,2])) @ INV
            ds2 = ds**2
            u += ds2*(B[0,0]*x+B[0,1]*y+B[0,2])
            w += ds2*(B[1,0]*x+B[1,1]*y+B[1,2])
            z += ds2*(B[2,0]*x+B[2,1]*y+B[2,2])
        u, w = u/z, w/z
        ok = (u>=0)&(u<199)&(w>=0)&(w<199)
        u,w = u[ok],w[ok]
        x,y = u.astype(int), w.astype(int)
        a,b = u-x,w-y
        idx = (seg['p'][ok]>0).astype(int)*40000 + y*200 + x
        def splat(s, weight):
            return np.bincount(idx+s, weight, minlength=80000)
        hist = splat(0,(1-a)*(1-b))+splat(1,a*(1-b))+splat(200,(1-a)*b)+splat(201,a*b)
        channels = np.log1p(hist.reshape(2,200,200).transpose(1,2,0)).astype('f4')
        img = cv2.GaussianBlur(channels, (5,5), .85)
        img = np.dstack((img, img.mean(axis=2)))
        output.append((np.clip(img*(240/max(.1,np.percentile(img,99.8))),0,255)).astype('u1'))
    return output


def correspond(fr, t, R, h, v, stride):
    from vision import patch, inside
    pos = cumulative_trapezoid(v, t, axis=0, initial=0.)
    matches = []
    for j in range(1, len(t)-stride-1):
        k = j + stride
        H = homography(R[j],R[k],h[j],pos[k]-pos[j])
        a = fr[j]
        b = cv2.warpPerspective(fr[k], H, (200,200), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        corners = cv2.goodFeaturesToTrack(a[:,:,2], maxCorners=140, qualityLevel=.01, minDistance=7, blockSize=5)
        if corners is None:
            continue
        p = corners.reshape(-1,2)
        p = p[inside(p) & inside(cv2.perspectiveTransform(p[:,None,:],H).reshape(-1,2))]
        if not len(p):
            continue
        opts = dict(winSize=(15,15), maxLevel=1,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
        z, rev, _ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
        fb = np.linalg.norm(z-p,axis=1)
        valid = inside(q) & (fb < .8) & (ok.ravel()>0) & (rev.ravel()>0)
        if not np.any(valid):
            continue
        p,q,fb = p[valid],q[valid],fb[valid]
        x,y = patch(a,p),patch(b,q)
        corr = (x*y).sum(1)/np.maximum(1e-8,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
        dst = cv2.perspectiveTransform(q[:,None,:], H).reshape(-1,2)
        rows = np.column_stack((np.full(len(p),j),p,dst,fb,corr))
        matches.append(rows[inside(dst) & (corr>.60)])
    return np.vstack(matches) if matches else np.empty((0,7))


def build(i):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    t,R,h = inputs(i)
    with np.load(OUT/'matches.npz') as matches:
        p = matches[str(i)]
    v,_ = fit(t,R,h,p,prior_all()[i],burn=1.,parallel=.5)
    fr = frames(t,R,h,v,i)
    obs = [correspond(fr,t,R,h,v,s) for s in (3,6)]
    return v, *obs


if __name__ == '__main__':
    import sys
    split = sys.argv[1]
    ids = {'train':range(28), 'test':range(28,93)}[split]
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for i, (v,p,q) in zip(ids,pool.map(build,ids)):
            rows.update({f'v{i}':v, f's3_{i}':p, f's6_{i}':q})
            print(i,len(p),len(q),flush=True)
    np.savez_compressed(OUT / f'long_{split}.npz', **rows)
