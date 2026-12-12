"""Image-only associations. Row-vector convention: camera ray @ R.T -> world."""
import cv2
import numpy as np

F, C, N = 241.4, 99.5, 200
OFF = np.stack(np.meshgrid(np.arange(-4,5),np.arange(-4,5)),axis=-1).reshape(1,81,2).astype('f4')


def rays(p):
    return np.column_stack(((p-C)/F,np.ones(len(p))))


def pix(r):
    return C+F*r[:,:2]/r[:,2,None]


def uvseed(p, ra, rb):
    x=rays(p) @ ra.T @ rb
    return np.where((x[:,2]>.1)[:,None],pix(x),-10000).astype('f4')


def ground(p,R,h):
    u=rays(p) @ R.T
    return h*u[:,:2]/np.where(u[:,2,None]>.1,u[:,2,None],np.nan)


def view(e,lo,hi):
    s=e[lo:hi]; key=(s['p']>0).astype(int)*N*N+s['y'].astype(int)*N+s['x'].astype(int)
    hist=np.bincount(key,minlength=2*N*N).reshape(2,N,N)
    pol=np.stack([cv2.GaussianBlur(np.log1p(ch).astype('f4'),(0,0),.8) for ch in hist],axis=-1)
    lim=max(.1,np.percentile(pol,99.5)); pol=np.rint(255*np.minimum(pol/lim,1)).astype('u1')
    avg=np.rint(pol.mean(axis=2)).astype('u1'); return np.dstack((pol,avg))


def inside(p):
    return np.isfinite(p).all(axis=1)&(p>=9).all(axis=1)&(p<=N-1-9).all(axis=1)


def patch(frame,p):
    coords=np.ascontiguousarray(p[:,None,:]+OFF,dtype='f4'); a=cv2.remap(frame[:,:,:2],coords,None,cv2.INTER_LINEAR).astype('f4')
    return (a-a.mean(axis=1,keepdims=True)).reshape(len(p),-1)


def step(a,b,p,ra,rb):
    n=len(p); dest=np.zeros_like(p); fb=np.full(n,np.inf); corr=np.zeros(n); ok=np.zeros(n,bool)
    if not n: return dest,ok,fb,corr
    seed=uvseed(p,ra,rb); ii=np.flatnonzero(inside(seed));
    if not len(ii): return dest,ok,fb,corr
    opt=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    def lk(im,jm,x,y):
        ans,st,_=cv2.calcOpticalFlowPyrLK(im,jm,x.reshape(-1,1,2).copy(),y.reshape(-1,1,2).copy(),**opt)
        return ans.reshape(-1,2),st.ravel().astype(bool)
    d,s=lk(a,b,p[ii],seed[ii]); dest[ii]=d; ii=ii[s&inside(d)]
    if not len(ii): return dest,ok,fb,corr
    back=uvseed(dest[ii],rb,ra); valid=inside(back); ii=ii[valid]
    if not len(ii): return dest,ok,fb,corr
    rev,st=lk(b,a,dest[ii],back[valid]); fb[ii]=np.linalg.norm(rev-p[ii],axis=1); ii=ii[st&inside(rev)&(fb[ii]<=1.)]
    if len(ii):
        u,v=patch(a,p[ii]),patch(b,dest[ii]); denom=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        corr[ii]=(u*v).sum(axis=1)/np.maximum(denom,1e-12); ok[ii]=(denom>0)&(corr[ii]>=.62)
    return dest,ok,fb,corr
