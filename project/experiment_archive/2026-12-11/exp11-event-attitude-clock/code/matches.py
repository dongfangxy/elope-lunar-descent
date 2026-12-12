"""This module accepts only event images. No attitude, baseline, geometric seed, or labels."""
import cv2
import numpy as np
from common import library
library()
from vision import inside,patch,view

def link(a,b):
    pp=cv2.goodFeaturesToTrack(a[:,:,2],maxCorners=100,qualityLevel=.02,minDistance=7,blockSize=5)
    empty=lambda:(np.empty((0,2),'f8'),np.empty((0,2),'f8'),np.empty(0),np.empty(0))
    if pp is None:return empty()
    p=pp.reshape(-1,2);p=p[inside(p)]
    if not len(p):return empty()
    opt=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=0)
    def lk(im,jm,x):
        y,s,_=cv2.calcOpticalFlowPyrLK(im,jm,x.reshape(-1,1,2).copy(),None,**opt);return y.reshape(-1,2),s.ravel().astype(bool)
    y,ok=lk(a,b,p);ok &= inside(y);p,y=p[ok],y[ok]
    if not len(p):return empty()
    z,ok=lk(b,a,y);fb=np.linalg.norm(z-p,axis=1);ok &= inside(z)&(fb<=1.);p,y,fb=p[ok],y[ok],fb[ok]
    if not len(p):return empty()
    u,v=patch(a,p),patch(b,y);den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);cor=(u*v).sum(1)/np.maximum(den,1e-12);ok=(den>0)&(cor>=.62);p,y,fb,cor=p[ok],y[ok],fb[ok],cor[ok]
    order=np.lexsort((np.arange(len(p)),p[:,1],p[:,0]));return tuple(a[order].astype('f8') for a in (p,y,fb,cor))
def cells(p):return len(np.unique(np.floor(3*p/200).astype('i4'),axis=0))
