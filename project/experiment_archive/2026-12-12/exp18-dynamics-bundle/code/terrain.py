"""Interpolate surface heights along the projected range-meter footprint."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree
from data18 import unitz


def local_depth(t, R, h, p, v):
    pos = cumulative_trapezoid(v,t,axis=0,initial=0.)
    surface = pos + R[:,:,2]*(h/R[:,2,2])[:,None]
    j = p[:,0].astype(int)
    ray = unitz(p[:,1:3], R[j])
    xy = pos[j,:2] + ray*h[j,None]
    dist, ix = cKDTree(surface[:,:2]).query(xy,k=8)
    w = 1./(dist**2 + (h[j,None]*.03)**2)
    ground = (w*surface[ix,2]).sum(1)/w.sum(1)
    dz = np.clip(ground - surface[j,2], -.1*h[j], .1*h[j])
    return h[j] + dz
