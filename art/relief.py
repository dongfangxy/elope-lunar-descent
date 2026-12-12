"""Build an explicitly illustrative, deterministic lunar height field in metres.
No external images or learned textures. Not a reconstruction of the benchmark site.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
rng=np.random.default_rng(62573211)
n=1800
u=np.linspace(-1,1,n)
x=1200*u+5600*u**5
u=np.linspace(0,1,1760)
y=-110+1100*u+6650*u**5+23800*u**16
X,Y=np.meshgrid(x,y)
Z=-(X**2+Y**2)/(2*1737400.)
for scale in (1400,600,300,135,60,26,11,6,3):
    grid=rng.normal(size=(512,512))
    Z+=scale**.80*.032*map_coordinates(grid,[Y/scale+136.71,X/scale+101.3],order=3,mode='grid-wrap')
def crater(cx,cy,r,aspect=1.0):
    a,b=np.searchsorted(x,[cx-1.85*r,cx+1.85*r])
    c,d=np.searchsorted(y,[cy-1.85*r,cy+1.85*r])
    if b-a<3 or d-c<3:return
    dx=(x[None,a:b]-cx)/r
    dy=(y[c:d,None]-cy)/r
    ang=np.arctan2(dy,dx)
    s=np.hypot(dx,dy/aspect)*(1+.016*np.sin(5*ang+cx)+.008*np.cos(11*ang+cy))
    # Concave bowls, rounded rims and a thin ejecta apron.
    bowl=-.23*np.maximum(1-s*s,0)**1.5
    rim=.044*np.exp(-((s-.996)/.19)**2)
    ejecta=.022*np.exp(-np.maximum(0,s-1)*4)*np.minimum(1,s**6)
    Z[c:d,a:b]+=r*(bowl+rim+ejecta)*(1+.15*np.cos(3*ang+cy))
for i in range(210):
    r=np.exp(rng.uniform(np.log(45),np.log(580)))
    crater(rng.uniform(-5200,5200),rng.uniform(1100,9000),r,rng.uniform(.91,1.09))
for pos in [(145,451,90),(-135,350,51),(33,660,66),(250,825,95),(-315,785,102),(414,1424,206),(-550,1752,176),(52,220,13)]:crater(*pos)
for i in range(7100):
    r=np.exp(rng.uniform(np.log(.83),np.log(13)))
    cy=rng.uniform(110,1700);cx=rng.uniform(-.8,.8)*cy
    crater(cx,cy,r,rng.uniform(.92,1.08))
np.savez_compressed(Path(__file__).with_name('surface.npz'),x=x,y=y,z=Z.astype('f4'))
