"""Direct quantitative plots from archived observations. No external imagery."""
from summary import *
from data18 import unitz, rot
from long_view import frames
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import cv2
cv2.setNumThreads(1); cv2.ocl.setUseOpenCL(False)
plt.rcParams.update({'font.family':'Arial','font.size':8.7,'axes.labelsize':9,'xtick.labelsize':8.3,
    'ytick.labelsize':8.3,'legend.fontsize':8.3,'legend.frameon':False,'axes.linewidth':.65,
    'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.65,'ytick.major.width':.65,
    'text.color':'#000000','axes.labelcolor':'#000000','axes.edgecolor':'#000000','xtick.color':'#000000',
    'ytick.color':'#000000','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True,
    'savefig.dpi':450,'axes.titleweight':'bold','axes.titlesize':9.3,'axes.titlelocation':'left',
    'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold'})
out=HERE.parent/'paper/figures'
out.mkdir(exist_ok=True,parents=True)
blue='#0072b2';orange='#ce5922';purple='#81519d';green='#007c72';gray='#647485';dark='#081424'
ice='#68e6f0';gold='#ffbc69';light='#b8cbd7';ink='#000000'
width=168
def sheet(height):
    f=plt.figure(figsize=(width/25.4,height/25.4));f.mm=height
    return f
def box(f,x,y,w,ht):
    return f.add_axes([x/width,1-(y+ht)/f.mm,w/width,ht/f.mm])
def label(f,x,y,letter,title='',color=ink):
    f.text(x/width,1-y/f.mm,letter+')',fontsize=10.2,fontweight='bold',va='top',color=color)
    if title:f.text((x+6)/width,1-(y+.18)/f.mm,title,fontsize=9.4,fontweight='bold',va='top',color=color)
def axis(a,grid=True):
    a.tick_params(direction='out',length=2.5,pad=2)
    if grid:a.grid(axis='y',color='#e1e7eb',lw=.6);a.set_axisbelow(True)
def save(f,n):
    for fmt in ['pdf','svg','png']:
        f.savefig(out/f'Fig{n}.{fmt}',dpi=450,facecolor='white')
    plt.close(f)
def event_rgb(pos,neg):
    rgb=np.array([8,18,34]) + np.sqrt(np.clip(pos,0,1))[...,None]*[50,199,221] + np.sqrt(np.clip(neg,0,1))[...,None]*[243,146,56]
    return np.minimum(rgb,255).astype('u1')
def montage():
    i=7
    t,R,ht=aligned(i,.1)
    with np.load(path(i)) as f:tr=f['traj'];ev=f['events']
    with np.load(OUT/'refined_train.npz') as f:seed=f['v7'];track=f['s3_7']
    u=tr[-1,:2]-tr[0,:2];u/=np.linalg.norm(u)
    orient=np.stack([u,[-u[1],u[0]]],1)
    loc=(tr[:,:2]-tr[0,:2])@orient
    foot=loc+(R[:,:2,2]@orient)*ht[:,None]/R[:,2,2,None]
    def project(x,y,z):return x+.38*y, z*.82+.355*y
    X,Y=project(*loc.T,-tr[:,2]);U,V=project(*foot.T,-tr[:,2]-ht)
    bounds=[-340,4970,-605,1970]
    nx,ny=3000,1455
    hist=np.zeros((ny,nx))
    us=ev['t'].copy()
    for j in range(0,120):
        lo,hi=np.searchsorted(us,(t[j]+np.array([-.033,.033]))*1e6)
        a=ev[lo:hi]
        xy=loc[j]+ht[j]*unitz(np.c_[a['x'],a['y']],R[j])@orient
        xx,yy=project(*xy.T,-tr[j,2]-ht[j])
        px=((xx-bounds[0])*nx/(bounds[1]-bounds[0])).astype(int)
        py=((yy-bounds[2])*ny/(bounds[3]-bounds[2])).astype(int)
        ok=(px>=0)&(px<nx)&(py>=0)&(py<ny)
        np.add.at(hist,(py[ok],px[ok]),1)
    z=gaussian_filter(hist,1.25)
    rgb=np.array([7,15,29])+np.minimum(1,np.arcsinh(z*2)/3.6)[...,None]*np.array([152,169,181])
    np.savez_compressed(sd/'projection.npz',seconds=t,vehicle=np.c_[X,Y],footprints=np.c_[U,V],projected_event_count=hist.astype('uint16'),extent=bounds)
    f=sheet(148)
    ax=box(f,0,0,168,81)
    ax.imshow(rgb.astype('u1'),origin='lower',extent=bounds,aspect='auto')
    ax.set(xlim=bounds[:2],ylim=bounds[2:]);ax.set_axis_off()
    ax.plot(X,Y,color=ice,lw=1.65)
    ax.plot(U,V,color=gold,lw=1.1)
    for j in (6,35,66,98):
        ax.plot([X[j],U[j]],[Y[j],V[j]],lw=1.0,color=gold,ls=(0,(3,2)))
        ax.scatter(U[j],V[j],s=14,fc=gold,ec=dark,lw=.55,zorder=5)
        ax.scatter(X[j],Y[j],s=24,fc=dark,ec=ice,lw=1.1,zorder=5)
        ax.annotate(f'{t[j]:.1f} s',(X[j],Y[j]),xytext=(4,6),textcoords='offset points',color='white',size=8.6,weight='bold')
    ax.text(4830,1685,'Descent 07',color='white',weight='bold',size=10,ha='right')
    for y0,col,txt in [(1490,ice,'Reference trajectory'),(1310,gold,'Range footprints'),(1130,light,'Projected events')]:
        ax.plot([3270,3460],[y0,y0],c=col,lw=1.7)
        ax.text(3540,y0,txt,c='white',va='center',fontsize=8.6)
    ax.plot([-140,360],[-405,-405],c='white',lw=1.5)
    ax.text(110,-340,'500 m',ha='center',color='white')
    ax.text(4820,-440,'Along track',color='white',ha='right')
    ax.annotate('',xy=(4810,-495),xytext=(4070,-495),arrowprops=dict(arrowstyle='->',color='white',lw=.9))
    label(f,2.3,2,'a','Viewing geometry during descent',color='white')
    j=66
    dt=np.diff(t).mean()
    lo,hi=np.searchsorted(us,(t[j]+np.array([-.95,.95])*dt)*1e6);a=ev[lo:hi]
    p=np.zeros((200,200,2));np.add.at(p,(a['y'],a['x'],(a['p']>0).astype(int)),1)
    fr=frames(t,R,ht,seed,i,True,ev)
    obs=track[track[:,0]==j]
    raw=event_rgb(np.log1p(p[:,:,1])/2.6,np.log1p(p[:,:,0])/2.6)
    aligned_img=event_rgb(fr[j][:,:,1]/255,fr[j][:,:,0]/255)
    np.savez_compressed(sd/'event_example.npz',counts=p,compensated=fr[j],next_image=fr[j+3],tracks=obs)
    for idx,(title,img) in enumerate([('Raw events',raw),('Motion compensation',aligned_img),('Matched displacements',fr[j][:,:,2])]):
        x=idx*57
        label(f,x,85,'bcd'[idx],title)
        ax=box(f,x,91,54,54);ax.set_axis_off()
        if idx==2:
            ax.imshow(img,cmap='gray',vmin=0,vmax=340,interpolation='nearest')
            ax.quiver(obs[:,1],obs[:,2],obs[:,3]-obs[:,1],obs[:,4]-obs[:,2],color=ice,angles='xy',scale_units='xy',scale=1,width=.005,headwidth=3.8,headlength=4.4)
            ax.scatter(obs[:,1],obs[:,2],s=3,fc=gold,ec='none')
        else:ax.imshow(img,interpolation='nearest')
        ax.set(xlim=(-.5,199.5),ylim=(199.5,-.5))
        ax.plot([10,50],[187,187],lw=3.0,c=dark)
        ax.plot([10,50],[187,187],lw=1.6,c='white')
    print('Fig1',len(a),t[j],t[j+3],len(obs))
    save(f,1)
    # Optional graphical abstract reuses the data projection and a paired comparison.
    f=plt.figure(figsize=(9.201,3));f.mm=54.7826
    ax=box(f,0,0,107,f.mm);ax.imshow(rgb.astype('u1'),origin='lower',extent=bounds,aspect='auto')
    ax.plot(X,Y,c=ice,lw=2.4);ax.plot(U,V,c=gold,lw=1.2)
    for j in (6,35,66,98):
        ax.plot([X[j],U[j]],[Y[j],V[j]],color=gold,lw=1,ls='--')
        ax.scatter(X[j],Y[j],fc=dark,ec=ice,lw=1.1,zorder=4)
    ax.text(4720,1600,'Lunar descent',ha='right',weight='bold',fontsize=14,c='white')
    ax.text(4720,1360,'Events and range',ha='right',fontsize=11,c='white')
    ax.set_axis_off()
    ax=box(f,120,11,45,33)
    for a,b in zip(e['base'].mean(1)*1000,e['full'].mean(1)*1000):
        ax.plot([0,1],[a,b],lw=1.1,c=blue if a>b else orange,alpha=.66,marker='o',ms=3)
    ax.set_xticks([0,1],['Initial','Joint fit'],fontsize=11)
    ax.set_xlim(-.19,1.19);ax.set_ylim(0,5.5);axis(ax)
    ax.set_title('28 simulated descents',size=11)
    ax.set_ylabel('Error ($10^{-3}$ s$^{-1}$)',fontsize=10)
    f.savefig(out/'Graphical_abstract.jpg',dpi=100,pil_kwargs={'quality':92});plt.close(f)
if __name__=='__main__':montage()
