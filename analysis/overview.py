from panels import *
from PIL import Image
s=np.load(sd/'projection.npz')
f=sheet(63)
ax=box(f,0,0,168,63)
z=gaussian_filter(s['projected_event_count'].astype(float),1.25)
rgb=np.array([7,15,29])+np.minimum(1,np.arcsinh(z*2)/3.6)[...,None]*np.array([152,169,181])
ax.imshow(rgb.astype('u1'),origin='lower',extent=s['extent'],aspect='auto')
X,Y=s['vehicle'].T;U,V=s['footprints'].T
ax.plot(X,Y,color=ice,lw=1.45);ax.plot(U,V,c=gold,lw=1.1)
for j in [6,35,66,98]:
    ax.plot([X[j],U[j]],[Y[j],V[j]],color=gold,ls=(0,(3,2)),lw=1)
    ax.scatter([X[j]],[Y[j]],s=26,c=dark,ec=ice,lw=1,zorder=3)
    ax.scatter([U[j]],[V[j]],s=12,c=gold,ec=dark,lw=.6,zorder=3)
    ax.annotate(f"{s['seconds'][j]:.1f} s",(X[j],Y[j]),xytext=(5,6),textcoords='offset points',color='white',fontsize=8.3)
for k,(name,c) in enumerate([('Reference trajectory',ice),('Range footprints',gold),('Projected events','white')]):
    ax.text(.965,.83-.10*k,name,c=c,transform=ax.transAxes,ha='right',fontsize=9,weight='bold')
ax.plot([-160,340],[-429,-429],c='white',lw=1.5);ax.text(90,-365,'500 m',ha='center',color='white',size=8.3)
ax.set_axis_off()
ax.text(.96,.067,'Descent 07   /   Oblique projection',ha='right',va='center',transform=ax.transAxes,color='white',size=8.25)
f.savefig(figdir/'Overview.pdf',dpi=450)
plt.close(f)
f=plt.figure(figsize=(9.201,3))
ax=f.add_axes([0,0,.58,1]);ax.imshow(rgb.astype('u1'),origin='lower',extent=s['extent'],aspect='auto')
ax.plot(X,Y,c=ice,lw=2);ax.plot(U,V,c=gold,lw=1.3)
for j in (6,35,66,98):
    ax.plot([X[j],U[j]],[Y[j],V[j]],c=gold,lw=.9,ls='--');ax.scatter(X[j],Y[j],s=27,c=dark,ec=ice,zorder=3)
ax.text(.94,.86,'Simulated lunar descent',transform=ax.transAxes,ha='right',weight='bold',color='white',size=12)
ax.text(.94,.75,'Event camera and rangefinder',transform=ax.transAxes,ha='right',color='white',size=10)
ax.set_axis_off()
ax=f.add_axes([.623,.19,.35,.62])
for k,c in [(0,early),(2,late)]:
    v0=ds[2,:,k]
    a=v0.mean();b=(1000*v0/h).mean()
    ax.plot([0,1],[a,b],c=c,lw=2.1,marker='o',ms=6)
    ax.text(.05,a+.037 if k==0 else a-.068,['Early gap','','Late gap'][k],size=11,weight='bold',c=c)
ax.set(xlim=(-.09,1.09),ylim=(0,.67),xticks=[0,1],yticks=[])
ax.set_xticklabels(['Velocity','Altitude weighted'],size=10)
ax.spines['left'].set_visible(False);ax.tick_params(length=0,pad=6)
ax.set_title('Which gap costs more?',loc='left',size=13)
f.savefig(figdir/'Graphical_abstract.jpg',dpi=100,pil_kwargs={'quality':94})
