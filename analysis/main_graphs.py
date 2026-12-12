"""Figures for the manuscript. Run from a copy with the ELOPE v1 data available."""
from panels import *
from PIL import Image
from matplotlib.patches import FancyArrowPatch
from matplotlib import transforms as tr
from long_view import prior_all
from matplotlib.colors import LinearSegmentedColormap
def observed(f,start):
    sample=get(sd/'event_example.npz')
    p=sample['counts'];fr=sample['compensated'];q=sample['tracks']
    for j,(name,img) in enumerate([('Raw events',event_rgb(np.log1p(p[:,:,1])/2.6,np.log1p(p[:,:,0])/2.6)),('Motion compensation',event_rgb(fr[:,:,1]/255,fr[:,:,0]/255)),('Feature displacements',np.repeat(fr[:,:,2:3],3,axis=2)*.64/255)]):
        x=56.7*j;pan(f,x,start,'bcd'[j],name)
        ax=box(f,x,start+6,54.4,54.4)
        imagepanel(ax,img)
        if j==2:
            ax.quiver(q[:,1],q[:,2],q[:,3]-q[:,1],q[:,4]-q[:,2],color=ice,angles='xy',scale_units='xy',scale=1,width=.005,headwidth=3.7,headlength=4.8)
            ax.scatter(q[:,1],q[:,2],s=2.8,fc=gold,ec='none')
def scene():
    f=sheet(132)
    ax=box(f,0,0,168,67)
    img=np.asarray(Image.open(HERE.parent/'art/descent.png').convert('RGB'))
    ax.imshow(img,aspect='auto');ax.axis('off')
    pan(f,2,2,'a','Simulated lunar descent',True)
    ax.text(.985,.943,'Illustrative rendering',ha='right',va='center',color='white',fontsize=8.4,transform=ax.transAxes)
    observed(f,70.5);saveplot(f,1)
    f=sheet(138)
    ax=box(f,0,0,168,73)
    dat=get(sd/'projection.npz')
    z=gaussian_filter(dat['projected_event_count'].astype(float),1.25)
    rgb=np.array([7,15,29])+np.minimum(1,np.arcsinh(z*2)/3.6)[...,None]*np.array([152,169,181])
    ax.imshow(rgb.astype('u1'),origin='lower',extent=dat['extent'],aspect='auto')
    X,Y=dat['vehicle'].T;U,V=dat['footprints'].T
    ax.plot(X,Y,color=ice,lw=1.45);ax.plot(U,V,c=gold,lw=1.1)
    for j in [6,35,66,98]:
        ax.plot([X[j],U[j]],[Y[j],V[j]],color=gold,ls=(0,(3,2)),lw=1)
        ax.scatter([X[j]],[Y[j]],s=26,c=dark,ec=ice,lw=1,zorder=3)
        ax.scatter([U[j]],[V[j]],s=12,c=gold,ec=dark,lw=.6,zorder=3)
        ax.annotate(f"{dat['seconds'][j]:.1f} s",(X[j],Y[j]),xytext=(5,6),textcoords='offset points',color='white',fontsize=8.3)
    ax.text(.965,.815,'Reference trajectory',c=ice,transform=ax.transAxes,ha='right',fontsize=9,weight='bold')
    ax.text(.965,.73,'Range footprints',c=gold,transform=ax.transAxes,ha='right',fontsize=9,weight='bold')
    ax.text(.965,.645,'Projected events',c='white',transform=ax.transAxes,ha='right',fontsize=9)
    ax.plot([-160,340],[-429,-429],c='white',lw=1.5);ax.text(90,-365,'500 m',ha='center',color='white',size=8.3)
    ax.set_axis_off();pan(f,2,2,'a','Descent 07',True)
    observed(f,76);saveplot(f,'1_data')
def figtwo():
    f=sheet(126)
    pan(f,0,0,'a','A common match budget')
    ax=box(f,18,7,147,19)
    with np.load(OUT/'refined_train.npz') as a: q=a['s3_7']
    n=get(HERE/'locked_30.npz')['counts'][7,1,1]
    j=q[:,0].astype(int)
    for k,start in enumerate([1,43,86,151]):
        pool=np.flatnonzero((j<start)|(j>=start+30))
        pick=np.random.default_rng(2026121200+30*100000+10000*k+73).choice(pool,size=n,replace=False)
        counts=np.bincount(j[pick],minlength=120)
        ax.bar(range(120),counts/145,bottom=3-k,width=.94,color=(colors+[gray])[k],lw=0)
    ax.set(yticks=np.array([3,2,1,0])+.35,yticklabels=labels+['Distributed'],xlim=(0,119),ylim=(-.1,4),xticks=[0,30,60,90,119]);ax.set_xlabel('Start index of frame pair',labelpad=1.5)
    ax.spines['left'].set_visible(False);ax.tick_params(length=0,pad=2)
    f.text(.98,.998,f'Descent 07     {n:,} matches per row',fontsize=8.5,ha='right',va='top')
    for k,title in enumerate(['Velocity error in physical units','Error divided by altitude']):
        pan(f,85*k,40,'bc'[k],title)
        ax=box(f,15+85*k,47,65,32)
        gapline(ax,ds[2],bool(k))
        pan(f,85*k,93,'de'[k],['Mean velocity penalty','Mean normalized penalty'][k])
        ax=box(f,17+85*k,100,63,16)
        ax.axvline(0,color=gray,ls='--',lw=.75)
        for j,name in enumerate(labels):
            row=gaps.query('length==30 and location==@name').iloc[k]
            interval(ax,2-j,row['mean'],row.low,row.high,colors[j])
        ax.set(ylim=(-.48,2.48),yticks=[2,1,0],yticklabels=labels,xlim=(-.04,[.87,.74][k]))
        ax.spines['left'].set_visible(False);ax.tick_params(length=2,pad=2);ax.tick_params(axis='y',length=0)
        ax.set_xlabel('Gap minus distributed '+[speed,unit][k],labelpad=1.2)
    saveplot(f,2)
def figthree():
    f=sheet(115)
    pan(f,0,0,'a','Timing across 28 descents')
    ax=box(f,15,7,64.5,37)
    diff=ds[2,:,2]-ds[2,:,0]
    raw=diff.mean(1);weighted=(diff*1000/h).mean(1)
    ax.axhline(0,lw=.8,c=gray,ls='--');ax.axvline(0,lw=.8,c=gray,ls='--')
    ax.set_xlim(min(raw)-.13,max(raw)+.15);ax.set_ylim(min(weighted)-.2,max(weighted)+.2)
    ax.fill_between([ax.get_xlim()[0],0],0,ax.get_ylim()[1],color='#e3f2f5',zorder=0)
    ax.scatter(raw,weighted,s=23,c=np.where((raw<0)&(weighted>0),early,gray),ec='white',lw=.45,alpha=.85)
    ax.scatter(raw.mean(),weighted.mean(),c=late,marker='D',ec='white',lw=.85,s=40,zorder=4)
    simple(ax,False);ax.set_xlabel('Velocity contrast '+speed);ax.set_ylabel('Weighted contrast '+unit)
    pan(f,85,0,'b','Why the mean reverses')
    ax=box(f,104,7,60,37)
    w=1000/h
    const=w.mean(1)*raw
    cov=weighted-const
    ax.axvline(0,color=gray,ls='--',lw=.75)
    for j,arr in enumerate((const,cov,weighted)):
        d=pair(np.zeros(28),arr)
        interval(ax,2-j,arr.mean(),d['low'],d['high'],[early,middle,late][j])
    ax.set(ylim=(-.55,2.55),xlim=(-1.27,1.41),yticks=[2,1,0],yticklabels=['Fixed\nweight','Timing','Sum'],xticks=[-1,-.5,0,.5,1])
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=3)
    ax.set_xlabel('Late minus early '+unit,labelpad=2)
    pan(f,0,59,'c','Increasing the weight of low altitude')
    ax=box(f,15,66,64.5,38)
    sw=sweep[sweep.length==30]
    ax.fill_between(sw.exponent,sw.ContrastLow,sw.ContrastHigh,color='#d2e6ed',lw=0)
    ax.plot(sw.exponent,sw.Contrast,lw=1.7,color=early)
    ax.axhline(0,c=gray,lw=.7,ls='--');ax.set(xlim=(0,1),ylabel='Late minus early '+speed,xlabel='Altitude exponent')
    simple(ax)
    pan(f,85,59,'d','Dependence on gap length')
    ax=box(f,100,66,64,38);ax.axhline(0,color=gray,lw=.7,ls='--')
    for j,metric in enumerate(['mps','normalized']):
        vals=gaps[(gaps.location=='Late minus early')&(gaps.metric==metric)]
        ax.errorbar(vals.length+(j-.5)*1.65,vals['mean'],yerr=[vals['mean']-vals.low,vals.high-vals['mean']],color=[early,late][j],fmt=['o','s'][j],ms=3.8,lw=1.25,capsize=2.7,label=['Uniform','Inverse altitude'][j])
    ax.set(xlim=(6,54),ylim=(-1.32,.62),xticks=lens,ylabel='Late minus early '+speed,xlabel='Excluded start positions')
    simple(ax);legend(ax,'lower left')
    saveplot(f,3)
def figfour():
    f=sheet(103)
    pan(f,0,0,'a','Error across descents')
    ax=box(f,14,7,63,34)
    old=e['base'].mean(1)*1000;new=e['full'].mean(1)*1000
    for i in np.argsort(-old):
        ax.plot([0,1],[old[i],new[i]],lw=.74,color=early if new[i]<old[i] else late,alpha=.6,marker='o',ms=2.65)
    ax.set(xlim=(-.11,1.15),ylim=(0,5.5),xticks=[0,1],xticklabels=['Initial estimate','Joint fit'],ylabel='Error '+unit)
    ax.text(.29,.87,'28 descents',transform=ax.transAxes,color=ink,fontsize=8.5)
    ax.text(1.05,new[19],'19',va='center',color=late);simple(ax)
    pan(f,85,0,'b','Error along the trajectory')
    ax=box(f,100,7,64,34)
    for key,lab,c in [('base','Initial',gray),('full','Joint fit',early)]:
        l,m,u=np.percentile(e[key]*1000,[25,50,75],axis=0)
        ax.fill_between(range(120),l,u,color=c,alpha=.17,lw=0);ax.plot(m,color=c,label=lab,lw=1.25)
    timeplot(ax);ax.set_ylim(bottom=0);ax.set_ylabel('Error '+unit);legend(ax,'upper left')
    pan(f,0,55,'c','Individual changes to the final fit')
    ax=box(f,34,63,45.6,29);ax.axvline(0,color=gray,lw=.7,ls='--')
    arms=[('single3','One separation'),('no_slope','No slope'),('no_depth','No footprint'),('no_burn','No thrust tie'),('isotropic','Isotropic'),('unshifted','No offset')]
    for i,(key,name) in enumerate(arms):
        d=pair(new,e[key].mean(1)*1000);interval(ax,5-i,d['change'],d['low'],d['high'],gray if d['low']<0 else early)
    ax.set(yticks=range(6),yticklabels=[t[1] for t in reversed(arms)],xlim=(-.09,.51),xticks=[0,.2,.4],ylim=(-.55,5.55))
    ax.tick_params(axis='y',length=0,pad=3);ax.spines['left'].set_visible(False);ax.set_xlabel('Error change '+unit,labelpad=1.2)
    pan(f,85,55,'d','Sensitivity on unlabelled descents')
    ax=box(f,100,63,64,29)
    x=1000*sens.surface.values;z=1000*sens.multi.values
    ax.plot([.015,1.4],[.015,1.4],c=gray,lw=.75,ls='--')
    ax.scatter(x,z,s=17,c=np.where(z<x,early,late),ec='white',lw=.45,zorder=3)
    ax.set(xscale='log',yscale='log',xlim=(.015,1.4),ylim=(.015,1.4))
    for side in [ax.xaxis,ax.yaxis]:
        side.set_major_locator(mt.FixedLocator([.03,.1,.3,1.]));side.set_major_formatter(mt.FormatStrFormatter('%g'));side.set_minor_locator(mt.NullLocator())
    ax.text(.05,.83,'65 descents',size=8.25,transform=ax.transAxes)
    ax.set_xlabel('One separation '+unit,labelpad=1);ax.set_ylabel('Combined '+unit,labelpad=1.5)
    saveplot(f,4)
if __name__=='__main__':
    for name,fn in [('scene',scene),('two',figtwo),('three',figthree),('four',figfour)]:
        if len(sys.argv)==1 or name in sys.argv:fn()
