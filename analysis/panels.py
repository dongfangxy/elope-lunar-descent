"""Shared graphics for the article and supplementary data atlas. All values are derived from recorded arrays."""
from figures import *
import pandas as pd
import os
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib.lines import Line2D
from scipy.integrate import cumulative_trapezoid
from pathlib import Path
import matplotlib.patheffects as pe
target=Path(os.getenv('ELOPE_PAPER',str(HERE.parent/'paper')))
figdir=target/'figures'
sidir=target/'atlas'
for d in [figdir,sidir]:d.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'axes.linewidth':.65,'pdf.compression':9,'xtick.labelsize':8.3,'ytick.labelsize':8.3,'axes.labelsize':8.65,'font.size':8.6})
early,middle,late='#15659B','#008779','#D25624'
colors=[early,middle,late];labels=['Early','Middle','Late']
ink='#000000';gray='#536778';fade='#d2dde2';sand='#e5aa45'
unit=r'($10^{-3}$ s$^{-1}$)';speed=r'(m s$^{-1}$)'
ds=get(sd/'support_curves.npz')['difference']
gaps=pd.read_csv(sd/'count_locked_effects.csv')
sweep=pd.read_csv(sd/'weight_sweep.csv')
ct=pd.read_csv(sd/'coverage.csv')
lens=[10,20,30,40,50]
sens=pd.read_csv(OUT/'sensitivity.csv')
test=get(OUT/'pred_test.npz')
def pan(f,x,y,c,txt,white=False):
    col='white' if white else ink
    f.text(x/168,1-y/f.mm,c+')',fontweight='bold',fontsize=10,va='top',color=col)
    f.text((x+6)/168,1-(y+.24)/f.mm,txt,fontsize=9.35,fontweight='bold',va='top',color=col)
def simple(a,grid=True):
    if grid:a.grid(axis='y',lw=.55,color='#dfe6e9')
    a.set_axisbelow(True);a.tick_params(length=2.65,pad=2.1)
    a.xaxis.labelpad=2;a.yaxis.labelpad=2.3
    a.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
def timeplot(a,unit='Sample index'):
    simple(a);a.set_xlim(0,119);a.set_xticks([0,30,60,90,119]);a.set_xlabel(unit)
def legend(a,pos='best',cols=1,**kw):
    return a.legend(loc=pos,ncol=cols,handlelength=1.55,borderaxespad=.18,handletextpad=.4,columnspacing=1.1,fontsize=8.15,**kw)
def saveplot(f,n,si=False):
    where=(sidir/f'S{n:02}') if si else (figdir/f'Fig{n}')
    from matplotlib.transforms import Bbox
    w,h0=f.get_size_inches()
    for ext in (['pdf'] if si else ['pdf','svg','png']):
        f.savefig(where.with_suffix('.'+ext),dpi=400 if si else 450,facecolor='white',bbox_inches=Bbox.from_bounds(-.07,-.05,w+.17,h0+.095))
    plt.close(f)
def interval(a,y0,mean,lo,hi,col):
    a.errorbar(mean,y0,xerr=[[mean-lo],[hi-mean]],fmt='o',ms=5.1,mec='white',mew=.65,c=col,elinewidth=1.45,capsize=2.8,zorder=4)
def gapline(a,delta,norm=False,leg=True):
    for k,c in enumerate(colors):
        s=delta[:,k] * (1000/h if norm else 1.)
        a.plot(s.mean(0),color=c,lw=1.3,label=labels[k])
    a.axhline(0,lw=.58,c=gray,zorder=0)
    a.set_ylabel('Excess error '+(unit if norm else speed))
    timeplot(a)
    if leg:legend(a,'upper left' if norm else 'upper right')
def match_support(i):
    with np.load(OUT/'matches.npz') as a,np.load(OUT/('refined_train.npz' if i<28 else 'refined_test.npz')) as b:
        return [np.bincount(x[:,0].astype(int),minlength=120) for x in [a[str(i)],b[f's3_{i}']]]
def imagepanel(ax,img,tag=''):
    ax.imshow(img,interpolation='nearest',aspect='equal')
    ax.set_axis_off()
    if tag:ax.text(.046,.935,tag,fontsize=8.3,color='white',weight='bold',va='top',transform=ax.transAxes,path_effects=[pe.withStroke(linewidth=2, foreground=dark)])
    ax.plot([11,51],[186,186],lw=3,c=dark);ax.plot([11,51],[186,186],lw=1.6,c='white')
    ax.set(xlim=(-.5,199.5),ylim=(199.5,-.5))
def raw(i):
    with np.load(path(i)) as f:t=f['timestamps'];ev=f['events']
    bins=np.ascontiguousarray(ev['t']);amount=len(ev)
    lo,hi=np.searchsorted(bins,(t+np.array([[-.08],[.08]]))*1e6)
    arrays=[]
    for j in [20,60,100]:
        sel=ev[lo[j]:hi[j]];m=np.zeros((200,200,2));np.add.at(m,(sel['y'],sel['x'],(sel['p']>0).astype(int)),1)
        arrays.append(event_rgb(np.log1p(m[:,:,1])/2.4,np.log1p(m[:,:,0])/2.4))
    return t,arrays,hi-lo,amount
def saveatlas(i):
    f=sheet(172);t,imgs,count,amount=raw(i)
    vals=match_support(i)
    pan(f,0,0,'a','Event polarity at three stages of descent')
    for j,x in enumerate([0,36.7,73.4]):imagepanel(box(f,x,6,35,35),imgs[j],f'{t[[20,60,100][j]]:.1f} s')
    pan(f,114,0,'b','Surface distance')
    ax=box(f,126,7,40.5,33)
    _,_,r=aligned(i,.1)
    if i<28:ax.plot(h[i]/1000,color=gray,lw=1.8,label='Reference')
    ax.plot(r/1000,color=middle,lw=1.1,ls='--',label='Projected')
    ax.set_ylabel('Height (km)');timeplot(ax);ax.set_xticks([0,60,119]);ax.set_ylim(bottom=0)
    pan(f,0,55,'c','Temporal support')
    ax=box(f,14,62,65,38)
    ax.fill_between(range(120),vals[0],color='#b6c6ce',step='mid',label='Adjacent')
    ax.plot(vals[1],color=early,lw=.9,label='Rematched')
    ax.set_ylabel('Matches per pair');timeplot(ax);ax.set_ylim(0,max(20,max(vals[1]),max(vals[0]))*1.38)
    legend(ax,'upper center',2)
    pan(f,85,55,'d','Velocity in the world frame')
    ax=box(f,101,62,65.5,38)
    vv=full[i] if i<28 else test['multi'][i-28]
    for k,(col,nam) in enumerate(zip([purple,middle,late],'xyz')):
        if i<28:ax.plot(y[i,:,k],lw=1.1,color=col)
        ax.plot(range(0,120,4),vv[::4,k],marker='o',markersize=2.7,markerfacecolor='white',mew=.78,ls='' if i<28 else '-',c=col,lw=.95,label=nam)
    ax.set_ylabel('Velocity '+speed);timeplot(ax)
    bot,top=ax.get_ylim();ax.set_ylim(bot,top+.24*(top-bot));legend(ax,'upper center',3)
    if i<28:
        pan(f,0,115,'e','Velocity error along the descent')
        ax=box(f,14,123,65,37)
        ax.plot(np.linalg.norm(base[i]-y[i],axis=-1),c=gray,lw=.95,label='Initial')
        ax.plot(np.linalg.norm(full[i]-y[i],axis=-1),c=early,lw=1.3,label='Joint fit')
        timeplot(ax);ax.set_ylabel('Vector error '+speed);ax.set_ylim(0,ax.get_ylim()[1]*1.26);legend(ax,'upper center',2)
        pan(f,85,115,'f','Effect of a gap in visual matches')
        ax=box(f,101,123,65.5,37)
        for k,c in enumerate(colors):ax.plot(ds[2,i,k]*1000/h[i],lw=1.1,color=c,label=labels[k])
        ax.axhline(0,color=gray,lw=.55);ax.set_ylabel('Excess error '+unit);timeplot(ax)
        bot,top=ax.get_ylim();ax.set_ylim(bot,top+.28*(top-bot));legend(ax,'upper center',3)
        n=i+1
    else:
        pan(f,0,115,'e','Velocity magnitude')
        ax=box(f,14,123,65,37)
        for k,c,lab in [('adjacent',gray,'Initial'),('multi',early,'Joint fit')]:
            arr=prior_all()[i] if k=='adjacent' else vv
            ax.plot(np.linalg.norm(arr,axis=1),c=c,lw=1.1,label=lab)
        timeplot(ax);ax.set_ylabel('Speed '+speed);ax.set_ylim(0,ax.get_ylim()[1]*1.23);legend(ax,'upper center',2)
        pan(f,85,115,'f','Sensitivity to final match removal')
        ax=box(f,101,123,65.5,37)
        ax.plot(np.linalg.norm(vv-test['half'][i-28],axis=1),c=purple,lw=1.1)
        timeplot(ax);ax.set_ylabel('Change '+speed);ax.set_ylim(bottom=0)
        n=34+[41,54,65,69].index(i)
    saveplot(f,n,True)
    return [n,i,t[-1],amount,*count[[20,60,100]],int((vals[0]>0).sum()),int((vals[1]>0).sum())]
def gap_page(L):
    f=sheet(168);idx=lens.index(L);D=ds[idx]
    pan(f,.2,0,'a','Velocity penalty by sample')
    pan(f,85,0,'b','Penalty after altitude weighting')
    for k in range(2):
        ax=box(f,16+85*k,7,65,37)
        gapline(ax,D,bool(k))
    for k,z in enumerate((D,D*1000/h[:,None,:])):
        pan(f,85*k,58,'cd'[k],['Velocity contrast by descent','Weighted contrast by descent'][k])
        ax=box(f,16+85*k,65,65,36)
        score=z[:,2].mean(1)-z[:,0].mean(1)
        ax.axhline(0,color=gray,lw=.7)
        ax.bar(range(28),score,width=.78,color=np.where(score>0,late,early))
        simple(ax);ax.set_xticks([0,5,10,15,20,25,27]);ax.set_xlim(-.7,27.7);ax.set_xlabel('Descent ID');ax.set_ylabel('Late minus early '+[speed,unit][k])
    pan(f,0,115,'e','Dependence on altitude weighting')
    ax=box(f,16,122,65,34)
    sw=sweep[sweep.length==L]
    ax.fill_between(sw.exponent,sw.ContrastLow,sw.ContrastHigh,color=fade,lw=0)
    ax.plot(sw.exponent,sw.Contrast,color=ink,lw=1.3)
    ax.axhline(0,c=gray,ls='--',lw=.6)
    simple(ax);ax.set(xlim=(0,1),xlabel='Altitude exponent',ylabel='Contrast '+speed)
    pan(f,85,115,'f','Matches retained per descent')
    ax=box(f,101,122,65.5,34)
    cnt=get(HERE/f'locked_{L}.npz')['counts'];pct=100*cnt[:,:,1]/cnt[:,:,0]
    for j,c in enumerate([early,middle,late]):
        ax.plot(range(28),pct[:,j],marker=['o','s','^'][j],markersize=3.5,markerfacecolor='white',color=c,lw=.72,label=str([2,3,6][j]))
    simple(ax);ax.set(xlim=(-.6,27.6),xticks=[0,5,10,15,20,25,27],ylabel='Retained (%)',xlabel='Descent ID')
    low,hi=ax.get_ylim();ax.set_ylim(low,hi+.27*(hi-low))
    legend(ax,'upper center',3)
    saveplot(f,29+idx,True)
if __name__=='__main__':
    from long_view import prior_all
    if len(sys.argv)>1 and sys.argv[1]=='sample':
        print(saveatlas(7));print(saveatlas(69));gap_page(30)
    else:
        stats=[saveatlas(i) for i in list(range(28))+[41,54,65,69]]
        pd.DataFrame(stats,columns=['fig','id','duration','events','n20','n60','n100','pairs0','pairs3']).to_csv(sd/'atlas.csv',index=False)
        for L in lens:gap_page(L)
        print('37 figures')
