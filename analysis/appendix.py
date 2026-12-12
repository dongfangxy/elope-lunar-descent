from panels import *
from extension import ci
def aggregate():
    f=sheet(169)
    pan(f,0,0,'a','Cumulative contribution to error')
    ax=box(f,17,8,63,36)
    for k,c,lab in [('base',gray,'Initial'),('full',early,'Joint')]:
        v=e[k].mean(0);ax.plot(np.cumsum(v)/v.sum()*100,c=c,lw=1.45,label=lab)
    ax.plot([0,119],[100/120,100],c='#989898',lw=.8,ls='--')
    ax.axvspan(89.5,119,color='#eff3f6',zorder=-2);ax.set_ylabel('Cumulative error (%)');timeplot(ax);legend(ax,'upper left')
    pan(f,85,0,'b','Vector error on the same samples')
    ax=box(f,101,8,63,36)
    for k,c,lab in [('base',gray,'Initial'),('full',early,'Joint')]:
        q=np.quantile(e[k]*h,[.25,.5,.75],axis=0)
        ax.fill_between(range(120),q[0],q[2],color=c,lw=0,alpha=.17);ax.plot(q[1],c=c,lw=1.35,label=lab)
    timeplot(ax);ax.set_ylim(bottom=0);ax.set_ylabel('Error '+speed);legend(ax,'upper right')
    for k,key,title in [(0,'no_depth','Depth from range footprints'),(1,'unshifted','Timing of the range samples')]:
        pan(f,85*k,58,'cd'[k],title)
        ax=box(f,17+85*k,65,63,36)
        v=(e[key]-e['full']).mean(1)*1000
        ax.bar(range(28),v,color=np.where(v>=0,early,late),width=.8);ax.axhline(0,c=gray,lw=.7)
        simple(ax);ax.set(xlim=(-.6,27.6),xticks=[0,5,10,15,20,25,27],ylabel='Error increase '+unit,xlabel='Descent ID')
    pan(f,0,115,'e','Range timing and flow weighting')
    ax=box(f,17,122,63,35);m1=json.loads((OUT/'score.json').read_bytes())['last_stage_grid']
    for c,w in zip(colors,[.15,.25,.5]):
        ax.plot([0,50,100,150,200],[1000*m1[f'grid_{d:.2f}_{w:.2f}'] for d in [0,.05,.1,.15,.2]],color=c,label=f'{w:.2f}',marker='o',ms=3.5)
    ax.set(xticks=[0,50,100,150,200],xlabel='Range offset (ms)',ylabel='Error '+unit);simple(ax);legend(ax,'upper center',3);ax.set_ylim(.59,1.23)
    pan(f,85,115,'f','Independent event masks')
    ax=box(f,101,122,63,35)
    for j,k in enumerate(['full','single3']):
        values=[arr[j].mean()*1000 for arr in thin]
        ax.plot(np.arange(1,6),values,marker=['o','s'][j],ms=4,c=[early,late][j],lw=1.2,label=['Joint','Single'][j])
    ax.set(xticks=range(1,6),xlabel='Mask replicate',ylabel='Error '+unit);simple(ax);legend(ax,'lower left',2)
    ax.set_ylim(.71,.765);saveplot(f,38,True)
    f=sheet(172)
    cm=LinearSegmentedColormap.from_list('count',['#edf2f4','#99ccdb','#267aaa','#142f5b'])
    for col in [0,1]:
        pan(f,col*85,0,'ab'[col],['Adjacent pairs','After motion compensation'][col])
        ax=box(f,col*85+13,7,68,96)
        z=np.stack([match_support(i)[col] for i in range(28,93)])
        im=ax.imshow(np.log1p(z),aspect='auto',origin='upper',cmap=cm,vmin=0,vmax=np.log(141),interpolation='nearest')
        ids=[28,32,41,45,54,65,69,75,85,92];ax.set(yticks=np.array(ids)-28,yticklabels=ids,xticks=[0,30,60,90,119])
        ax.set_ylabel('Descent ID',labelpad=1);ax.set_xlabel('Start index of frame pair',labelpad=2);ax.tick_params(length=2,pad=2)
        for j in [41,54,65,69]:ax.plot(-1.5,j-28,marker='>',ms=3.5,c=late,clip_on=False)
    cb=f.colorbar(im,cax=box(f,38,117,64,2.4),orientation='horizontal',ticks=np.log1p([0,3,15,60,140]))
    cb.ax.set_xticklabels(['0','3','15','60','140']);cb.ax.tick_params(length=2,pad=1)
    f.text(107/168,1-118.2/172,'Matches per pair',va='center',fontsize=8.4)
    pan(f,0,129,'c','Sensitivity by descent')
    ax=box(f,16,136,148,25)
    for k,c,name in [('surface',gray,'Single'),('multi',early,'Joint')]:
        ax.plot(sens.id,sens[k]*1000,marker='o',c=c,lw=.75,ms=2.9,label=name)
    ax.set(xticks=[28,32,41,45,54,65,69,75,85,92],ylabel='Change '+unit,xlabel='Descent ID',xlim=(27,93));simple(ax);legend(ax,'upper left',2)
    saveplot(f,39,True)
if __name__=='__main__':aggregate()
