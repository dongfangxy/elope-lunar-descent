"""Evaluate the common-budget experiment without treating masks as independent."""
from summary import *
import pandas as pd
from scipy.stats import spearmanr
rng=np.random.default_rng(20261212)
boot=rng.integers(0,28,size=(20000,28))
LENGTHS=[10,20,30,40,50]
names=['Early','Middle','Late']
def ci(a):
    b=a[boot].mean(axis=1)
    return [float(a.mean()),*np.quantile(b,[.025,.975]).tolist()]
def summarize():
    diffs=[];rows=[];summary=[];curves=[];gaps=[]
    for L in LENGTHS:
        dat=get(HERE/f'locked_{L}.npz')
        err=np.linalg.norm(dat['velocity']-y[:,None,None,:,:],axis=-1)
        penalty=err[:,:,:3]-err[:,:,3:4]
        d=penalty.mean(1);diffs.append(d)
        weights=1000/h
        for i in range(28):
            for arm in range(4):
                rows.append(dict(length=L,sequence=i,arm=(names+['Distributed'])[arm],
                                 n2=dat['counts'][i,0,1],n3=dat['counts'][i,1,1],n6=dat['counts'][i,2,1],
                                 raw=err[i,:,arm].mean(),norm=(err[i,:,arm]*weights[i]).mean()))
        for k,Q in [('mps',d),('normalized',d*weights[:,None])]:
            for j,z in enumerate([*names,'Late minus early']):
                p=Q[:,j] if j<3 else Q[:,2]-Q[:,0]
                c=p.mean(1)
                a,l,u=ci(c)
                summary.append(dict(length=L,metric=k,location=z,mean=a,low=l,high=u,positive=int(sum(c>0)),neg=int(sum(c<0))))
                if j==3:print(L,k, np.round([a,l,u],5),sum(c>0))
                for i in range(28):gaps.append(dict(length=L,metric=k,location=z,sequence=i,change=c[i]))
        for w in np.arange(101)/100:
            factor=weights**w
            vals=(d*factor[:,None]).mean(2)
            row=dict(length=L,exponent=w)
            for j,name in enumerate([*names,'Contrast']):
                vals1=vals[:,j] if j<3 else vals[:,2]-vals[:,0]
                a,l,u=ci(vals1)
                row.update({name:a,name+'Low':l,name+'High':u})
            curves.append(row)
    csvout(sd/'count_locked_tracks.csv',rows)
    csvout(sd/'count_locked_effects.csv',summary)
    csvout(sd/'count_locked_differences.csv',gaps)
    csvout(sd/'weight_sweep.csv',curves)
    D=np.stack(diffs)
    np.savez_compressed(sd/'support_curves.npz',difference=D,heights=h,lengths=LENGTHS)
    for index,L in enumerate(LENGTHS):
        gap=D[index,:,2]-D[index,:,0]
        a=gap.mean(1);b=(1000*gap/h).mean(1)
        cut=[r['exponent'] for r in curves if r['length']==L and r['Contrast']>=0]
        print('L',L,'crossover',cut[:1],'individual sign switches',sum((a<0)&(b>0)),sum((a>0)&(b<0)))
        print('penalty',np.round(D[index].mean((0,2)),4),np.round((D[index]*1000/h[:,None]).mean((0,2)),4))
        if L==30:
            constant=a*(1000/h).mean(1)
            print('decomp',ci(constant),ci(b-constant))
            print('leave one out',[(float(np.delete(r,r.argmin()).mean()),float(np.delete(r,r.argmax()).mean())) for r in (a,b)])
            print('duration',np.quantile([30*inputs(i)[0][-1]/119 for i in range(28)],[0,.5,1]))
            print('sparse',[(r[list(SP)].mean(),r[list(DE)].mean()) for r in (a,b)])
if __name__=='__main__':summarize()
