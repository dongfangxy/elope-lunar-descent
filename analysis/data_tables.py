from panels import *
atlas=pd.read_csv(sd/'atlas.csv')
locked=pd.read_csv(sd/'count_locked_differences.csv')
effects=locked[locked.length==30]
lines=[]
for j,r in atlas.iterrows():
    n,i=int(r.fig),int(r.id)
    if i>=28:continue
    vals=effects[(effects.sequence==i)&(effects.location=='Late minus early')]
    a,b=vals.change.values
    before,after=e['base'][i].mean()*1000,e['full'][i].mean()*1000
    chip='decreased' if before>after else 'increased'
    word='higher' if b>0 else 'lower'
    data=fr"Descent {i:02d} spans {r.duration:.1f}~s and contains {r.events:,.0f} events. The three windows contain {r.n20:,.0f}, {r.n60:,.0f} and {r.n100:,.0f} events. We found matches in {int(r.pairs0)} of 119 adjacent pairs and {int(r.pairs3)} of 115 eligible rematched pairs. The mean normalized error {chip} from {before:.3f} to {after:.3f} in units of $10^{{-3}}$~s$^{{-1}}$. The late gap gave a {word} normalized penalty than the early gap on this descent."
    lines.append(fr"\atlas{{{n}}}{{{i:02d}}}{{{data}}}")
for L in lens:
    k=29+lens.index(L)
    sel=gaps[(gaps.length==L)&(gaps.location=='Late minus early')]
    a,b=sel['mean'].tolist()
    words='The paired intervals exclude zero for both contrasts.' if L in [30,40] else 'The interval for the weighted contrast includes zero.'
    lines.append(fr"\gapplate{{{k}}}{{{L}}}{{{a:.3f}}}{{{b:.3f}}}{{{words}}}")
for j,r in atlas.tail(4).iterrows():
    i=int(r.id);n=int(r.fig);value=1000*sens.loc[sens.id==i,'multi'].iloc[0]
    data=fr"Descent {i:02d} spans {r.duration:.1f}~s. The three panels contain {r.n20:,.0f}, {r.n60:,.0f} and {r.n100:,.0f} events. We found matches on {int(r.pairs0)} adjacent pairs and {int(r.pairs3)} rematched pairs. After removing matches at random, the mean change in estimated velocity divided by projected height was $ {value:.3f}\times10^{{-3}}$~s$^{{-1}}$."
    data=data.replace('on 1 adjacent pairs','on 1 adjacent pair').replace('on 0 adjacent pairs','on no adjacent pairs')
    lines.append(fr"\unlabelled{{{n}}}{{{i:02d}}}{{{data}}}")
(target/'plates.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
blocks=[]
def rows(name,ls):
    blocks.append('\\newcommand{\\'+name+'}{%\n'+'\n'.join(' & '.join(line)+r' \\' for line in ls)+'%\n}')
rows('trajectoryrows',[[f'{i:02d}',f'{h[i,0]:.0f}',f'{h[i,-1]:.0f}']+[f'{e[k][i].mean()*1000:.3f}' for k in ['base','adjacent','pass1','single3','full','thin']] for i in range(28)])
rows('contrastrows',[[f'{i:02d}']+[f'{z:.3f}' for z in effects[effects.sequence==i].change] for i in range(28)])
rr=[]
for L in lens:
    for k in ['mps','normalized']:
        for j,lbl in enumerate([*labels,'Late minus early']):
            r=gaps[(gaps.metric==k)&(gaps.location==lbl)&(gaps.length==L)].iloc[0]
            rr.append([str(L) if j==0 else '',('Velocity' if k=='mps' else 'Weighted') if j==0 else '',lbl,f"{r['mean']:.3f}",f"{r.low:.3f}",f"{r.high:.3f}",str(int(r.positive))])
rows('estrows',rr)
def result(i):
    r=ct.iloc[i];v=sens[sens.id==i].iloc[0]
    return [str(i),str(int(r.adj_pairs)),str(int(r.revised_pairs)),str(int(r.revised_points)),f'{1000*v.multi:.3f}']
rows('testrows',[result(i)+(result(i+33) if i<60 else ['']*5) for i in range(28,61)])
(target/'tables.tex').write_text('\n'.join(blocks),encoding='utf8')
