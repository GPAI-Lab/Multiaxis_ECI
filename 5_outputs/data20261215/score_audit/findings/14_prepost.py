"""Models released before vs after a benchmark's publication: left-out z after minus before, per benchmark, public vs held-out; and by lab group. Window: +-9 months around publication."""
from lib import *
s=pd.read_pickle('13_s.pkl'); s['dt']=(s.m_date-s.bdate).dt.days/30.4; rng=np.random.default_rng(0)
for W in (6,9,15):
  for col in ('z4','z1'):
    out=[]
    for b,x in s[(s.dt.abs()<=W)].groupby('benchmark'):
        g=x.groupby(['m_base_model',x.dt>0])[col].mean().reset_index(name='z').dropna(); a=g[g.dt].z; p=g[~g.dt].z
        if len(a)>=5 and len(p)>=5: out.append((b,x.acc.iloc[0]=='public',a.mean()-p.mean(),np.sqrt(a.var()/len(a)+p.var()/len(p)),len(p),len(a)))
    o=pd.DataFrame(out,columns=['b','pub','d','se','n0','n1']); o['w']=1/(o.se**2+.1)
    r=[]
    for f in (True,False):
        q_=o[o['pub']==f]; m=np.average(q_.d,weights=q_.w); bs=[np.average(q_.d.iloc[i],weights=q_.w.iloc[i]) for i in rng.integers(0,len(q_),(1000,len(q_)))]; r.append(f"{'public' if f else 'held-out'} {m:+.2f} [{np.quantile(bs,.05):+.2f},{np.quantile(bs,.95):+.2f}] ({len(q_)} b)")
    print(W,col,' | '.join(r))
    if W==9 and col=='z4': print(o.sort_values('d').round(2).to_string())
# open vs closed DiD on public benchmarks
for col in ('z4','z1'):
    x=s[(s.dt.abs()<=12)&(s.acc=='public')]; g=x.groupby(['benchmark','m_open',x.dt>0])[col].agg(['mean','size']).unstack([1,2]); ok=(g['size'].min(axis=1)>=2)&g['size'].notna().all(axis=1); m=g['mean'][ok]; dd=(m['open'][True]-m['open'][False])-(m['closed'][True]-m['closed'][False]); print(col,'open-closed DiD on public benchmarks',len(dd),dd.mean().round(2),'se',dd.sem().round(2)); print(dd.round(2).to_dict())
