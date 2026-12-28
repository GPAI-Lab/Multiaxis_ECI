"""What reasoning effort buys: within-release, same-benchmark score pairs. Unit: change of logit score / (K=1 slope x sd of ability) = sd of general ability, comparable across benchmarks; also raw points."""
from lib import *
d=pd.read_csv('meta_g1.csv').set_index('model'); s=pd.read_csv('05_resid_k1.csv'); s['lev']=s.reasoning_level
print(s.lev.value_counts(dropna=False).to_dict()); print('effort levels in fit',[str(x) for x in Z['effort_level']],np.median(Z['effort_m'],0).round(2)); ed=np.median(Z['effort_dir'],0); print('effort direction',ed.round(2), 'q10-90',np.quantile(Z['effort_dir'],[.1,.9],0).round(2))
rank={'none':0,'minimal':1,'low':2,'medium':3,'high':4,'xhigh':5,'max':6}
s['rk']=s.lev.map(rank); s['ff']=s.m_base_model+'|'+s.m_date.astype(str)
import h5py
f=h5py.File(F+'trace_mirt_k1.nc')['posterior']; bn=[x.decode() if isinstance(x,bytes) else str(x) for x in f['bench'][:]]; A1=np.median(f['A'][:,::10],(0,1))[:,0]; sdg=np.median(f['theta'][:,::10],(0,1)).std(); sl=dict(zip(bn,A1*sdg))
s['mu']=s.e  # e = logit y - eta; recover logit y
c=s.lower_bound.fillna(0); 
g1=d.g1; th_raw=np.median(f['theta'][:,::10],(0,1))[:,0]; mn=[x.decode() if isinstance(x,bytes) else str(x) for x in f['model'][:]]; D1=dict(zip(bn,np.median(f['D'][:,::10],(0,1)))); T1=dict(zip(mn,th_raw)); A1d=dict(zip(bn,A1))
s['ly']=s.e+s.benchmark.map(A1d)*s.model.map(T1)-s.benchmark.map(D1)
rows=[]
for (fam,b),x in s.dropna(subset=['rk']).groupby(['ff','benchmark']):
    x=x.sort_values('rk').drop_duplicates('rk')
    for i in range(len(x)-1):
        a,z_=x.iloc[i],x.iloc[i+1]; rows.append((fam,a.m_organization,b,a.ax,a.share,a.lev,z_.lev,z_.rk-a.rk,(z_.ly-a.ly)/sl[b],z_.score-a.score,a.score,a.source==z_.source,a.n_items))
r=pd.DataFrame(rows,columns=['fam','org','b','ax','share','l0','l1','step','du','dp','s0','samesrc','n']); r.to_csv('08_effort_pairs.csv',index=False); r=r[r.samesrc]
print(len(r),'adjacent pairs',r.fam.nunique(),'releases',r.b.nunique(),'benchmarks')
rng=np.random.default_rng(0)
def boot(x,col='du',n=1500):
    x=x.assign(du=x.du.clip(-3,3)); f_=x.fam.unique(); gs={k:v[col].values for k,v in x.groupby('fam')}; o=[np.concatenate([gs[k] for k in rng.choice(f_,len(f_))]).mean() for _ in range(n)]; return f"{x[col].mean():+.3f} [{np.quantile(o,.05):+.3f},{np.quantile(o,.95):+.3f}] n={len(x)} rel={len(f_)} b={x.b.nunique()}"
r['tr']=r.l0+'>'+r.l1
for t in ('none>low','minimal>low','low>medium','medium>high','high>xhigh','high>max','xhigh>max'):
    x=r[r.tr==t]
    if len(x)<15: print(t,len(x)); continue
    print('\n',t,'all',boot(x),'| points',boot(x,'dp'))
    for k in range(4):
        y=x[x.ax==k]
        if len(y)>=8: print('   ',NAMES[k],boot(y),'| points',boot(y,'dp'),'| share of pairs that fall',(y.dp<0).mean().round(2))
