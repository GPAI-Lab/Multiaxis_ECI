from lib import *
r=pd.read_csv('08_effort_pairs.csv'); r=r[r.samesrc&(r.l0!='none')&(r.l0!='minimal')]; r['du']=r.du.clip(-3,3)
g=r.groupby('b').agg(ax=('ax','first'),n=('du','size'),rel=('fam','nunique'),du=('du','mean'),se=('du',lambda x:x.std()/np.sqrt(max(1,len(x)))),dp=('dp','mean'),fall=('dp',lambda x:(x<0).mean()),s0=('s0','mean')).query('n>=6').sort_values('du'); print('per step from low upward, by benchmark'); print(g.round(3).to_string())
o=r.groupby('org').agg(n=('du','size'),rel=('fam','nunique'),b=('b','nunique'),du=('du','mean'),se=('du',lambda x:x.std()/np.sqrt(len(x))),fall=('dp',lambda x:(x<0).mean())).query('n>=20'); print(o.round(3))
# matched on benchmark: org x transition
r['adj']=r.du-r.groupby(['b','l0','l1']).du.transform('mean'); print(r.groupby('org').adj.agg(['mean','sem','size']).query('size>=20').round(3))
# year of release: does the return shrink?
r['yr']=r.fam.str.split('|').str[1].str[:7]; r['half']=np.where(r.yr<'2026-01','2025',np.where(r.yr<'2026-07','2026H1','2026H2')); x=r[r.l0.isin(['low','medium'])]; print(x[x.ax==0].groupby(['l0','half']).agg(n=('du','size'),rel=('fam','nunique'),du=('du','mean'),sem=('du','sem'),dp=('dp','mean'),s0=('s0','mean')).round(3))
print(r[r.dp<-0.04].sort_values('dp')[['fam','b','l0','l1','s0','dp','n']].head(25).to_string())
# model-side: effect of low->max per axis on predicted reading
P=np.load('pred.npy'); d=pd.read_csv('meta.csv'); mi={m:i for i,m in enumerate(MODEL)}
for lo,hi in (('low','max'),('low','high'),('none','high'),('high','max')):
    prs=[]
    for f_,x in d.groupby(d.base_model+'|'+d.publication_date):
        a=x[x.reasoning_level==lo]; b=x[x.reasoning_level==hi]
        if len(a) and len(b): prs.append((mi[a.model.iloc[0]],mi[b.model.iloc[0]]))
    if prs:
        i,j=np.array(prs).T
        for n,T in (('pred',P),('theta',TH)):
            q_=(T[:,j]-T[:,i]).mean(1); print(lo,hi,n,len(prs),[f"{np.median(q_[:,k]):+.2f} [{np.quantile(q_[:,k],.1):+.2f},{np.quantile(q_[:,k],.9):+.2f}]" for k in range(4)])
