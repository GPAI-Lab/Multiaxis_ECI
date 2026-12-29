"""Model-light check: raw-score lag. For each benchmark and each follower record of the last 12 months on it: months since a leader model first scored at least as high. Averaged by dominant axis; bootstrap over benchmarks. Leaders never at that level -> negative lag not counted (0)."""
from lib import *
d=pd.read_csv('meta.csv').set_index('model'); s=S[['model','benchmark','score']].copy(); s=s[s.model.isin(d.index)]
for c in ('open','country','base_model','publication_date'): s[c]=s.model.map(d[c])
s['t']=(pd.to_datetime(s.publication_date)-pd.Timestamp('2020-01-01')).dt.days/30.4375; T0=(pd.Timestamp('2026-12-15')-pd.Timestamp('2020-01-01')).days/30.4375
s=s.sort_values('score',ascending=False).drop_duplicates(['base_model','publication_date','benchmark'])
s['ax']=s.benchmark.map({b:DOM[i] for i,b in enumerate(BENCH)}); s['sh']=s.benchmark.map({b:SHARE[i,DOM[i]] for i,b in enumerate(BENCH)})
acc=pd.read_csv(R+'0_input/benchmarks.csv').set_index('name').access
rng=np.random.default_rng(0); allr=[]
for g,(L,Fo) in dict(openness=(s.open=='closed',s.open=='open'),country=(s.country=='US',s.country=='CN')).items():
    r=[]
    for b,x in s.groupby('benchmark'):
        l=x[L.loc[x.index]].sort_values('t'); f=x[Fo.loc[x.index]].sort_values('t')
        if len(l)<4 or len(f)<3: continue
        best=-1
        for _,m in f.iterrows():
            if m.score>best:
                best=m.score
                if m.t>T0-15:
                    h=l[l.score>=m.score]
                    r.append((b,DOM[BENCH.index(b)],SHARE[BENCH.index(b)].max(),m.model,m.score,m.t-h.t.min() if len(h) else min(0,m.t-T0),h.model.iloc[0] if len(h) else 'none',len(l),len(f)))
    r=pd.DataFrame(r,columns=['benchmark','ax','share','model','score','lag','first_leader','nl','nf']); r['cut']=g; allr.append(r)
    bm=r.groupby('benchmark').agg(ax=('ax','first'),share=('share','first'),lag=('lag','mean'),n=('lag','size'),access=('benchmark',lambda x:acc[x.iloc[0]]))
    print('\n',g); print(bm.sort_values(['ax','lag']).round(2).to_string())
    B={}
    for k in range(4):
        v=bm[bm.ax==k].lag.values; bs=[rng.choice(v,len(v)).mean() for _ in range(4000)]; B[k]=np.array(bs); print(NAMES[k],f"{v.mean():.1f} [{np.quantile(bs,.1):.1f}, {np.quantile(bs,.9):.1f}] median {np.median(v):.1f}",len(v),'benchmarks')
    for i,j in ((2,0),(1,0),(3,0)): x=B[i]-B[j]; print('diff',NAMES[i],'-',NAMES[j],f"{x.mean():.1f} [{np.quantile(x,.1):.1f}, {np.quantile(x,.9):.1f}]")
pd.concat(allr).to_csv('04_raw_lag.csv',index=False)
