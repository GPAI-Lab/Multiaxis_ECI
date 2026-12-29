"""Raw frontier pace 2026 / 2025 on the agentic and cyber benchmarks spanning both years: annualised logit gain of the 2nd-best score, 2025-01 -> 2026-01 vs 2026-01 -> last model tested."""
from lib import *
d=pd.read_csv('meta.csv'); t=dict(zip(d.model,d.yr)); s=S.copy(); s['yr']=s.model.map(t); o=[]
for b in BENCH:
    x=s[s.benchmark==b]; last=x.yr.max(); 
    if last<2026.2: continue
    dc=np.median(Z['ceiling_d'][:,BENCH.index(b)]); c=x.lower_bound.fillna(0).iloc[0]
    a0=2025.0 if (x.yr<=2025.0).sum()>=3 else 2025.5
    v=[x.score[x.yr<=u].nlargest(2).min() if (x.yr<=u).sum()>=3 else np.nan for u in (a0,2026.0,last)]
    if not np.isfinite(v).all() or v[1]>=.9*dc: continue
    q_=np.clip((np.array(v)-c)/(max(dc,v[2]+.005)-c),.005,.995); l=np.log(q_/(1-q_)); g=np.r_[(l[1]-l[0])/(2026-a0),(l[2]-l[1])/(last-2026)]; o.append((DOM[BENCH.index(b)]+1,b,SHARE[BENCH.index(b)].max(),*np.round(v,2),a0,last,*g))
o=pd.DataFrame(o,columns=['ax','b','share','s start','s 2026.0','s last','from','to','pace25','pace26']); o['ratio']=o.pace26/o.pace25.clip(lower=.05); print(o.sort_values('ax').round(2).to_string()); o.to_csv('24_pace_ratio.csv',index=False)
print(o.groupby('ax').agg(n=('b','size'),p25=('pace25','median'),p26=('pace26','median'),faster=('ratio',lambda x:(x>1).mean())).round(2))
