"""Raw-score check for small open models (<=40B total parameters by name; Llama 4 '17B-xE' names excluded): on each benchmark, months since any larger/closed model first scored as high. Only benchmarks whose leaders reach back far enough (first leader score earlier than 24 months before the small model)."""
from lib import *
d=pd.read_csv('meta_size.csv').set_index('model'); s=S[S.model.isin(d.index)].copy()
bad=s.model.str.contains('17B-1',regex=False); s=s[~bad]
for c in ('size','base_model','publication_date'): s['m_'+c]=s.model.map(d[c])
s['t']=(pd.to_datetime(s.m_publication_date)-pd.Timestamp('2020-01-01')).dt.days/30.4375; s['small']=s.m_size<=40
s['ax']=s.benchmark.map({b:DOM[i] for i,b in enumerate(BENCH)})
s=s.sort_values('score',ascending=False).drop_duplicates(['m_base_model','m_publication_date','benchmark']); r=[]
for b,x in s.groupby('benchmark'):
    L=x[~x.small]; F_=x[x.small&(x.t>66)].sort_values('t')     # small models since mid-2025
    for _,m in F_.iterrows():
        h=L[L.score>=m.score]; lag=m.t-h.t.min() if len(h) else 0; depth=m.t-L.t.min()
        r.append((b,m.ax,m.model,m.m_size,m.m_publication_date,m.score,lag,h.sort_values('t').model.iloc[0] if len(h) else '-',depth,len(L)))
r=pd.DataFrame(r,columns=['b','ax','model','B','date','score','lag','first','depth','nL']); r.to_csv('11_small_raw.csv',index=False)
r['cens']=r.lag>r.depth-1
best=r[r.model.str.contains('qwen3.8-27b|Qwen4-35B|gemma-4-31b|gemma-4-26b|gpt-oss-20b|qwen3.6-35b|qwen3.6-27b')]
print(best[best.depth>=15].sort_values(['ax','b','date']).round(2).to_string())
u=r[(r.depth>=20)&~r.cens]; u2=u.groupby(['ax','b']).lag.agg(['median','size']); print(u2.round(1)); print(u2.groupby('ax')['median'].agg(['median','mean','size']).round(1))
