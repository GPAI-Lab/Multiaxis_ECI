"""Raw: best AI score against each human tier, on every benchmark with a human baseline."""
from lib import *
h=pd.read_csv(R+'0_input/human_baselines.csv'); s=S.copy(); s['date']=pd.to_datetime(s.release_date); T=pd.Timestamp('2026-12-15'); r=[]
for b,x in h.groupby('benchmark'):
    y=s[s.benchmark==b].sort_values('date')
    if not len(y): continue
    m=y.loc[y.score.idxmax()]; tp=x.loc[x.score.idxmax()]; hit=y[y.score>=tp.score]
    n=y.n_items.iloc[0]; r.append((DOM[BENCH.index(b)]+1,b,tp.group,tp.score,m.score,m.model,hit.date.min().date() if len(hit) else 'not yet',n,'; '.join(f"{g} {v:.2f}" for g,v in zip(x.group,x.score))))
r=pd.DataFrame(r,columns=['ax','b','top tier','human','best AI','model','passed','n','tiers']).sort_values(['ax','passed'],key=lambda c:c.astype(str)); r.to_csv('23_humans.csv',index=False); print(r.to_string())
