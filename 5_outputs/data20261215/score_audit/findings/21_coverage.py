"""How often are the axis-defining benchmarks run on open / Chinese models? 2026 releases with at least 5 scores."""
from lib import *
d=pd.read_csv('meta.csv'); d=d[(pd.to_datetime(d.date)>='2026-01-01')]; f=d.groupby(['base_model','open'])[['n']].sum().reset_index(); f=f[f.n>=5]; print(f.open.value_counts().to_dict())
s=S.merge(d[['model','base_model','open','country']],on='model'); s=s[s.base_model.isin(f.base_model)]
t=s.groupby(['benchmark','open']).base_model.nunique().unstack(fill_value=0); t['ax']=[DOM[BENCH.index(b)]+1 for b in t.index]; t['share']=[SHARE[BENCH.index(b)].max() for b in t.index]; t['cat']=S.groupby('benchmark').category.first()
n=f.open.value_counts(); t['pc_open']=t.open/n['open']; t['pc_closed']=t.closed/n['closed']
print(t[t.share>=.5].sort_values(['ax','share'],ascending=[True,False]).round(2).to_string()); print(t.groupby('ax')[['open','closed','pc_open','pc_closed']].mean().round(2)); print(t.groupby('cat')[['open','closed','pc_open','pc_closed']].mean().round(2))
