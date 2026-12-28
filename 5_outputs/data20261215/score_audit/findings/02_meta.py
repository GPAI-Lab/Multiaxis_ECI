from lib import *
import json
d=pd.read_csv('meta.csv')
print(d.groupby('organization').agg(n=('model','size'),first=('publication_date','min'),last=('publication_date','max'),open=('open',lambda x:(x=='open').mean().round(2)),scores=('n','sum'),c1=('cov1',lambda x:(x>=1).sum()),c2=('cov2',lambda x:(x>=1).sum()),c3=('cov3',lambda x:(x>=1).sum()),c4=('cov4',lambda x:(x>=1).sum())).sort_values('scores',ascending=False).head(22).to_string())
b=pd.read_csv(R+'0_input/benchmarks.csv').set_index('name'); print(b.access.value_counts().to_dict()); print(b.category.value_counts().to_dict())
s=S.groupby('benchmark').agg(n=('model','size'),mx=('score','max'),first=('release_date','min'),last=('release_date','max'),src=('source',lambda x:x.mode()[0]))
s['access']=b.access; s['bdate']=b.release_date; s['ax']=[DOM[BENCH.index(x)]+1 for x in s.index]; print(s.sort_values(['ax','n'],ascending=[True,False]).to_string())
h=json.load(open(F+'human_placement.json')); print(h.keys())
for a in h['axes']: print(json.dumps(a)[:3500]); print()
