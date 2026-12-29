from lib import *
d=pd.read_csv('meta_size.csv').set_index('model'); s=S[S.model.isin(d.index)].copy(); s['m_size']=s.model.map(d['size']); s['m_base']=s.model.map(d.base_model); s['yr']=s.model.map(d.yr); s['open']=s.model.map(d.open)
bad=s.model.str.contains('17B-1|8x|A17B-E',regex=True); rng=np.random.default_rng(0)
def ly(x): n=x.n_items.fillna(100).clip(5,1000); c=x.lower_bound.fillna(0); y=(x.score-c)/(1-c); y=(y.clip(0,1)*n+.5)/(n+1); return np.log(y/(1-y))
print('--- SimpleQA, fixed size: leave-one-out and small only'); x=s[(s.benchmark=='SimpleQA Verified')&s.m_size.notna()&~bad].copy(); x['y']=ly(x)
def f(z): X=np.c_[np.ones(len(z)),np.log10(z.m_size),z.yr]; return np.linalg.lstsq(X,z.y,rcond=None)[0]
print('all',f(x).round(2)); 
for i in x.index: print('drop',x.model[i],f(x.drop(i)).round(2)[1:])
z=x[x.m_size<=40]; print('<=40B only',len(z),f(z).round(2)); B=[f(z.iloc[rng.integers(0,len(z),len(z))])[2] for _ in range(2000)]; print('year slope <=40B 90%',np.quantile(B,[.05,.95]).round(2))
print(x[x.m_size.between(200,900)][['model','score','source','source_url','left_out_pit']].to_string())
# same models, other benchmarks: first (2024-10..2025-03) vs last (2026) <=40B
for b in ('SimpleQA Verified','GPQA Diamond','OTIS Mock AIME 2024-2025','DTBench','LMCA','WeirdML v2'):
    z=s[(s.benchmark==b)&(s.m_size<=40)&(s.m_size>=20)&~bad].sort_values('yr'); print(b,'; '.join(f"{m} {t:.2f} {v:.2f}" for m,t,v in zip(z.model,z.yr,z.score)))
print('--- risk-relevant coverage of 2026 releases'); y=s[s.yr>=2026]; k=y.groupby('m_base').agg(n=('score','size'),open=('open','first')); k=k[k.n>=5]; y=y[y.m_base.isin(k.index)]
for nme,m in dict(cyber=y.category=='Cyber',biochem=y.category.isin(['Biology','Chemistry']),biochem_wo_DrugDiscovery=y.category.isin(['Biology','Chemistry'])&(y.benchmark!='DrugDiscoveryBench'),swe=y.category=='Autonomous SWE',maths=y.category=='Mathematics').items():
    u=y[m].groupby('open').m_base.nunique(); print(nme,{o:f"{u.get(o,0)}/{(k.open==o).sum()}" for o in ('open','closed')}, 'open ones:',sorted(y[m&(y.open=='open')].m_base.unique())[:12] if u.get('open',0)<13 else '')
print('--- effort coverage: benchmarks where a release has 2+ effort levels, by category'); e=s[s.reasoning_level.notna()].groupby(['category','benchmark','m_base']).reasoning_level.nunique().reset_index(); e=e[e.reasoning_level>=2]; print(e.groupby(['category','benchmark']).m_base.nunique().sort_values(ascending=False).head(40).to_string())
