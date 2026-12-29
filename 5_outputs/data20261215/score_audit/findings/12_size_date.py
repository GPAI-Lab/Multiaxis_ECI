"""At fixed size, do small open models improve with time? logit(score) ~ log10(size) + years + reasoning mode, models whose name states total parameters. Bootstrap over base models."""
from lib import *
d=pd.read_csv('meta_size.csv').set_index('model'); s=S[S.model.isin(d.index)].copy(); s=s[~s.model.str.contains('17B-1|8x|A17B-E',regex=True)]
for c in ('size','base_model','yr','regime','training_flop','organization'): s['m_'+c]=s.model.map(d[c])
rng=np.random.default_rng(0)
def fit(x,cols):
    n=x.n_items.fillna(100).clip(5,1000); c=x.lower_bound.fillna(0); y=(x.score-c)/(1-c); y=(y.clip(0,1)*n+.5)/(n+1); y=np.log(y/(1-y)).values
    X=np.c_[np.ones(len(x)),x[cols].values]; return X,y
print('benchmark | n scores, base models | per 10x size | per year at fixed size | reasoning')
for b in ['SimpleQA Verified','MMLU','DTBench','SimpleBench','GPQA Diamond','OTIS Mock AIME 2024-2025','MATH Level 5','GSM8K','LMCA','WeirdML v2','Chess Puzzles','Mystery Game Puzzles','ARC AI2','HellaSwag']:
    x=s[(s.benchmark==b)&s.m_size.notna()].copy()
    if x.m_base_model.nunique()<10: print(b,'only',x.m_base_model.nunique()); continue
    x['ls']=np.log10(x.m_size); x['rs']=(x.m_regime=='reasoning').astype(float); cols=['ls','m_yr']+(['rs'] if 0.05<x.rs.mean()<.95 else []); X,y=fit(x,cols)
    fs=x.m_base_model.values; u=np.unique(fs); idx={f:np.where(fs==f)[0] for f in u}; w=1/pd.Series(fs).map(pd.Series(fs).value_counts()).values
    def ols(i): W=np.sqrt(w[i]); return np.linalg.lstsq(X[i]*W[:,None],y[i]*W,rcond=None)[0]
    b0=ols(np.arange(len(y))); B=np.array([ols(np.concatenate([idx[f] for f in rng.choice(u,len(u))])) for _ in range(800)])
    print(f"{b:26s} n={len(x)}, {len(u)} | "+' | '.join(f"{c}: {b0[i+1]:+.2f} [{np.quantile(B[:,i+1],.05):+.2f},{np.quantile(B[:,i+1],.95):+.2f}]" for i,c in enumerate(cols)))
x=s[(s.benchmark=='SimpleQA Verified')&(s.m_size.notna())].sort_values('m_size'); print(x[['model','m_size','release_date','score']].to_string())
# open models without a size in the name, for context, and the closed frontier
y=s[(s.benchmark=='SimpleQA Verified')&s.m_size.isna()]; y=y.assign(open=y.model.map(d.open)); print(y.sort_values('score',ascending=False).drop_duplicates('m_base_model').groupby('open')[['model','release_date','score']].head(14).to_string())
