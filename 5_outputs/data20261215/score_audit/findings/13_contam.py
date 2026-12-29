"""Public vs private/semi-private: does a lab (or group) beat the model's expectation on public benchmarks more than on held-out ones? Double difference: lab's mean left-out z on public minus on non-public benchmarks, each centred on all other labs on the same benchmark. Bootstrap over release families; permutation of the access label over benchmarks gives the noise due to which benchmarks are which.
Two baselines: left-out z of the K=4 fit, and residual z of the K=1 fit."""
from lib import *; from scipy.stats import norm
d=pd.read_csv('meta_g1.csv').set_index('model'); s=S[S.model.isin(d.index)&S.left_out_pit.notna()].copy(); s['z4']=norm.ppf(s.left_out_pit.clip(.002,.998)); k1=pd.read_csv('05_resid_k1.csv').drop_duplicates(['model','benchmark']).set_index(['model','benchmark']).z; s['z1']=[k1.get((a,b),np.nan) for a,b in zip(s.model,s.benchmark)]
bm=pd.read_csv(R+'0_input/benchmarks.csv').set_index('name'); s['acc']=s.benchmark.map(bm.access); s['bdate']=pd.to_datetime(s.benchmark.map(bm.release_date)); 
for c in ('base_model','open','country','organization'): s['m_'+c]=s.model.map(d[c])
s['m_date']=pd.to_datetime(s.model.map(d.publication_date)); s['ax']=s.benchmark.map({b:DOM[i] for i,b in enumerate(BENCH)}); s.to_pickle('13_s.pkl')
s=s[s.m_date>='2025-01-01']; s['pub']=(s.acc=='public'); s=s[s.acc.isin(['public','private','semi_private'])]
rng=np.random.default_rng(0)
# family x benchmark means
def dd(mask,col,nb=1000,strat=None):
    x=s[['m_base_model','benchmark','pub',col]].assign(g=mask.values).dropna().groupby(['g','m_base_model','benchmark','pub'])[col].mean().reset_index()
    a,r=x[x.g],x[~x.g]; rb=r.groupby('benchmark')[col].agg(['mean','size']); rb=rb[rb['size']>=4]['mean']; a=a[a.benchmark.isin(rb.index)].copy(); a['c']=a[col]-a.benchmark.map(rb)
    est=lambda q_: q_.c[q_.pub].mean()-q_.c[~q_.pub].mean()
    e=est(a); f=a.m_base_model.unique(); gp={k:v for k,v in a.groupby('m_base_model')}; B=[est(pd.concat([gp[i] for i in rng.choice(f,len(f))])) for _ in range(300)]
    be=a.groupby('benchmark').agg(c=('c','mean'),n=('c','size'),pub=('pub','first')); 
    def e2(p): return np.average(be.c[p],weights=np.sqrt(be.n[p]))-np.average(be.c[~p],weights=np.sqrt(be.n[~p]))
    p0=be.pub.values; obs=e2(p0); nul=np.array([e2(rng.permutation(p0)) for _ in range(2000)]); pv=(np.abs(nul)>=abs(obs)).mean()
    return e,np.quantile(B,.05),np.quantile(B,.95),obs,pv,len(f),int(p0.sum()),int((~p0).sum()),a.c[a.pub].mean(),a.c[~a.pub].mean()
rows=[]
G={'open':s.m_open=='open','CN':s.m_country=='CN'}; 
for o in ('Anthropic','OpenAI','Google DeepMind','xAI','Meta AI','Alibaba','DeepSeek','Moonshot','Z.ai (Zhipu AI)','Mistral AI','MiniMax','Thinking Machines'): G[o]=s.m_organization==o
for col in ('z4','z1'):
    for n,m in G.items(): rows.append((col,n)+tuple(np.round(dd(m,col),2)))
r=pd.DataFrame(rows,columns=['base','group','DD','lo','hi','DD by benchmark','p (benchmark perm)','families','public b','heldout b','public','heldout']); r.to_csv('13_contam.csv',index=False); print(r.to_string())
