"""Model-light lab profiles. Each score's surprise given the model's GENERAL level (K=1 fit of the same data): r = PIT-like normalised residual against K=1.
r_mb = (logit y - logit mu_K1)/ (slope-based unit): expressed in K=1 ability units (sd of models). Group mean per benchmark, then per axis; bootstrap over release families and benchmarks."""
from lib import *
import h5py
f=h5py.File(F+'trace_mirt_k1.nc'); p=f['posterior']; print({v:p[v].shape for v in ('A','D','theta','ceiling_d') if v in p}); dec=lambda v:[x.decode() if isinstance(x,bytes) else str(x) for x in p[v][:]]
bn,mn=dec('bench'),dec('model'); A1=np.median(p['A'][:,::10],(0,1)).reshape(len(bn),-1)[:,0]; D1=np.median(p['D'][:,::10],(0,1)); th=np.median(p['theta'][:,::10],(0,1)).reshape(len(mn),-1)[:,0]; dd=np.median(p['ceiling_d'][:,::10],(0,1))
d=pd.read_csv('meta.csv').set_index('model'); d['g1']=pd.Series(th,index=mn); d['g1']=(d.g1-d.g1.mean())/d.g1.std(); d.to_csv('meta_g1.csv')
sd=th.std(); s=S.copy(); bi={b:i for i,b in enumerate(bn)}; mi={m:i for i,m in enumerate(mn)}; s=s[s.model.isin(mi)&s.benchmark.isin(bi)]
b=s.benchmark.map(bi).values; m=s.model.map(mi).values; c=s.lower_bound.fillna(0).values; dc=dd[b]
n=s.n_items.fillna(100).clip(5,400).values
yy=((s.score.values-c)/(dc-c)); yy=(np.clip(yy,0,1)*n+.5)/(n+1); s['e']=(np.log(yy/(1-yy))-(A1[b]*th[m]-D1[b]))
# spread per benchmark, robust; residual in benchmark sd
s['z']=s.e/s.groupby('benchmark').e.transform(lambda x:1.4826*np.median(np.abs(x-x.median()))+1e-6); s['z']=s.z.clip(-4,4)
s['ab']=(s.e/(A1[b]*sd)).clip(-3,3)      # in sd of general ability
s['ax']=s.benchmark.map({x:DOM[i] for i,x in enumerate(BENCH)}); s['share']=s.benchmark.map({x:SHARE[i].max() for i,x in enumerate(BENCH)})
for x in ('open','country','base_model','date','organization','regime'): s['m_'+x]=s.model.map(d[x])
s.to_csv('05_resid_k1.csv',index=False)
rng=np.random.default_rng(1)
def prof(mask,ref,since='2025-07-01',col='z',nb=600,minsh=0,maxb=None):
    x=s[(pd.to_datetime(s.m_date)>=since)&(s.share>=minsh)]; a=x[mask.loc[x.index]]; r=x[ref.loc[x.index]]
    fa=a.m_base_model.unique(); fr=r.m_base_model.unique(); out=np.full((nb+1,4),np.nan)
    bens=[q_ for q_ in a.benchmark.unique() if (a.benchmark==q_).sum()>=1 and (r.benchmark==q_).sum()>=3]; ax=np.array([DOM[BENCH.index(q_)] for q_ in bens])
    # family x benchmark means
    ga=a[a.benchmark.isin(bens)].pivot_table(index='m_base_model',columns='benchmark',values=col)[bens]; gr=r[r.benchmark.isin(bens)].pivot_table(index='m_base_model',columns='benchmark',values=col)[bens]
    Ga,Gr=ga.values,gr.values
    for i in range(nb+1):
        ia=np.arange(len(Ga)) if i==0 else rng.integers(0,len(Ga),len(Ga)); ir=np.arange(len(Gr)) if i==0 else rng.integers(0,len(Gr),len(Gr))
        df=np.nanmean(Ga[ia],0)-np.nanmean(Gr[ir],0); w=np.sqrt((~np.isnan(Ga[ia])).sum(0))
        for k in range(4):
            j=np.where((ax==k)&~np.isnan(df))[0]
            if len(j)<2: continue
            if i>0: j=rng.choice(j,len(j))
            out[i,k]=np.average(df[j],weights=w[j])
    return out,[(ax==k).sum() for k in range(4)],len(Ga),len(Gr)
def line(n,o,nb,na,nr):
    print(f"{n:22s} fam {na}/{nr} | "+' | '.join(f"{NAMES[k][:9]} {o[0,k]:+.2f} [{np.nanquantile(o[1:,k],.05):+.2f},{np.nanquantile(o[1:,k],.95):+.2f}] ({nb[k]})" for k in range(4)))
if __name__=='__main__':
    print('units: benchmark sd of K=1 residuals; group minus everyone else; 90% bootstrap')
    G={'open vs closed':(s.m_open=='open',s.m_open=='closed'),'CN vs US':(s.m_country=='CN',s.m_country=='US')}
    for o in ('Anthropic','OpenAI','Google DeepMind','xAI','Meta AI','Alibaba','DeepSeek','Moonshot','Z.ai (Zhipu AI)','Mistral AI','Thinking Machines'): G[o]=(s.m_organization==o,s.m_organization!=o)
    for since in ('2025-01-01','2026-05-01'):
        print('\nsince',since)
        for n,(a,r) in G.items():
            try: line(n,*prof(a,r,since))
            except Exception as ex: print(n,ex)
