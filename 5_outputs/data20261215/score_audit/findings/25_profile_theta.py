"""Lab profiles on the fitted abilities, full posterior: mean theta_k net of the general level (K=1 ability, linear + quadratic) for releases since 2025 with >=8 scores, lab minus the rest; range over the 49 chain medians."""
from lib import *
d=pd.read_csv('meta_g1.csv'); d['date']=pd.to_datetime(d.date); P=np.load('pred.npy')
o=d[(d.date>='2025-01-01')&(d.n>=8)&d.g1.notna()].sort_values('n',ascending=False).drop_duplicates('base_model'); ix=o.index.values; X=np.c_[np.ones(len(ix)),o.g1,o.g1**2]; M=np.eye(len(ix))-X@np.linalg.pinv(X); print(len(ix),'releases')
r=[]
for n,T in (('theta',TH),('pred',P)):
    Y=np.einsum('ij,sjk->sik',M,T[:,ix])
    for g,m in {'open - closed':o.open=='open','CN - US':o.country=='CN','Anthropic':o.organization=='Anthropic','OpenAI':o.organization=='OpenAI','Google':o.organization=='Google DeepMind','xAI':o.organization=='xAI','Meta':o.organization=='Meta AI'}.items():
        m=m.values; q_=Y[:,m].mean(1)-Y[:,~m].mean(1); row=[n,g,int(m.sum())]
        for k in range(4):
            c=[np.median(q_[CH==h,k]) for h in np.unique(CH)]; row.append(f"{np.median(q_[:,k]):+.2f} [{np.quantile(q_[:,k],.05):+.2f},{np.quantile(q_[:,k],.95):+.2f}] ch {np.mean(np.sign(c)==np.sign(np.median(q_[:,k]))):.0%}")
        r.append(row)
r=pd.DataFrame(r,columns=['reading','group','n']+NAMES); r.to_csv('25_profile_theta.csv',index=False); print(r.to_string())
h=pd.read_csv('23_humans.csv'); print(len(h),'benchmarks with a human baseline; best AI >= top human tier on',(h.passed!='not yet').sum()); y=S.copy(); y['d']=pd.to_datetime(y.release_date)
for b in h[h.passed=='not yet'].b: print(b,'last model tested',y[y.benchmark==b].d.max().date(),'best among 2026H2 releases',y[(y.benchmark==b)&(y.d>='2026-07-01')].score.max())
