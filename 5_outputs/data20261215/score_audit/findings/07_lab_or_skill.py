"""Are the axes skills or labs? (a) share of variance of each ability net of the general level explained by lab (closed+open, release families since 2025), per draw, with permutation null;
(b) same-axis vs cross-axis correlation of K=1 residuals between benchmarks, raw and after removing each lab's mean on each benchmark."""
from lib import *
P=np.load('pred.npy'); d=pd.read_csv('meta_g1.csv'); d['date']=pd.to_datetime(d.date); cov=d[[f'cov{k}' for k in range(1,5)]].values
big=d.organization.map(d.groupby('organization').base_model.nunique())>=5
ok=(d.date>='2025-01-01')&big&(d.n>=8)&d.g1.notna()
# one row per family: best scored effort
o=d[ok].sort_values('n',ascending=False).drop_duplicates('base_model'); ix=o.index.values; lab=o.organization.values; print(len(ix),'families,',pd.Series(lab).value_counts().to_dict())
rng=np.random.default_rng(0); L=pd.get_dummies(lab).values.astype(float); L=L/ L.sum(0)
def r2(y,lab_): 
    g=np.zeros_like(y); 
    for l in np.unique(lab_): j=lab_==l; g[j]=y[j].mean(0)
    return 1-((y-g)**2).sum(0)/((y-y.mean(0))**2).sum(0)
X=np.c_[np.ones(len(ix)),o.g1.values,o.g1.values**2]; H_=np.eye(len(ix))-X@np.linalg.pinv(X)
for n,T in (('theta',TH),('pred',P)):
    res=[]; nul=[]
    for s_ in range(0,len(T),12):
        y=H_@T[s_][ix]; res.append(r2(y,lab)); nul.append(r2(y,rng.permutation(lab)))
    res,nul=np.array(res),np.array(nul); print(n,'share of off-general variance explained by lab:',[f"{np.median(res[:,k]):.2f} [{np.quantile(res[:,k],.1):.2f},{np.quantile(res[:,k],.9):.2f}] (null {np.median(nul[:,k]):.2f})" for k in range(4)])
s=pd.read_csv('05_resid_k1.csv'); s['m_date']=pd.to_datetime(s.m_date); s=s[s.m_date>='2025-01-01']
def corr(col,lab=None):
    x=s if lab is None else s[lab]; w=x.pivot_table(index='m_base_model',columns='benchmark',values=col); c=w.corr(min_periods=12); b=list(c); o=[]
    for i in range(len(b)):
        for j in range(i):
            if np.isfinite(c.iloc[i,j]): o.append((b[i],b[j],c.iloc[i,j],DOM[BENCH.index(b[i])],DOM[BENCH.index(b[j])],SHARE[BENCH.index(b[i])].max()*SHARE[BENCH.index(b[j])].max(), float(np.dot(np.sqrt(SHARE[BENCH.index(b[i])]),np.sqrt(SHARE[BENCH.index(b[j])])))))
    return pd.DataFrame(o,columns=['a','b','r','ka','kb','w','cos'])
s['z2']=s.z-s.groupby(['benchmark','m_organization']).z.transform('mean')
s['nlab']=s.groupby(['benchmark','m_organization']).m_base_model.transform('nunique')
for n,c in (('raw',corr('z')),('lab mean removed',corr('z2',s.nlab>=3))):
    same=c.ka==c.kb; print(n,'pairs',len(c),'same-axis r',c.r[same].mean().round(3),'cross-axis r',c.r[~same].mean().round(3),'| corr(r, cosine of loadings)',np.corrcoef(c.r,c.cos)[0,1].round(3)); print('   by axis',{k+1:(round(c.r[same&(c.ka==k)].mean(),2),int((same&(c.ka==k)).sum())) for k in range(4)})
