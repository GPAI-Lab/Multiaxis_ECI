"""Non-circular check of the profiles: a-priori benchmark categories (pipeline's category column) in place of the fitted axes. Same residuals as 05, group minus everyone else; bootstrap over families and benchmarks (90%)."""
from lib import *
s=pd.read_csv('05_resid_k1.csv'); s['m_date']=pd.to_datetime(s.m_date); rng=np.random.default_rng(0)
grp={'Autonomous SWE':'SWE','Cyber':'Cyber','Multimodal Understanding':'Visual','Mathematics':'Maths','Agentic Computer Use':'Agentic use','Trivia & Commonsense QA':'Facts/common','Advanced Language and Writing':'Writing','Core AGI Progress':'Core AGI','Biology':'Bio/chem','Chemistry':'Bio/chem','General Reasoning':'Gen. reasoning','Domain Specific Questions':'Domain Q'}
s['c']=s.category.map(grp).fillna(s.category); 
def prof(a,since,col='z',nb=500):
    x=s[s.m_date>=since]; A_=x[a.loc[x.index]]; B_=x[~a.loc[x.index]]; ga=A_.pivot_table(index='m_base_model',columns='benchmark',values=col); gb=B_.pivot_table(index='m_base_model',columns='benchmark',values=col); bs=[b for b in ga if b in gb and gb[b].notna().sum()>=3]; cat=pd.Series({b:s.loc[s.benchmark==b,'c'].iloc[0] for b in bs}); Ga,Gb=ga[bs].values,gb[bs].values; out={}
    R_=[]
    for i in range(nb+1):
        ia=np.arange(len(Ga)) if i==0 else rng.integers(0,len(Ga),len(Ga)); ib=np.arange(len(Gb)) if i==0 else rng.integers(0,len(Gb),len(Gb)); df=np.nanmean(Ga[ia],0)-np.nanmean(Gb[ib],0); w=np.sqrt((~np.isnan(Ga[ia])).sum(0)); r={}
        for c in cat.unique():
            j=np.where((cat.values==c)&~np.isnan(df))[0]
            if len(j)<2: continue
            if i: j=rng.choice(j,len(j))
            r[c]=np.average(df[j],weights=w[j])
        R_.append(r)
    R_=pd.DataFrame(R_); return R_.iloc[0],R_.iloc[1:].quantile(.05),R_.iloc[1:].quantile(.95),cat.value_counts()
G={'open':s.m_open=='open','CN':s.m_country=='CN','Anthropic':s.m_organization=='Anthropic','OpenAI':s.m_organization=='OpenAI','Google':s.m_organization=='Google DeepMind','xAI':s.m_organization=='xAI','Meta':s.m_organization=='Meta AI'}
o=[]
for n,a in G.items():
    m,l,h,c=prof(a,'2025-01-01'); 
    for k in m.index: o.append((n,k,m[k],l[k],h[k],c[k]))
o=pd.DataFrame(o,columns=['group','cat','m','lo','hi','nb']); o.to_csv('20_profiles_cat.csv',index=False); o['t']=[f"{a:+.2f} [{b:+.2f},{c:+.2f}] {n}" for a,b,c,n in zip(o.m,o.lo,o.hi,o.nb)]; print(o.pivot(index='cat',columns='group',values='t').to_string())
