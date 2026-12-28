"""Which benchmarks drive each lab x axis cell; leave-one-benchmark-out range; split halves by release date; source effects."""
from lib import *
s=pd.read_csv('05_resid_k1.csv'); s['m_date']=pd.to_datetime(s.m_date); s=s[s.m_date>='2025-01-01']
def tab(a,r,k,minA=1,minR=3):
    x=s[s.ax==k]; o=[]
    for b,g in x.groupby('benchmark'):
        ga=g[a.loc[g.index]].groupby('m_base_model').z.mean(); gr=g[r.loc[g.index]].groupby('m_base_model').z.mean()
        if len(ga)>=minA and len(gr)>=minR: o.append((b,ga.mean()-gr.mean(),len(ga),len(gr),g.share.iloc[0]))
    t=pd.DataFrame(o,columns=['b','d','na','nr','share']); t['w']=np.sqrt(t.na); return t.sort_values('d')
C=[('open-closed 3',s.m_open=='open',s.m_open=='closed',2),('open-closed 4',s.m_open=='open',s.m_open=='closed',3),('open-closed 2',s.m_open=='open',s.m_open=='closed',1),('Anthropic 2',s.m_organization=='Anthropic',s.m_organization!='Anthropic',1),('OpenAI 3',s.m_organization=='OpenAI',s.m_organization!='OpenAI',2),('OpenAI 4',s.m_organization=='OpenAI',s.m_organization!='OpenAI',3),('Google 2',s.m_organization=='Google DeepMind',s.m_organization!='Google DeepMind',1),('Google 4',s.m_organization=='Google DeepMind',s.m_organization!='Google DeepMind',3),('xAI 4',s.m_organization=='xAI',s.m_organization!='xAI',3),('Meta 4',s.m_organization=='Meta AI',s.m_organization!='Meta AI',3)]
allt=[]
for n,a,r,k in C:
    t=tab(a,r,k); m=np.average(t.d,weights=t.w); lo=[np.average(t.d.drop(i),weights=t.w.drop(i)) for i in t.index]
    print(f"\n{n}: {m:+.2f}, leave-one-out {min(lo):+.2f}..{max(lo):+.2f}; positive on {(t.d>0).sum()}/{len(t)}"); print('   '+'; '.join(f"{b} {dd:+.1f}({na}/{nr})" for b,dd,na,nr in zip(t.b,t.d,t.na,t.nr))); t['cell']=n; allt.append(t)
pd.concat(allt).to_csv('06_drivers.csv',index=False)
