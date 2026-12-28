"""Bio/chem (and cyber) benchmarks by lab and period: surprise given the model's general level (K=1 residual z) and left-out z (K=4)."""
from lib import *
s=pd.read_pickle('13_s.pkl'); s['lab']=s.m_organization.where(s.m_organization.isin(['Anthropic','OpenAI','Google DeepMind','Meta AI','xAI','Alibaba','DeepSeek']),'other'); 
bc=['Biology','Chemistry']; print({c:sorted(s[s.category==c].benchmark.unique()) for c in ('Biology','Chemistry','Cyber','Domain Specific Questions')})
s['dom']=np.where(s.category.isin(bc),'biochem',np.where(s.category=='Cyber','cyber',np.where(s.benchmark=='GPQA Diamond','GPQA Diamond','rest')))
s['per']=pd.cut(s.m_date,[pd.Timestamp('2023-01-01'),pd.Timestamp('2025-05-20'),pd.Timestamp('2026-01-01'),pd.Timestamp('2026-07-01'),pd.Timestamp('2027-01-01')],labels=['<=2025-05','2025H2','2026H1','2026H2'])
for col in ('z1','z4'):
    g=s.groupby(['dom','lab','per'],observed=True).agg(z=(col,'mean'),sem=(col,'sem'),fam=('m_base_model','nunique'),n=(col,'size')); g=g[g.n>=5]; print(col); print(g.loc[['biochem','cyber','GPQA Diamond']].round(2).unstack('per').to_string())
x=s[(s.m_date>='2026-01-01')&(s.dom.isin(['biochem','GPQA Diamond']))]; print(x[['model','benchmark','score','fitted_mean','z1','z4','source']].sort_values('z1').head(30).to_string())
