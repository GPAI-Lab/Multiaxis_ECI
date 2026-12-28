"""Benchmarks on an unexpected axis or on none: loading shares with uncertainty, and a model-light check, the mean correlation of the benchmark's K=1 residuals with those of the benchmarks of each axis."""
from lib import *
sh=np.maximum(A,0)**2; sh=sh/sh.sum(-1,keepdims=True); s=pd.read_csv('05_resid_k1.csv'); w=s.pivot_table(index='m_base_model',columns='benchmark',values='z'); C=w.corr(min_periods=10)
f=pd.read_csv(F+'mirt_residuals.csv')
top=np.argmax(sh,-1); n=S.groupby('benchmark').size(); cat=S.groupby('benchmark').category.first(); r=[]
for i,b in enumerate(BENCH):
    k=DOM[i]; row=dict(b=b,cat=cat.get(b),n=n.get(b),ax=k+1,share=SHARE[i,k],P_first=(top[:,i]==k).mean(),chains=np.mean([(np.bincount(top[CH==c,i],minlength=4).argmax()==k) for c in np.unique(CH)]),norm=np.sqrt((AM[i]**2).sum()))
    for j in range(4):
        o=[q_ for q_ in w.columns if q_!=b and DOM[BENCH.index(q_)]==j and SHARE[BENCH.index(q_),j]>.5]; v=C.loc[b,o].dropna(); row[f'r{j+1}']=v.mean() if len(v)>=3 else np.nan; row[f'n{j+1}']=len(v)
    r.append(row)
r=pd.DataFrame(r); r.to_csv('19_bench_odd.csv',index=False)
odd=['MCP Atlas','SWE-Bench Pro V2','SimpleBench','InterCode-CTF','DeepSWE','TriviaQA','GDP.pdf v1.1','DrugDiscoveryBench','AudioMultiChallenge','EBR-bench','LMCA','Chess Puzzles','Furniture Assembly','FrontierMath Erdos','SimpleQA Verified','LAB-Bench LitQA2','CL-bench','TutorBench','MMLU','DTBench','Balrog','Visual Task Assessment (VISTA)','SpireClimb','BlueprintBench 2','CTI-REALM','GeoBench','VPCT','APEX-Agents','FrontierCode','SWE Atlas']
print(r[r.b.isin(odd)].round(2).to_string()); print(r.sort_values('norm').head(12).round(2).to_string())
