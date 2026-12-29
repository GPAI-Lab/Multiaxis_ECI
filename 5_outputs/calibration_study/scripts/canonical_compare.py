import pandas as pd, numpy as np
N="../traces_backup/canonical_20261215_refit/5_outputs/data20261215/canonical_humanmerge/"; O="5_outputs/data20261215/canonical_humanmerge/"
a,b=pd.read_csv(N+"all_models_eci.csv"),pd.read_csv(O+"all_models_eci.csv"); print(list(a.columns))
key="model" if "model" in a else a.columns[0]; m=a.merge(b,on=key,suffixes=("_n","_o")); mean=[c for c in a.columns if c in("mean","eci_mean","eci")][0]
d=m[mean+"_n"]-m[mean+"_o"]; print("models",len(a),len(b),len(m),"corr",np.corrcoef(m[mean+"_n"],m[mean+"_o"])[0,1].round(4),"spearman",m[[mean+"_n",mean+"_o"]].corr("spearman").iloc[0,1].round(4),"mean diff",d.mean().round(2),"abs median",d.abs().median().round(2),"p95",d.abs().quantile(.95).round(2))
lo,hi=[c for c in a.columns if "low" in c or "lo" in c.split("_")][:1],[c for c in a.columns if "high" in c or "hi" in c.split("_")][:1]
if lo and hi: print("median interval width new/old",(m[hi[0]+"_n"]-m[lo[0]+"_n"]).median().round(2),(m[hi[0]+"_o"]-m[lo[0]+"_o"]).median().round(2))
m["d"]=d; nobs=[c for c in m if c.startswith("n_obs")]; print(m.reindex(d.abs().sort_values(ascending=False).index).head(12)[[key,mean+"_n",mean+"_o","d"]+nobs[:1]].round(1).to_string())
print("TOP new"); print(a.sort_values(mean,ascending=False).head(12)[[key,mean]].round(1).to_string()); print("TOP old"); print(b.sort_values(mean,ascending=False).head(12)[[key,mean]].round(1).to_string())
for f in ("human_groups_eci.csv","sota.csv"): 
    for q,n in ((N,"new"),(O,"old")): print(n,f); print(pd.read_csv(q+f).head(9).round(2).to_string())
