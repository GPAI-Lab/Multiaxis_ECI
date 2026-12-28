"""Disjoint random halves of the chains: how different are the published numbers? Difference of halves / 2 = Monte Carlo error of the full pool."""
from common import *
o=pickle.load(open(W+"splits.pkl","rb")); full=pickle.load(open(W+"full.pkl","rb")); H=[(a,b) for _,a,b in o["half"]]; sd=(full["q"][2]-full["q"][0])/2.563; se=np.stack([(full["q"][j]*0+0) for j in range(3)])
DQ=np.stack([a["q"]-b["q"] for a,b in H]); SE=np.sqrt((DQ**2).mean(0))/2/sd   # (3,951,4), full pool
print("reading on predicted scores, displayed candidates: Monte Carlo error of the full pool in posterior sd, 50/95/max | typical |half - half| of the median in sd")
for k in range(4):
    c=np.isin(model,full["cand"][k]); f=np.array([model.index(x) for x in full["fit"][k]])
    print(f" axis {k+1} n {c.sum()} median {np.quantile(SE[1][c,k],[.5,.95,1]).round(3)} q10 {np.quantile(SE[0][c,k],[.5,.95,1]).round(3)} q90 {np.quantile(SE[2][c,k],[.5,.95,1]).round(3)} | halves {np.quantile(abs(DQ[:,1][:,c,k])/sd[c,k],[.5,.95]).round(3)} | frontier fit set ({len(f)}): median {np.quantile(SE[1][f,k],[.5,1]).round(3)}, posterior sd {np.median(sd[f,k]).round(2)}")
    # ranks among candidates
    r=lambda q:pd.Series(-q[c,k]).rank().values; R=[(r(a["q"][1]),r(b["q"][1])) for a,b in H]; r0=r(full["q"][1]); t10=r0<=10
    print("     top 10: mean |rank difference| between halves",np.mean([abs(x-y)[t10].mean() for x,y in R]).round(2),"max",max(abs(x-y)[t10].max() for x,y in R),"| same leader in",np.mean([x.argmin()==y.argmin() for x,y in R]).round(2),"| overlap of the two top 10",np.mean([len(set(np.argsort(x)[:10])&set(np.argsort(y)[:10])) for x,y in R]).round(1),"| rank correlation",np.mean([np.corrcoef(x,y)[0,1] for x,y in R]).round(4))
    print("     candidates in one half only",np.mean([len(set(a["cand"][k])^set(b["cand"][k])) for a,b in H]).round(1),"of",len(full["cand"][k]),"| trend fit set: releases in one half only",np.mean([len(set(a["fit"][k])^set(b["fit"][k])) for a,b in H]).round(1),"of",len(full["fit"][k]),"| dominant benchmarks in one half only",np.mean([len(set(a["dom"][k])^set(b["dom"][k])) for a,b in H]).round(1),"of",len(full["dom"][k]))
yr=lambda s:(pd.to_datetime(s)-pd.Timestamp("2000-01-01")).dt.days/30.44
g=lambda x:x["cx"].set_index(["axis","tier"]); cols=["crossover_date_median","hdi80_low","hdi80_high"]
D=np.stack([np.stack([(yr(g(a)[c])-yr(g(b)[c])).reindex(g(full).index).values for c in cols],1) for a,b in H]); S=np.sqrt(np.nanmean(D**2,0))/2
t=pd.DataFrame(S.round(1),index=g(full).index,columns=["se median","se low","se high"]); t["halves |diff| median, mean"]=np.nanmean(abs(D[:,:,0]),0).round(1); t["max"]=np.nanmax(abs(D[:,:,0]),0).round(1); t["80% width, months"]=(yr(g(full)[cols[2]])-yr(g(full)[cols[1]])).round(0)
for n in ("early","late","no31"): t[n]=(yr(g(o[n])[cols[0]])-yr(g(full)[cols[0]])).reindex(t.index).round(1)
t["seeds, range"]=pd.concat([yr(g(x)[cols[0]]).reindex(t.index) for x in o["seed"]],axis=1).agg(np.ptp,axis=1).round(1)
t["single chains, range"]=pd.concat([yr(g(x)[cols[0]]).reindex(t.index) for x in o["single"]],axis=1).agg(np.ptp,axis=1).round(1)
print("\ncrossing dates, months: Monte Carlo error of the full pool, and differences"); print(t.to_string())
print("placement importance weights, lowest ESS share over halves per axis",np.min([[i[0] for i in x["info"]] for h in H for x in h],0).round(2),"median",np.median([[i[0] for i in x["info"]] for h in H for x in h],0).round(2)); print("halves where the human benchmark set changes, per axis",np.mean([[bool(i[1]) for i in x["info"]] for h in H for x in h],0).round(2))
z=(o["late"]["q"][1]-o["early"]["q"][1])/sd; print("late - early half of the draws, reading medians in sd, 50/95/max per axis",[np.quantile(abs(z[np.isin(model,full['cand'][k]),k]),[.5,.95,1]).round(2).tolist() for k in range(4)])
