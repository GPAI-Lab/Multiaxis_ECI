"""Floor censoring vs base: LOO on the scores not raised to chance (same likelihood in both fits), PIT with the raised scores randomised."""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az
from scipy.special import logsumexp
S=sys.argv[1]
def rd(k):
    z=[]
    for c in range(6):
        if k=="base": z.append(dict(np.load(f"{S}/ex_base_{c}.npz"))); continue
        q=[np.load(f"{S}/fx_{k}_{c}_{o}.npz") for o in range(4)]; w=dict(q[0]); w["LD"]=np.concatenate([a["LD"] for a in q]); w["below"]=np.concatenate([a["below"] for a in q]); z.append(w)
    ld=np.concatenate([a["LD"] for a in z]).astype(float); b=np.concatenate([a["below"] for a in z]); lw,kk=az.psislw(-ld.T); lw=np.asarray(lw).T
    return dict(e=logsumexp(lw+ld,axis=0),pit=(np.exp(lw)*b).sum(0),k=np.asarray(kk),z=z[0])
B,C=rd("base"),rd("floorcens"); r=C["z"]["raised"].astype(bool); be=C["z"]["benchmark"]; mo=C["z"]["model"]; K=C["z"]["keep"]
assert (B["z"]["benchmark"]==be).all() and (B["z"]["model"]==mo).all()
pc=np.where(r,C["pit"]*C["z"]["usc"],C["pit"]); d=C["e"]-B["e"]
L=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string")
rel=pd.Series(mo).map(L["node"] if "node" in L else L.iloc[:,1]).fillna(pd.Series(mo)); rc=pd.factorize(rel)[0]; rng=np.random.default_rng(0)
def boot(x): s=np.bincount(rc,x); return np.std([s[rng.integers(0,len(s),len(s))].sum() for _ in range(1000)])
aff=np.isin(be,np.unique(be[r]))
for n,m in (("not raised",~r),("  in the 14 benchmarks",~r&aff),("  elsewhere",~r&~aff)): x=np.where(m,d,0); print(n,m.sum(),"dLOO",x.sum().round(1),"se release",boot(x).round(1))
print("k>.7",(B["k"]>.7).sum(),(C["k"]>.7).sum())
f=lambda p,m:f"var {p[m&K].var():.4f} cov90 {((p[m&K]>.05)&(p[m&K]<.95)).mean():.3f} mean {p[m&K].mean():.3f}"
for n,m in (("all",r|~r),("not raised",~r),("raised",r),("14 benchmarks",aff)): print(n,(m&K).sum(),"| base",f(B["pit"],m),"| cens",f(pc,m))
u=np.minimum
for b in ("Mystery Game Puzzles","Furniture Assembly","Chess Puzzles","GPQA Diamond","VPCT","GPQA Main Chemistry"):
    m=be==b; print(f"{b:24s} n {m.sum():3d} raised {(m&r).sum():2d} dLOO not raised {d[m&~r].sum():6.1f} | base {f(B['pit'],m)} | cens {f(pc,m)}")
# same event for both fits on the raised scores: P(score <= chance), left out
sys.path.insert(0,"4_diagnostics"); from pathlib import Path; import integrated_loo as il
fi=il.load_fit(Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/trace_mirt_k1_lineageprior_lineagebm.nc"),[0]); N=fi["n_items"]; c=fi["c"] if fi["c"].shape==(len(be),) else fi["c"][fi["data"].bench_idx]
i=np.where(r)[0]; cn=c[i]*N[i]; whole=np.abs(cn-np.rint(cn))<1e-6
pB=B["pit"][i]+.5*np.where(whole,np.exp(B["e"][i]),0); pC=np.exp(C["e"][i])
print("check cens: exp(LOO) vs predicted share, max gap",np.abs(pC-C["pit"][i]).max().round(3),"whole cN",whole.sum(),"base pmf range",np.exp(B["e"][i]).min().round(3),np.exp(B["e"][i]).max().round(3))
x=np.zeros(len(be)); x[i]=np.log(pC)-np.log(pB); t=np.where(r,x,d)
print("raised, P(<=chance): mean base",pB.mean().round(3),"cens",pC.mean().round(3),"dLOO",x.sum().round(1),"se rel",boot(x).round(1)); print("total dLOO, censored data",t.sum().round(1),"se rel",boot(t).round(1))
for b in np.unique(be[r]): m=be==b; print(f"  {b:26s} total {t[m].sum():6.1f}")
