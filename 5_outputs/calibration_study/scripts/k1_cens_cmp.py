"""Compare K=1 fits that all read the raised scores as "at or below chance"; the first kind is the reference.
Usage: k1_cens_cmp.py DIR kind0,kind1,...   (CH=chains)"""
import sys,os,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az
from scipy.special import logsumexp
S=sys.argv[1]; kinds=sys.argv[2].split(","); CH=[int(c) for c in os.environ.get("CH","0,1,2,3,4,5").split(",")]
def rd(k):
    z=[]
    for c in CH:
        q=[np.load(f"{S}/fx_{k}_{c}_{o}.npz") for o in range(4)]; w=dict(q[0]); w["LD"]=np.concatenate([a["LD"] for a in q]); w["below"]=np.concatenate([a["below"] for a in q]); z.append(w)
    ld=np.concatenate([a["LD"] for a in z]).astype(float); b=np.concatenate([a["below"] for a in z]); lw,kk=az.psislw(-ld.T); lw=np.asarray(lw).T
    per=[]
    for a in z: l=a["LD"].astype(float); q=np.asarray(az.psislw(-l.T)[0]).T; per.append(logsumexp(q+l,axis=0).sum())
    p=(np.exp(lw)*b).sum(0); r=z[0]["raised"].astype(bool); p=np.where(r,p*z[0]["usc"],p)
    return dict(e=logsumexp(lw+ld,axis=0),pit=p,k=np.asarray(kk),per=np.array(per),z=z[0])
R={k:rd(k) for k in kinds}; r0=R[kinds[0]]; be,mo,K=r0["z"]["benchmark"],r0["z"]["model"],r0["z"]["keep"]
for x in R.values(): assert (x["z"]["benchmark"]==be).all() and (x["z"]["model"]==mo).all()
B="5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/"
L=pd.read_csv(B+"lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string"); rel=pd.Series(mo).map(L["node"]).fillna(pd.Series(mo)); rc=pd.factorize(rel)[0]
key=rel+"@"+be; size=key.map(key.value_counts()).to_numpy(); rng=np.random.default_rng(0)
def boot(x): s=np.bincount(rc,x); return np.std([s[rng.integers(0,len(s),len(s))].sum() for _ in range(1000)])
mu=pd.read_csv(B+"mirt_residuals.csv").drop_duplicates(["model","benchmark"]).set_index(["model","benchmark"]).pred_mean.reindex(pd.MultiIndex.from_arrays([mo,be])).to_numpy(); edge=np.minimum(mu,1-mu)
f=lambda p,m:f"var {p[m&K].var():.4f} cov90 {((p[m&K]>.05)&(p[m&K]<.95)).mean():.3f} core {((p[m&K]>.25)&(p[m&K]<.75)).mean():.3f}"
every=np.ones(len(be),bool); G=[("all",every),("alone",size==1),("2-3",(size>1)&(size<4)),("4+",size>=4)]+[(f"edge {a}-{b}",(edge>a)&(edge<=b)) for a,b in ((0,.05),(.05,.1),(.1,.2),(.2,.35),(.35,.51))]+[("low side <.1",mu<.1),("high side >.9",mu>.9)]
for k,x in R.items():
    d=x["e"]-r0["e"]; print(f"\n{k}: elpd {x['e'].sum():.1f} per-chain {np.round(x['per'])} k>.7 {(x['k']>.7).sum()}")
    for n,m in G: y=np.where(m,d,0); print(f"  {n:14s} n {(m&K).sum():5d} {f(x['pit'],m)}"+("" if k==kinds[0] else f"  dLOO {y.sum():7.1f} +- {boot(y):.1f}"))
for i,a in enumerate(kinds[1:],1):
    for b in kinds[i+1:]: y=R[b]["e"]-R[a]["e"]; print(f"\n{b} - {a}: {y.sum():.1f} +- {boot(y):.1f}")
t=pd.DataFrame({"b":be,"keep":K,**{k:R[k]["pit"] for k in kinds}}); g=t[t.keep].groupby("b"); n=g.size(); v=g[kinds].var().loc[n[n>=40].index]
print("\nbenchmarks n>=40",len(v),"mean abs gap to 1/12",(v-1/12).abs().mean().round(4).to_dict()); s=pd.Series(R[kinds[-1]]["e"]-r0["e"]).groupby(be).sum(); print("worst",s.nsmallest(5).round(1).to_dict(),"\nbest",s.nlargest(6).round(1).to_dict())
