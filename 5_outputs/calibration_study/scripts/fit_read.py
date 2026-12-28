"""LOO and calibration of whole fits, each read with its own noise (no re-adaptation of sigma_b): fit_read.py [--npz out.npz] name=conf:file1,file2 ...
The first fit is the reference. Scores are matched by (model, benchmark). Variants' own gaps are re-integrated (noise_alts8)."""
import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; rng=np.random.default_rng(0)
def st(p): z=norm.ppf(np.clip(p,1/1600,1-1/1600)); a=np.abs(z); return dict(var=round(p.var(),4),sd=round((z**2).mean()**.5,3),c50=round((a<.6745).mean(),3),c90=round((a<1.645).mean(),3),c98=round((a<2.326).mean(),3))
F={}
for a in sys.argv[1:]:
    nm,r=a.split("=",1); c,fs=r.rsplit("@",1); T=[]
    for x in fs.split(","):
        z=np.load(S+x+".npz"); i=[str(q) for q in z["conf"]].index(c); l=z["LD"][i,1].astype(float); w=-l; w=w-w.max(0); w=np.exp(w); w=np.minimum(w,w.mean(0)*np.sqrt(len(w))); w/=w.sum(0)
        T.append((np.log((w*np.exp(l)).sum(0)),(w*z["PI"][i,1]).sum(0),1/(w**2).sum(0)/len(w)))
    key=pd.Series(z["rel"].astype(str))+"|"+z["benchmark"]; pos=pd.Series(z["pos"].astype(float)); d=pd.DataFrame(dict(model=z["model"],benchmark=z["benchmark"],rel=z["rel"],size=key.map(key.value_counts()).to_numpy(),mid=((pos>pos.groupby(key).transform("min"))&(pos<pos.groupby(key).transform("max"))).to_numpy(),keep=z["keep"],e=np.mean([q[0] for q in T],0),p=np.mean([q[1] for q in T],0)))
    d["chains"]=len(T); F[nm]=d[d.keep]; print(f"{nm:26s} chains {len(T)} LOO per chain",[round(float(q[0][z['keep']].sum())) for q in T],"| mean relative ESS of the reweighting",round(float(np.mean([q[2].mean() for q in T])),2))
ref=next(iter(F)); R=F[ref].set_index(["model","benchmark"])
for nm,d in F.items():
    e=d.set_index(["model","benchmark"]); j=R.join(e[["e","p"]],rsuffix="_x",how="inner"); x=j.e_x-j.e; g=j.groupby("rel").apply(lambda q:(q.e_x-q.e).sum()).to_numpy(); se=np.std([g[rng.integers(0,len(g),len(g))].sum() for _ in range(1000)])
    print(f"\n{nm}: LOO vs {ref} {x.sum():+.0f} +- {se:.0f}  (scores {len(j)}) | lone {x[j['size']==1].sum():+.0f}, 2-3 variants {x[j['size'].between(2,3)].sum():+.0f}, 4+ {x[j['size']>3].sum():+.0f}")
    for lab,m in (("all",j.e==j.e),("lone",j["size"]==1),("grouped",j["size"]>1),("between two levels",j.mid)): print(f"   {lab:20s} n {int(m.sum()):5d}",st(j.p_x[m].to_numpy()))
