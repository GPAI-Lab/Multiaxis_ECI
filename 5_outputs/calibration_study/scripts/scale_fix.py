import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
from scipy.optimize import minimize
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"; C=pd.read_pickle(S+"/resid_cov2.pkl"); eps=1/1600; rng=np.random.default_rng(0)
C["avg"]=np.where(C.N>0,np.where(C.steps,"averaged","k/N"),"continuous"); ORD={"minimal":0,"low":1,"medium":2,"high":3,"xhigh":4,"max":5}; C["rank"]=C.effort.map(ORD)
g=C.groupby(["rel","benchmark"])["rank"]; lo,hi=g.transform("min"),g.transform("max"); C["pos"]=np.where(C["size"]==1,"alone",np.where(C["rank"].isna(),"grouped, no effort level",np.where((C["rank"]>lo)&(C["rank"]<hi),"between two efforts",np.where(lo==hi,"grouped, no effort level","end of the range"))))
def get(n):
    d=C.copy()
    if n=="int_k4_0": q=np.load(f"{S}/{n}.npz",allow_pickle=True); d=d.merge(pd.DataFrame(dict(model=q["model"],benchmark=q["benchmark"],p4=q["pint"],k4=q["keep"])),on=["model","benchmark"]); d=d[d.k4&np.isfinite(d.p4)]; d["pit"]=d.p4
    elif n!="new": d["pit"]=d["pit_"+n]
    d=d[d.keep].copy(); d["z"]=norm.ppf(d.pit.clip(eps,1-eps)); return d
def ci(d,m):
    x=d[m]; g=pd.factorize(x.rel)[0]; v=np.bincount(g,x.z**2); n=np.bincount(g); b=[(lambda i:np.sqrt(v[i].sum()/n[i].sum()))(rng.integers(0,len(n),len(n))) for _ in range(300)]; return f"{len(x):5d}  {np.sqrt((x.z**2).mean()):.2f} [{np.quantile(b,.05):.2f} {np.quantile(b,.95):.2f}] var {x.pit.var():.4f} core {(x.z.abs()<.6745).mean():.3f}"
for n in ("new","base_g","cens","int_k4_0"):
    d=get(n); print(f"\n== {n}")
    for p in ("alone","end of the range","between two efforts","grouped, no effort level"): print(f"  {p:26s}",ci(d,d.pos==p))
    for a in ("averaged","k/N"):
        for l,m in (("binomial >50%",d.bin_share>.5),("binomial <50%",d.bin_share<=.5)): print(f"  {a:9s} {l:15s} alone only",ci(d,(d.avg==a)&m&(d.pos=="alone")))
    X=np.c_[np.ones(len(d)),(d.pos=="between two efforts"),(d.pos=="end of the range"),(d.avg=="averaged")*d.bin_share,(d.avg=="k/N")*d.bin_share,(d.rel.map(d.groupby("rel").size())<=6)].astype(float)
    f=lambda b:(X@b+.5*(d.z.to_numpy()*np.exp(-X@b))**2).sum(); o=minimize(f,np.zeros(X.shape[1])); R=pd.factorize(d.rel)[0]; B=[]
    for _ in range(100): w=np.bincount(rng.integers(0,R.max()+1,R.max()+1),minlength=R.max()+1)[R]; B.append(minimize(lambda b:(w*(X@b+.5*(d.z.to_numpy()*np.exp(-X@b))**2)).sum(),o.x).x)
    q=np.quantile(B,[.05,.95],axis=0); print("  joint sd factors:",{k:f"{np.exp(v):.2f} [{np.exp(a):.2f} {np.exp(b):.2f}]" for k,v,a,b in zip(("base","between","ends","averaged x binomial","k/N x binomial","release <=6 scores"),o.x,*q)})
    st=lambda z:f"var {norm.cdf(z).var():.4f} core50 {(np.abs(z)<.6745).mean():.3f} cov90 {(np.abs(z)<1.645).mean():.3f} beyond98 {(np.abs(z)>2.326).mean()*100:.1f}%"
    z=d.z.to_numpy(); r=lambda i:np.exp(X[:,i]@o.x[i]); print("  now          ",st(z)); print("  + effort     ",st(z/r([1,2]))); print("  + runs       ",st(z/r([3,4]))); z1=z/r([1,2,3,4,5]); print("  + both + few ",st(z1))
    G=pd.factorize(d.rel)[0]; H=pd.factorize(d.rel+d.benchmark)[0]; t=lambda a:np.bincount(G,a)[G]-np.bincount(H,a)[H]; s=np.sqrt((t(z1**2)+16*np.mean(z1**2))/(t(np.ones(len(z)))+16)); print("  + release scale",st(z1/s))
d=get("new"); print("\nextremes below 1%:"); x=d[d.z<-2.326]; print(x.groupby("benchmark").size().nlargest(8).to_dict()); print(x.groupby("rel").size().nlargest(10).to_dict()); print(x.nsmallest(14,"z")[["model","benchmark","y","mu","z","source"]].to_string())
