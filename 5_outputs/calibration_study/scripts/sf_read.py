import sys,numpy as np,pandas as pd,arviz as az,warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
def load(fs):
    q=[np.load(S+f+".npz",allow_pickle=True) for f in fs]; n=int(q[0]["n"]); return q[0],np.concatenate([x["LD"] for x in q],1).astype(float),np.concatenate([np.unpackbits(x["below"],axis=-1,count=n).astype(bool) for x in q],1)
def psis(L): lw,k=az.psislw(-L.T); return np.logaddexp.reduce(lw+L.T,axis=-1),lw,np.asarray(k)
rng=np.random.default_rng(0)
for nm,fs in [a.split("=") for a in sys.argv[1:]]:
    z,LD,BE=load(fs.split(",")); fo=[str(x) for x in z["forms"]]; k=z["keep"]; R=pd.factorize(z["rel"])[0]; key=pd.Series(z["rel"].astype(str))+"|"+pd.Series(z["benchmark"].astype(str)); size=key.map(key.value_counts()).to_numpy(); pos=pd.Series(z["pos"].astype(float)); lo,hi=pos.groupby(key).transform("min"),pos.groupby(key).transform("max")
    mid=((pos>lo)&(pos<hi)).to_numpy(); g=(size>1)&k; W=[np.bincount(rng.integers(0,R.max()+1,R.max()+1),minlength=R.max()+1)[R] for _ in range(400)]; se=lambda x:np.std([(w*x).sum() for w in W])
    E,P,KK={},{},{}
    for i,f in enumerate(fo): e,lw,kk=psis(LD[i]); E[f]=np.where(k,e,0); P[f]=(np.exp(lw).T*BE[i]).sum(0); KK[f]=(kk>.7).sum()
    best={a:max([f for f in fo if f.startswith(a+":")],key=lambda f:E[f].sum()) for a in ("flat","ar","ar3","near")}
    print(f"\n=== {nm}: {k.sum()} scores, {g.sum()} grouped, {(mid&k).sum()} between two efforts, draws {LD.shape[1]}"); print("  total vs none:",{f:round(E[f].sum()-E['none:0.0'].sum()) for f in fo[1:]})
    st=lambda p,m:(lambda q,zz:f"{q.var():.4f} sd {np.sqrt((zz**2).mean()):.2f} c50 {(np.abs(zz)<.6745).mean():.3f} c90 {(np.abs(zz)<1.645).mean():.3f}")(p[m],norm.ppf(np.clip(p[m],1/1600,1-1/1600)))
    for a in ("none",)+tuple(best):
        f=best.get(a,"none:0.0"); x=E[f]-E["none:0.0"]; v=E[f]-E[best["flat"]]
        print(f"  {f:9s} vs none {x.sum():6.0f} +-{se(x):3.0f} (lone {x[~g].sum():4.0f}, pairs {x[g&(size<4)].sum():4.0f}, 4+ {x[g&(size>3)].sum():4.0f}) | vs flat {v.sum():5.0f} +-{se(v):3.0f} | k>.7 {KK[f]}"); print("      PIT all",st(P[f],k),"| lone",st(P[f],k&~g),"\n          between",st(P[f],k&mid),"| other grouped",st(P[f],g&~mid))
