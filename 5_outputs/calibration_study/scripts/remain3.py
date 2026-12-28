"""The sibling-size test, on real scores and on data simulated from the model (leave-one-out errors of siblings are linked even in a perfect model)."""
import numpy as np,pandas as pd; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; P=[]
for x in ("x_new_4","x_new_5"):
    q=np.load(S+x+".npz"); i=[str(c) for c in q["conf"]].index("share-ar:own"); l=q["LD"][i,1].astype(float); w=np.exp(-l-(-l).max(0)); w/=w.sum(0); P.append((w*q["PI"][i,1]).sum(0))
base=pd.DataFrame({c:q[c] for c in ("model","benchmark","rel","keep","bs")}); key=base.rel.astype(str)+"|"+base.benchmark
s=np.load(S+"selfsim.npz"); n=len(base); assert len(s["u"])%n==0; sims=s["u"].reshape(-1,n); z01=s["zero1"].reshape(-1,n)
def run(p,keep):
    d=base.assign(z=norm.ppf(np.clip(p,1/1600,1-1/1600)),key=key)[keep]; m=d.key.map(d.key.value_counts()); x=d[m>1]; g=(x.z**2).groupby(x.key); o=(g.transform("sum")-x.z**2)/(g.transform("size")-1); q=pd.qcut(o,4,labels=False)
    r=[np.sqrt((x.z[q==i]**2).mean()) for i in range(4)]; a=np.log(np.maximum(x.z.abs(),.05)); a=a-a.mean(); gg=a.groupby(x.key); k=gg.size(); c=((gg.sum()**2-(a**2).groupby(x.key).sum()).sum()/(k*(k-1)).sum())/a.var()
    rl=np.log(np.maximum(d.z.abs(),.05)); rl=rl-rl.mean(); gg=rl.groupby(d.rel); k=gg.size(); cr=((gg.sum()**2-(rl**2).groupby(d.rel).sum()).sum()/(k*(k-1)).sum())/rl.var()
    lone=d[m==1].z; return np.r_[r,c,cr,(lone**4).mean()/(lone**2).mean()**2,(d.z**4).mean()/(d.z**2).mean()**2]
lab=["sd, quiet siblings","2","3","sd, noisy siblings","link of error sizes, siblings","link, same release","kurtosis lone","kurtosis all"]
a=run(np.mean(P,0),base.keep.to_numpy()); b=np.array([run(u,~e) for u,e in zip(sims,z01)])
for l,x,y,e in zip(lab,a,b.mean(0),b.std(0)): print(f"{l:32s} real {x:.3f}   perfect model {y:.3f} (sd over datasets {e:.3f})")
