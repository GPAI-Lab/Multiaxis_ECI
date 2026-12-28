"""States on (TIC1,TIC2): clusters, dwell, transitions, R-hat within state, who moves."""
import numpy as np, pandas as pd, sys
from gmm import GaussianMixture
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
S=np.load(O+"tic.npy"); Z=np.load(O+"core.npz"); ok=np.array([c for c in range(50) if c!=24]); bench=Z["bench"]
Y=S[...,:2].reshape(-1,2)
for n in range(1,7):
    g=GaussianMixture(n,random_state=0,n_init=3).fit(Y); print(n,"BIC",round(g.bic(Y)))
g=GaussianMixture(3,random_state=0,n_init=3).fit(Y); print("means",g.means_.round(2).tolist(),"weights",g.weights_.round(3))
P=g.predict_proba(Y).reshape(49,1000,3)
# hysteresis labelling: a state changes only when another one has p>0.95
lab=np.zeros((49,1000),int)
for c in range(49):
    cur=P[c,0].argmax()
    for d in range(1000):
        if P[c,d].max()>.95: cur=P[c,d].argmax()
        lab[c,d]=cur
occ=np.array([[(lab[c]==s).mean() for s in range(3)] for c in range(49)]); print("occupancy pooled",occ.mean(0).round(3),"se (between chains)",(occ.std(0,ddof=1)/7).round(3))
T=np.zeros((3,3),int)
for c in range(49): np.add.at(T,(lab[c,:-1],lab[c,1:]),1)
print("transition counts between saved draws\n",T)
print("chains that never change state",(np.array([len(np.unique(l)) for l in lab])==1).sum(),"of 49; number of switches per chain",np.array([(np.diff(l)!=0).sum() for l in lab]).tolist())
print("mean dwell (iterations)",[round(2*(lab==s).sum()/max(1,T[s].sum()-T[s,s])) for s in range(3)])
A=Z["A"][ok]; old=["TriviaQA","OpenBookQA","ARC AI2","HellaSwag","WinoGrande","PIQA","GSM8K","LAMBADA","BoolQ","MMLU","InterCode-CTF","SimpleQA Verified","SimpleBench"]
bl=list(bench)
print("mean loadings by state, axes 1-4")
for b in [x for x in old if x in bl]:
    i=bl.index(b); print(f"{b:22s}"," | ".join(" ".join(f"{A[lab==s][:,i,k].mean():.2f}" for k in range(4)) for s in range(3)))
print("biggest standardized loading differences between states")
for a,b in ((0,1),(0,2),(1,2)):
    d=(A[lab==a].mean(0)-A[lab==b].mean(0))/A.reshape(-1,102,4).std(0); i=np.argsort(-np.abs(d).ravel())[:14]; print(a,b,[(bench[j//4][:18],j%4+1,round(float(d.ravel()[j]),1)) for j in i])
print("skew alpha by state",[Z["theta_skew_alpha"][ok][lab==s].mean(0).round(1).tolist() for s in range(3)], "sd",[Z["theta_skew_alpha"][ok][lab==s].std(0).round(1).tolist() for s in range(3)])
np.save(O+"lab.npy",lab)
# r-hat before / after centering each draw on its state mean
def rh(x):
    n=x.shape[1]//2; y=np.concatenate([x[:,:n],x[:,n:2*n]],0); W=y.var(1,ddof=1).mean(0); B=y.mean(1).var(0,ddof=1); return np.sqrt((W*(n-1)/n+B)/W)
def within(x,lb):
    y=x.astype(float).copy()
    for s in range(3): y[lb==s]-=y[lb==s].mean(0)
    return y
for nm,x in (("A",A),("D",Z["D"][ok]),("alpha",Z["theta_skew_alpha"][ok]),("drift",Z["lin_drift"][ok]),("spread",Z["lin_spread"][ok])):
    r0,r1=rh(x.astype(float)),rh(within(x,lab)); print(f"{nm:7s} rhat max {r0.max():.2f} -> {r1.max():.2f} after removing the state means; share>1.1 {(r0>1.1).mean():.2f} -> {(r1>1.1).mean():.2f}; share>1.05 {(r0>1.05).mean():.2f} -> {(r1>1.05).mean():.2f}")
r1=rh(within(A,lab)); i=np.argsort(-r1.ravel())[:12]; print("left in A:",[(bench[j//4][:20],j%4+1,round(float(r1.ravel()[j]),2)) for j in i])
th=np.load(O+"theta5.npy")[ok]; l5=lab[:,::5]
r0=rh(th.astype(float)); r1=rh(within(th,l5)); print("theta rhat share>1.1 per axis",(r0>1.1).mean(0).round(2),"->",(r1>1.1).mean(0).round(2),"max",r0.max(0).round(2),"->",r1.max(0).round(2))
import xarray as xr
m=xr.open_dataset("../traces_backup/flagship_20261215_50chains.nc",group="posterior")["model"].values.astype(str)
d=(np.array([th[l5==s].mean(0) for s in range(3)])); sd=th.reshape(-1,951,4).std(0)
np.savez(O+"theta_state.npz",d=d,sd=sd,r0=r0,r1=r1,m=m)
mx=r0.max(1); i=np.argsort(-mx)[:25]; print("models with the worst rhat:",[(m[j][:28],round(float(mx[j]),2)) for j in i])
