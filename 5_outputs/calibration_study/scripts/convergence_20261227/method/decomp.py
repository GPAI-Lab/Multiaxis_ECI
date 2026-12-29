"""Share of the between-chain disagreement of loadings and abilities carried by: block state, a common linear mix of the axes, the rest. And who is affected."""
import numpy as np, pandas as pd, pickle
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
Z=np.load(O+"core.npz"); ok=np.array([c for c in range(50) if c!=24]); bench=list(Z["bench"]); A=Z["A"][ok].astype(float); lab=np.load(O+"lab.npy"); th=np.load(O+"theta5.npy")[ok].astype(float); l5=lab[:,::5]
D=pickle.load(open(O+"data.pkl","rb")); L=D["lin"]
def rh(x):
    n=x.shape[1]//2; y=np.concatenate([x[:,:n],x[:,n:2*n]],0); W=y.var(1,ddof=1).mean(0); B=y.mean(1).var(0,ddof=1); return np.sqrt((W*(n-1)/n+B)/W)
def excess(x): # between-chain variance of chain means beyond... in units of pooled variance, summed over parameters
    v=x.var((0,1)); return (x.mean(1).var(0,ddof=1)/v)
def rmstate(x,lb):
    y=x.copy(); 
    for s in range(3): y[lb==s]-=x[lb==s].mean(0)
    return y
def mix(x,ref):   # per draw least squares x ~ ref T, x: c,d,rows,4 ; returns fitted part
    G=np.linalg.pinv(ref); T=np.einsum("ir,cdrk->cdik",G,x); return T,np.einsum("ri,cdik->cdrk",ref,T)
for nm,x,lb in (("loadings",A,lab),("abilities",th,l5)):
    m=x.mean((0,1)); sd=x.std((0,1)); v0=(x.mean(1).var(0,ddof=1)/sd**2)
    r=rmstate(x,lb); v1=(r.mean(1).var(0,ddof=1)/sd**2)
    w=1/np.sqrt((sd**2).mean(1)); ref=m*w[:,None]; T,f=mix((r+m)*w[None,None,:,None],ref); q=(r+m)*w[None,None,:,None]-f; v2=(q.mean(1).var(0,ddof=1)/(sd*w[:,None])**2)
    print(f"{nm}: between-chain variance of chain means (sum over entries, 100 = all): state {100*(1-v1.sum()/v0.sum()):.0f}, common axis mix {100*(v1.sum()-v2.sum())/v0.sum():.0f}, rest {100*v2.sum()/v0.sum():.0f}"); print("  r-hat of the 16 mix coefficients after removing the state",rh(T).round(2).tolist())
    print("  max r-hat: raw",rh(x).max().round(2),"state removed",rh(r).max().round(2),"state+mix removed",rh(q).max().round(2),"| share>1.05",[(rh(k)>1.05).mean().round(2) for k in (x,r,q)])
r0=rh(th); models=D["ml"].sort_values("model_idx")["model"].to_numpy(); date=np.full(951,np.datetime64("NaT"),dtype="datetime64[ns]"); date[L["row_idx"]]=L["node_date"][L["node_idx"]]; yr=pd.DatetimeIndex(date)
for nmp,sel in (("released before 2024",yr<pd.Timestamp("2024-01-01")),("2024",(yr>=pd.Timestamp("2024-01-01"))&(yr<pd.Timestamp("2025-01-01"))),("2025",(yr>=pd.Timestamp("2025-01-01"))&(yr<pd.Timestamp("2026-01-01"))),("2026",yr>=pd.Timestamp("2026-01-01")),("no lineage date",yr.isna())):
    sel=np.asarray(sel); print(f"{nmp:22s} n {sel.sum():4d} share of abilities with r-hat>1.1 per axis",(r0[sel]>1.1).mean(0).round(2),"median",np.median(r0[sel],0).round(3),"max",r0[sel].max(0).round(2))
bi,mi=D["bi"],D["mi"]; core=[bench.index(b) for b in ("HellaSwag","WinoGrande","PIQA","OpenBookQA","ARC AI2","TriviaQA","GSM8K")]
k=np.bincount(mi[np.isin(bi,core)],minlength=951); print("models scored on the seven block benchmarks",(k>0).sum(),"; released 2025 or later among them",int((np.asarray(yr>=pd.Timestamp("2025-01-01"))&(k>0)).sum())); print("scores on block:",np.isin(bi,core).sum(),"of",len(bi)); 
x0=np.asarray(k>0); print("share r-hat>1.1: models on the block",(r0[x0]>1.1).mean(0).round(2),"others",(r0[~x0]>1.1).mean(0).round(2))
print("shift between states 1 and 2 in posterior sd, median |.| : block models",np.median(np.abs(th[l5==1].mean(0)-th[l5==2].mean(0))/th.std((0,1)),0).round(2) if False else (np.median((np.abs(th[l5==1].mean(0)-th[l5==2].mean(0))/th.std((0,1)))[x0],0).round(2)),"others",np.median((np.abs(th[l5==1].mean(0)-th[l5==2].mean(0))/th.std((0,1)))[~x0],0).round(2))
