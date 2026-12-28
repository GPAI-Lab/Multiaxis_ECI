"""Do the 8 chains of the D/A test give the same abilities as the 49 ordinary ones? Gap between the 8 and the 49, against the gap of random groups of 8 ordinary chains. da_abil.py DATEST_DIR FLAGSHIP_TRACE"""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
from pathlib import Path
from scipy.optimize import linear_sum_assignment
D,TR=map(Path,sys.argv[1:3])
def get(f):
    with xr.open_dataset(f,group="posterior") as p:
        q=p[["A","theta"]].isel(draw=slice(0,None,10)); return (q["A"].transpose("chain","draw","bench","latent").values.astype("f4"),q["theta"].transpose("chain","draw","model","latent").values.astype("f4"),[str(x) for x in p["bench"].values],[str(x) for x in p["model"].values])
A,T,b,m=get(TR); fs=[next((D/f"start{k}").glob("5_outputs/*/*/trace_*.nc")) for k in range(4)]; N=[get(f) for f in fs]
assert all(x[2]==b and x[3]==m for x in N)
ok=[c for c in range(50) if c!=24]; A,T=np.concatenate([A[ok]]+[x[0] for x in N]),np.concatenate([T[ok]]+[x[1] for x in N]); nO=len(ok)
ref=A[ok.index(0)].mean(0)
for _ in range(2):
    for c in range(len(A)):
        u,v=linear_sum_assignment(-np.corrcoef(ref.T,A[c].mean(0).T)[:4,4:]); A[c]=A[c][:,:,v]; T[c]=T[c][:,:,v]
    ref=A[:nO].mean((0,1))
sd=T[:nO].std((0,1)); cm=T.mean(1)                  # chain means of the abilities
def gap(i,j): g=np.abs(cm[i].mean(0)-cm[j].mean(0))/sd; return np.r_[np.median(g,0),np.quantile(g,.95,axis=0)]
O=np.arange(nO); new=np.arange(nO,nO+8); obs=gap(new,O); rng=np.random.default_rng(0)
R=np.array([(lambda s: gap(s,np.setdiff1d(O,s)))(rng.choice(O,8,False)) for _ in range(1000)])
print("gap in posterior sd, axes 1-4 median then 95th percentile"); print(" 8 D/A chains against 49:",obs.round(2)); print(" random 8 against the 41 others, median:",np.median(R,0).round(2)); print(" share of random groups with a gap at least as large:",(R>=obs).mean(0).round(2))
for n,s in (("D-started",new[:4]),("A-started",new[4:])): print(n,gap(s,O).round(2))
R4=np.array([(lambda s: gap(s,np.setdiff1d(O,s)))(rng.choice(O,4,False)) for _ in range(1000)]); print(" random 4, median",np.median(R4,0).round(2),"95th percentile",np.quantile(R4,.95,axis=0).round(2))
print("loadings corr by axis, 8 vs 49:",[round(float(np.corrcoef(A[new].mean((0,1))[:,q],A[:nO].mean((0,1))[:,q])[0,1]),3) for q in range(4)],"abilities:",[round(float(np.corrcoef(cm[new].mean(0)[:,q],cm[:nO].mean(0)[:,q])[0,1]),4) for q in range(4)])
import arviz as az
def rh(X): return np.array([[az.rhat(X[:,:,i,q]) for q in range(4)] for i in range(0,X.shape[2],3)])
r1,r2=rh(T[:nO]),rh(T); print("r-hat>1.1 by axis, 49 chains",(r1>1.1).mean(0).round(2),"max",r1.max().round(2),"| with the 8",(r2>1.1).mean(0).round(2),"max",r2.max().round(2))
