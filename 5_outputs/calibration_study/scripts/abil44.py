"""Abilities and predicted scores: new K=4 fit against the published flagship (mode D) and its solution E."""
import json,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, pandas as pd
from scipy.optimize import linear_sum_assignment
N="5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"; O="5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
md={m["label"]:m["chains"] for m in json.load(open(O.replace("trace_mirt","mirt_modes_trace_mirt").replace(".nc",".json")))["modes"]}
def get(f,ch):
    with xr.open_dataset(f,group="posterior") as p:
        q=p.isel(chain=ch,draw=slice(0,None,10)); g=lambda v,*d:q[v].transpose("chain","draw",*d).values.astype(np.float32)
        A,T,D=g("A","bench","latent"),g("theta","model","latent"),g("D","bench")
        return A,T,D,g("ceiling_d","bench"),[str(x) for x in p["model"].values],[str(x) for x in p["bench"].values]
def frame(ref,A,T):   # every chain's axes put on the reference loadings
    for c in range(len(A)):
        r=np.corrcoef(ref.T,A[c].mean(0).T)[:4,4:]; u,v=linear_sum_assignment(-np.abs(r)); A[c]=A[c][:,:,v]; T[c]=T[c][:,:,v]
    return A,T
R={}
for k,(f,ch) in {"D":(O,md["D"][:12]),"E":(O,md["E"][:12]),"new":(N,list(range(10)))}.items():
    A,T,D,d,m,b=get(f,ch); A,T=frame(A[0].mean(0),A,T)
    mu=np.zeros((len(m),len(b)))
    n=0
    for c in range(len(A)):
        for s in range(0,A.shape[1],10):
            e=T[c,s]@A[c,s].T-D[c,s]; mu+=d[c,s]/(1+np.exp(-e)); n+=1
    mu/=n
    R[k]=(pd.DataFrame(T.mean((0,1)),index=m),pd.DataFrame(A.mean((0,1)),index=b),pd.DataFrame(mu,index=m,columns=b),pd.Series(T.std((0,1)).mean(1),index=m))
for x,y in (("new","D"),("new","E"),("E","D")):
    tx,ax,mx,_=R[x]; ty,ay,my,_=R[y]; M=tx.index.intersection(ty.index); B=ax.index.intersection(ay.index)
    r=np.corrcoef(ax.loc[B].values.T,ay.loc[B].values.T)[:4,4:]; u,v=linear_sum_assignment(-r)
    rt=[np.corrcoef(tx.loc[M].values[:,i],ty.loc[M].values[:,j])[0,1] for i,j in zip(u,v)]
    g=mx.loc[M,B].values-my.loc[M,B].values
    print(f"{x} vs {y}: {len(M)} models, {len(B)} benchmarks | loadings corr {r[u,v].round(2)} | abilities corr {np.round(rt,3)} | predicted scores: corr {np.corrcoef(mx.loc[M,B].values.ravel(),my.loc[M,B].values.ravel())[0,1]:.4f}, rms gap {np.sqrt((g**2).mean()):.3f}, mean gap {g.mean():+.4f}, 95% |gap| {np.quantile(abs(g),.95):.3f}")
# top 10 models by mean predicted score over common benchmarks
B=R["new"][1].index.intersection(R["D"][1].index)
top=pd.DataFrame({k:R[k][2][B].mean(1) for k in R}).dropna(); 
print(top.rank(ascending=False).sort_values("D").head(15).astype(int).to_string())
