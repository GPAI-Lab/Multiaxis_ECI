"""Chain 31: what is the place it stayed in, and does any other chain visit it? region31.py TRACE"""
import sys,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
T=sys.argv[1]; PM=np.array(list(itertools.permutations(range(4)))); ODD,DROP=31,[24]
z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def cc(a,ref): return np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]
def align(a,ref):
    c=cc(a,ref); P=PM[np.stack([c[...,q,range(4)] for q in PM],-2).sum(-1).argmax(-1)]; return P,np.take_along_axis(a,P[...,None,:],-1)
with xr.open_dataset(T,group="posterior") as p:
    st=5; A=p["A"].isel(draw=slice(0,None,st)).transpose("chain","draw","bench","latent").values.astype(float); TH=p["theta"].isel(draw=slice(0,None,st)).transpose("chain","draw","model","latent").values.astype(float); b=np.array([str(x) for x in p["bench"].values])
with xr.open_dataset(T,group="log_likelihood") as l: LL=l["obs"].isel(chain=ODD).values[::st].astype(float).sum(-1)
with xr.open_dataset(T,group="sample_stats") as s: LP=s["lp"].values.astype(float) if "lp" in s else s["logp"].values.astype(float)
K=[c for c in range(len(A)) if c not in DROP+[ODD]]; ref=A[0].mean(0)
for _ in range(3): P,Aa=align(A,ref); ref=Aa[K].mean((0,1))
Tt=np.take_along_axis(TH,P[:,:,None,:],-1); E=ref; sdA=Aa[K].std((0,1)); sdT=Tt[K].std((0,1))
near=lambda a,r:np.stack([cc(a,r)[...,q,range(4)] for q in PM],-2).mean(-1).max(-1)
n=A.shape[1]; print("chain 31, blocks of 20 saved draws: closeness to the family's mean",near(np.stack([A[ODD][i:i+20].mean(0) for i in range(0,n,20)]),E).round(2))
early=slice(0,int(.7*n)); P0,_=align(A[ODD][early].mean(0),E); X=np.take_along_axis(A[ODD][early],np.broadcast_to(P0,(early.stop,1,4)),-1); R=X.mean(0); TR=np.take_along_axis(TH[ODD][early],np.broadcast_to(P0,(early.stop,1,4)),-1).mean(0)
print("per-axis corr with the family",[round(float(np.corrcoef(R[:,i],E[:,i])[0,1]),2) for i in range(4)])
print("abilities: gap in posterior sd, median and 95% by axis",np.median(np.abs(TR-Tt[K].mean((0,1)))/sdT,0).round(2),np.quantile(np.abs(TR-Tt[K].mean((0,1)))/sdT,.95,0).round(2),"rank corr",[round(float(np.corrcoef(TR[:,i].argsort().argsort(),Tt[K].mean((0,1))[:,i].argsort().argsort())[0,1]),3) for i in range(4)])
for i in range(4):
    g=((R-E)/sdA)[:,i]; o=np.abs(R-E)[:,i].argsort()[::-1][:9]; print(f"axis {i+1} largest changes (family -> chain 31):",", ".join(f"{b[j][:22]} {E[j,i]:.1f}->{R[j,i]:.1f}" for j in o))
# every draw on the line from the family (0) to the place (1), and is it really near that place?
D=R-E; pos=((Aa-E)*D).sum((-1,-2))/(D*D).sum(); cl=np.stack([near(A[c],R)-near(A[c],E) for c in range(len(A))])
print("other chains with draws closer to the place than to the family:",{c:int((cl[c]>0).sum()) for c in K if (cl[c]>0).any()},"of",n,"each; position > 0.5:",{c:int((pos[c]>.5).sum()) for c in K if (pos[c]>.5).any()})
print("chain 31 draws closer to the place, by tenth",[int((cl[ODD][i:i+n//10]>0).sum()) for i in range(0,n,n//10)])
h=int(.7*LP.shape[1]); q=LP[K]; print("log posterior: chain 31 early",LP[ODD][:h].mean().round(1),"late",LP[ODD][int(.85*LP.shape[1]):].mean().round(1),"| family chain means",q.mean(1).mean().round(1),"sd",q.mean(1).std().round(1),"max",q.mean(1).max().round(1)); print("log-lik chain 31 early",LL[:int(.7*n)].mean().round(1),"late",LL[int(.85*n):].mean().round(1))
