"""Integrated LOO of each chain at 40 draws: where does the new chain 24 stand, and is chain 24 near the region of chain 31?"""
import sys,io,contextlib,itertools,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import numpy as np, xarray as xr
from pathlib import Path
from multiaxis_eci import integrated_pit as ip, ppc
T=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
with contextlib.redirect_stdout(io.StringIO()): data=ip._il().fit_context(T)["data"]
keep=~ppc.boundary_mask(data); g=ip.load(T,data,list(range(50))); ld=g.log_dens.reshape(50,-1,g.log_dens.shape[-1])[:,:,keep]
def el(x):
    w,_=ppc.loo_weights(x); return np.log((w*np.exp(x-x.max(0))).sum(0))+x.max(0)
E=np.stack([el(x) for x in ld]); tot=E.sum(1); o=np.delete(tot,24); fam=np.delete(E,24,0).mean(0); d=E[24]-fam
print(f"chain 24 {tot[24]:.0f} | others mean {o.mean():.0f} sd {o.std():.0f} range {o.min():.0f} {o.max():.0f} | difference {d.sum():+.0f} ± {d.std()*d.size**.5:.0f} | rank {1+(tot>tot[24]).sum()} of 50")
print("null: difference of an ordinary chain to the rest, sd",np.std([tot[c]-np.delete(tot,c).mean() for c in range(50) if c!=24]).round(0))
pool=lambda ix: el(ld[ix].reshape(-1,ld.shape[-1])); a,b=pool([c for c in range(50) if c!=24]),pool(list(range(50))); print("pooled LOO 49",a.sum().round(1),"50",b.sum().round(1),"difference",(b-a).sum().round(1),"±",((b-a).std()*a.size**.5).round(1))
PM=np.array(list(itertools.permutations(range(4)))); z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a,ref): c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return np.stack([c[...,q,range(4)] for q in PM],-2).mean(-1).max(-1)
Z=np.load(sys.argv[1]); com=[str(c) for c in Z["com"]]
with xr.open_dataset(T,group="posterior") as q:
    b=[str(x) for x in q["bench"].values]; A=q["A"].isel(draw=slice(0,None,5)).transpose("chain","draw","bench","latent").values[:,:,[b.index(c) for c in com]]
C={k:Z[k] for k in "ABCDE"}; C["R"]=A[31,:140].mean(0)
print("chain 24 by fifths, closeness to",{k:[float(near(x.mean(0),C[k]).round(2)) for x in np.array_split(A[24],5)] for k in C})
