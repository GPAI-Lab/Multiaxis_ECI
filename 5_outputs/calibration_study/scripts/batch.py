"""Every chain of the merged flagship: closeness to the 2 Dec solutions, moves inside the chain, log-likelihood."""
import sys,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
T=sys.argv[1]; Z=np.load("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz"); com=[str(c) for c in Z["com"]]; C={k:Z[k] for k in "ABCDE"}; PM=np.array(list(itertools.permutations(range(4))))
z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return np.stack([c[...,p,range(4)] for p in PM],-2).mean(-1).max(-1)
with xr.open_dataset(T,group="posterior") as p:
    b=[str(x) for x in p["bench"].values]; ix=[b.index(c) for c in com]; n=p.sizes["draw"]
    A=p["A"].isel(draw=slice(0,None,max(1,n//200)),bench=ix).transpose("chain","draw","bench","latent").values
    ns={v:p[v].isel(draw=slice(0,None,5)).values for v in ("noise_rho","noise_kappa","noise_tau") if v in p}
with xr.open_dataset(T,group="log_likelihood") as l: LL=np.stack([l["obs"].isel(chain=c).values[::5].astype(float).sum(-1) for c in range(l.sizes["chain"])])
with xr.open_dataset(T,group="sample_stats") as s: dv=s["diverging"].values.sum(-1)
print("chain | closeness of the chain mean to A..E | share of draws nearest | first half, second half nearest | loglik | div")
lab=np.array(list("ABCDE"))
for c in range(len(A)):
    m=[near(A[c].mean(0),C[k]) for k in lab]; S=np.stack([near(A[c],C[k]) for k in lab],-1); w=lab[S.argmax(-1)]; h=len(w)//2
    q=lambda a:lab[np.argmax([near(a.mean(0),C[k]) for k in lab])]
    print(f"{c:2d} |"," ".join(f"{k}{v:.2f}" for k,v in zip(lab,m)),"|",{str(k):round(float((w==k).mean()),2) for k in lab if (w==k).any()},"|",q(A[c][:h]),q(A[c][h:]),f"| {LL[c].mean():.0f} sd {LL[c].std():.0f} | {int(dv[c])}")
for v,x in ns.items(): print(v,"by chain",x.mean(1).round(2))
