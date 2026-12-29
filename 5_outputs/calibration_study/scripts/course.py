"""Path of the running chains between solutions, by blocks of 200 steps, and time spent near each in the finished ones. course.py LIVE_ZARR TRACE"""
import sys,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
L,TR=sys.argv[1:3]; PM=np.array(list(itertools.permutations(range(4)))); z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return np.stack([c[...,q,range(4)] for q in PM],-2).mean(-1).max(-1)
Z=np.load("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz"); com=[str(c) for c in Z["com"]]; C={k:Z[k] for k in "ABCDE"}
T=xr.open_dataset(TR,group="posterior"); b=[str(x) for x in T["bench"].values]; ix=[b.index(c) for c in com]
X=T["A"].isel(draw=slice(0,None,5)).transpose("chain","draw","bench","latent").values[:,:,ix]; C["R"]=X[31,:140].mean(0); lab=np.array(list(C))
lett=lambda x: (lambda m: lab[np.argmax(m)]+f"{max(m):.2f}")([near(x.mean(0),C[k]) for k in lab])
print("finished chains with at least one block of 100 saved draws (200 steps) not nearest to B or E:")
for c in range(len(X)):
    q=[lett(X[c,i:i+20]) for i in range(0,200,20)]
    if c!=24 and any(s[0] not in "BE" for s in q): print(" ",c," ".join(q))
P=xr.open_zarr(L+"/posterior",consolidated=False); W=xr.open_zarr(L+"/warmup_posterior",consolidated=False); lp=xr.open_zarr(L+"/sample_stats",consolidated=False)["logp"].values
print("running chains: warm-up || kept")
for c in range(10):
    n=int((np.isfinite(lp[c])&(lp[c]!=0)).sum())//200*200
    f=lambda g,n:[lett(np.asarray(g["A"].isel(chain=c,draw=slice(i,i+200,10)).values)[:,ix]) for i in range(0,n,200)]
    print(" ",40+c," ".join(f(W,2000)[2:]),"||"," ".join(f(P,n)))
k=["A","B","C","D","E","R"]; print("closeness between solutions:"); [print(" ",a," ".join(f"{h}{near(C[a],C[h]):.2f}" for h in k)) for a in k]
