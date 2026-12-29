"""D/A test: where do 8 chains started in solutions D and A of the 2 December flagship go under the adopted noise?
read_da.py DATEST_DIR FLAGSHIP_TRACE (blocks of 200 steps; nearest of A-E of 2 Dec and R, the region of chain 31)"""
import sys,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, h5py
from pathlib import Path
D,TR=map(Path,sys.argv[1:3]); PM=np.array(list(itertools.permutations(range(4)))); z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return np.stack([c[...,q,range(4)] for q in PM],-2).mean(-1).max(-1)
Z=np.load("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz"); com=[str(c) for c in Z["com"]]; C={k:Z[k] for k in "ABCDE"}
T=xr.open_dataset(TR,group="posterior"); b=[str(x) for x in T["bench"].values]; ix=[b.index(c) for c in com]
C["R"]=T["A"].isel(chain=31,draw=slice(0,700,5)).transpose("draw","bench","latent").values[:,ix].mean(0); lab=np.array(list(C))
def lett(x): m=np.array([near(x,C[k]) for k in lab]); return lab[m.argmax()]+f"{m.max():.2f}"
fl=xr.open_dataset(TR,group="sample_stats"); lpn=[v for v in fl if v in("lp","logp")][0]; L=fl[lpn].values; ok=[c for c in range(50) if c!=24]
print(f"flagship log posterior, chain means: {L[ok].mean(1).mean():.1f} sd {L[ok].mean(1).std():.1f} range {L[ok].mean(1).min():.1f} {L[ok].mean(1).max():.1f}")
S0=xr.open_dataset(D/"starts_DA_fit.nc",group="posterior")   # no benchmark names in it: same order as the fits
name=["D (4)","D (13)","A (1)","A (28)"]
for k in range(4):
    f=next((D/f"start{k}").glob("5_outputs/*/*/trace_*.nc"))
    with h5py.File(f) as h: gr=list(h)
    P=xr.open_dataset(f,group="posterior"); st=xr.open_dataset(f,group="sample_stats"); bb=[str(x) for x in P["bench"].values]; jx=[bb.index(c) for c in com]
    s=S0["A"].isel(chain=k,draw=0).transpose("bench","latent").values[jx]
    print(f"\nstart {k}: {name[k]}; starting draw nearest to {lett(s)} | groups {gr if k==0 else ''}")
    W=xr.open_dataset(f,group="warmup_posterior") if "warmup_posterior" in gr else None
    A=P["A"].transpose("chain","draw","bench","latent").values[:,:,jx]; n=A.shape[1]
    for c in range(A.shape[0]):
        q=[lett(A[c,i:i+100].mean(0)) for i in range(0,n,100)]
        w=[] if W is None else [lett(W["A"].isel(chain=c,draw=slice(i,i+100)).transpose("draw","bench","latent").values[:,jx].mean(0)) for i in range(0,W.sizes["draw"],100)]
        lp=st[lpn].values[c]; dv=int(st["diverging"].values[c].sum()) if "diverging" in st else -1
        ss=st["step_size"].values[c].mean() if "step_size" in st else np.nan
        print(f"  chain {c}: warm-up {' '.join(w)} || kept {' '.join(q)} | logp {lp.mean():.1f} | div {dv} | step {ss:.4f}")
