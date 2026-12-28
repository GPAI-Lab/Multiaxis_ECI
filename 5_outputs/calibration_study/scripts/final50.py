"""50 chains: calibration on the sound chains, time by region, LOO of each region at equal draws. final50.py TRACE"""
import sys,itertools,io,contextlib,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import numpy as np, xarray as xr
from pathlib import Path
from multiaxis_eci import integrated_pit as ip, ppc
T=Path(sys.argv[1]); BAD=[24]
with contextlib.redirect_stdout(io.StringIO()): data=ip._il().fit_context(T)["data"]
keep=~ppc.boundary_mask(data); K=[c for c in range(50) if c not in BAD]; g=ip.load(T,data,K); S=g.log_dens.shape[0]//len(K)
ld=g.log_dens.reshape(len(K),S,-1)[:,:,keep]; bl=g.below.reshape(len(K),S,-1)[:,:,keep]
def pit(sel_ld,sel_bl):
    w,k=ppc.loo_weights(sel_ld); p=np.clip((w*sel_bl).sum(0),0,1); return p,k
cov=lambda p,q:((p>(1-q)/2)&(p<1-(1-q)/2)).mean()
def show(n,cs):
    ix=[K.index(c) for c in cs]; p,k=pit(ld[ix].reshape(-1,ld.shape[-1]),bl[ix].reshape(-1,ld.shape[-1]))
    print(f"PIT {n}: {len(cs)} chains x {S} draws, {p.size} scores | variance {p.var():.4f} (target 0.0833) mean {p.mean():.3f} | cover 50/90/98 % {100*cov(p,.5):.1f} {100*cov(p,.9):.1f} {100*cov(p,.98):.1f} | k>0.7 {(k>.7).sum()}"); return p
p=show("sound chains",K); show("without chain 31",[c for c in K if c!=31])
for i in range(0,50,10): show(f"batch {i}-{i+9}",[c for c in range(i,i+10) if c in K])
rng=np.random.default_rng(0); print("sd of the variance, scores resampled",np.std([p[rng.integers(0,p.size,p.size)].var() for _ in range(500)]).round(4))
# regions
PM=np.array(list(itertools.permutations(range(4)))); z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return np.stack([c[...,q,range(4)] for q in PM],-2).mean(-1).max(-1)
Z=np.load("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz"); com=[str(c) for c in Z["com"]]; C={k:Z[k] for k in "ABCDE"}
with xr.open_dataset(T,group="posterior") as q:
    b=[str(x) for x in q["bench"].values]; ix=[b.index(c) for c in com]; A=q["A"].isel(draw=slice(0,None,5)).transpose("chain","draw","bench","latent").values[:,:,ix]
C["R"]=A[31,:140].mean(0); lab=np.array(list(C))
# blocks of 20 saved draws (200 steps) so that one draw's noise does not decide
B=A.reshape(50,10,20,*A.shape[2:]).mean(2); M=np.stack([near(B,C[k]) for k in lab],-1); w=lab[M.argmax(-1)]
print("share of the blocks of 200 steps nearest to each, sound chains:",{str(k):round(float((w[K]==k).mean()),3) for k in lab}); print("chains with at least one such block:",{str(k):[c for c in K if (w[c]==k).any()] for k in lab if k not in "BE"})
half=[{str(k):round(float((w[K][:,s]==k).mean()),3) for k in lab} for s in (slice(0,5),slice(5,10))]; print("first half",half[0],"second half",half[1])
# LOO at equal draws: the first 28 draws (chain 31 is in its region) of every chain
n=28
def el(x):
    w,_=ppc.loo_weights(x); return np.log((w*np.exp(x-x.max(0))).sum(0))+x.max(0)
E={c:el(ld[K.index(c),:n]) for c in K}; tot={c:v.sum() for c,v in E.items()}; o=[tot[c] for c in K if c!=31]
fam=np.mean([E[c] for c in K if c!=31],0); d=E[31]-fam
print(f"LOO, first {n} draws: chain 31 {tot[31]:.0f}, others mean {np.mean(o):.0f} sd {np.std(o):.0f} range {min(o):.0f} {max(o):.0f}; difference {d.sum():+.0f} ± {d.std()*np.sqrt(d.size):.0f}; rank of 31 from the best {1+sum(x>tot[31] for x in o)} of {len(K)}")
