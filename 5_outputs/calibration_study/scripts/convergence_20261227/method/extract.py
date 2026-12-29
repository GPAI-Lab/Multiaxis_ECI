"""Aligned (permutation only, per draw) A, D, hyperparameters, and thinned theta -> npz."""
import numpy as np, xarray as xr, itertools, time
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
T="../traces_backup/flagship_20261215_50chains.nc"
t0=time.time()
p=xr.open_dataset(T,group="posterior")
A=p["A"].transpose("chain","draw","bench","latent").values
PM=np.array(list(itertools.permutations(range(4))))
def z(a): 
    a=np.sqrt(a); return (a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
Z=z(A); ref=Z[0,-200:].mean(0); ok=[c for c in range(50) if c!=24]
for it in range(6):
    R=(ref-ref.mean(0))/ref.std(0)
    C=np.einsum("cdbi,bj->cdij",Z,R)/A.shape[2]
    s=np.stack([C[:,:,q,range(4)].sum(-1) for q in PM],-1)
    best=s.argmax(-1); perm=PM[best]                       # perm[c,d,j]= raw axis for ref axis j
    Za=np.take_along_axis(Z,perm[:,:,None,:],3); new=Za[ok].mean((0,1)); d=np.abs(new-ref).max(); ref=new
    print(it,round(float(d),4),round(time.time()-t0))
srt=np.sort(s,-1); gap=srt[...,-1]-srt[...,-2]
print("chains whose raw order changes within the kept draws:",[c for c in ok if len(np.unique(best[c]))>1])
print("score of best perm (mean corr) quantiles",np.quantile(srt[ok][...,-1]/4,[0,.01,.05,.5]).round(3),"gap to second",np.quantile(gap[ok]/4,[0,.01,.05,.5]).round(3))
Aa=np.take_along_axis(A,perm[:,:,None,:],3)
out=dict(A=Aa,perm=perm.astype(np.int8),D=p["D"].values,sigma_b=p["sigma_b"].values,gap=p["ceiling_gap"].values)
for v in ["tau_A_normal","tau_CD","lin_offset_sd","noise_kappa","noise_rho","noise_tau","sigma_b_mu","sigma_b_tau","effort_token_slope","effort_m"]: out[v]=p[v].values
for v in ["lin_drift","lin_spread","theta_skew_alpha","variant_base_mu","effort_dir"]:
    x=p[v].values; out[v]=np.take_along_axis(x,perm,2)
np.savez(O+"core.npz",**out,bench=np.array([str(b) for b in p["bench"].values]))
print("core",round(time.time()-t0))
th=p["theta"].isel(draw=slice(0,None,5)).transpose("chain","draw","model","latent").values
th=np.take_along_axis(th,perm[:,::5][:,:,None,:],3)
np.save(O+"theta5.npy",th.astype(np.float32)); print("theta",th.shape,round(time.time()-t0))
