"""Aligned draws of the 49 sound chains -> npy (axes permuted draw by draw onto mirt_loadings.csv). ~1 min."""
import os; os.environ["OMP_NUM_THREADS"]="2"
import itertools, time, numpy as np, pandas as pd, xarray as xr
R="../"
T=R+"traces_backup/flagship_20261215_50chains.nc"; O=R+"Multiaxis_ECI/5_outputs/data20261215/mirt_lineageprior_lineagebm/"
W="/private/tmp/claude-502/s/636559343959/scratchpad/conv_aggregate/"
K=[c for c in range(50) if c!=24]; t=time.time()
p=xr.open_dataset(T,group="posterior"); b=[str(x) for x in p["bench"].values]; m=[str(x) for x in p["model"].values]
ref=pd.read_csv(O+"mirt_loadings.csv").pivot(index="benchmark",columns="axis",values="loading_median").loc[b].values
A=p["A"].isel(chain=K).transpose("chain","draw","bench","latent").values.astype(np.float32)
z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
c=np.einsum("bi,cdbj->cdij",z(ref),z(A))/len(b)
P=np.array(list(itertools.permutations(range(4)))); s=np.stack([c[...,range(4),q].sum(-1) for q in P],-1); perm=P[s.argmax(-1)]
srt=np.sort(s,-1); print("margin best vs 2nd permutation: 1% quantile",np.quantile(srt[...,-1]-srt[...,-2],[.001,.01,.1]).round(3))
modal=np.array([P[np.bincount(s[i].argmax(-1),minlength=24).argmax()] for i in range(len(K))]); d=(perm!=modal[:,None]).any(-1)
print("draws whose permutation differs from the chain's usual one",d.sum(1).tolist())
A=np.take_along_axis(A,perm[:,:,None,:],-1); np.save(W+"A.npy",A); np.save(W+"perm.npy",perm); print("A",time.time()-t)
for v in ("D","sigma_b","phi_b","ceiling_d"): np.save(W+v+".npy",p[v].isel(chain=K).values.astype(np.float32))
g={v:p[v].isel(chain=K).values.astype(np.float32) for v in ("noise_rho","noise_kappa","noise_tau","sigma_b_mu","sigma_b_tau","tau_CD","lin_offset_sd","effort_token_slope")}
g["tau_A"]=p["tau_A"].isel(chain=K).values.astype(np.float32); np.savez(W+"glob.npz",**g)
th=np.lib.format.open_memmap(W+"theta.npy",mode="w+",dtype=np.float32,shape=(49,1000,len(m),4))
v=p["theta"]; print(v.dims)
for i in range(0,49,7):
    x=v.isel(chain=K[i:i+7]).transpose("chain","draw","model","latent").values; th[i:i+7]=np.take_along_axis(x,perm[i:i+7,:,None,:],-1)
th.flush(); print("theta",time.time()-t)
s=xr.open_dataset(T,group="sample_stats"); np.savez(W+"stats.npz",**{v:s[v].isel(chain=K).values for v in ("logp","n_steps","depth","step_size","mean_tree_accept","diverging","maxdepth_reached")})
np.savez(W+"names.npz",bench=b,model=m,chains=K,ref=ref); print("done",time.time()-t)
