"""Where do the running chains start, and where do they go? Nearest old solution at each stage of the warm-up."""
import numpy as np, zarr, itertools, sys
z=np.load("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz"); com=[str(x) for x in z["com"]]; C={k:z[k] for k in "ABCDE"}
g=zarr.open_group("5_outputs/data20261215/mirt_lineageprior_lineagebm/live_draws.zarr",mode="r"); w=g["warmup_posterior"]; b=[str(x) for x in np.asarray(w["bench"])]; ix=[b.index(c) for c in com]
A=np.asarray(w["A"])[:,:,ix]; s=np.asarray(g["warmup_sample_stats"]["logp"]); ok=np.isfinite(A[...,0,0])&(A.std((-2,-1))>0)
PM=np.array(list(itertools.permutations(range(4)))); S=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a):
    c={k:np.einsum("bi,bj->ij",S(a),S(v))/len(a) for k,v in C.items()}; return {k:max(v[p,range(4)].mean() for p in PM) for k,v in c.items()}
for c in range(A.shape[0]):
    n=int(ok[c].sum()); out=[]
    for t in (0,5,15,30,60,100,150,200,300,500,800,1200,1600,1999):
        if t<n: q=near(A[c,t]); k=max(q,key=q.get); out.append(f"{t}:{k}{q[k]:.2f}(D{q['D']:.2f} E{q['E']:.2f})")
    print("chain",c+10,n,"it |"," ".join(out),"| logp",s[c,n-1].round(0))
