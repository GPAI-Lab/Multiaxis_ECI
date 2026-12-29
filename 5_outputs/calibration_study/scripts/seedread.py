import numpy as np, zarr, itertools, sys, glob
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; z=np.load(S+"centroids.npz"); com=[str(x) for x in z["com"]]; C={k:z[k] for k in "ABCDE"}; PM=np.array(list(itertools.permutations(range(4))))
sc=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def near(a): return {k:round(float(max(np.einsum("bi,bj->ij",sc(a),sc(v))[p,range(4)].mean()/len(a) for p in PM)),2) for k,v in C.items()}
for d in sys.argv[1:]:
    g=zarr.open_group(glob.glob(d+"/5_outputs/*/*/live_draws.zarr")[0],mode="r"); w=g["warmup_posterior"]; b=[str(x) for x in np.asarray(w["bench"])]; ix=[b.index(c) for c in com]; A=np.asarray(w["A"])[:,:,ix]; s=np.asarray(g["warmup_sample_stats"]["logp"]); st=np.asarray(g["warmup_sample_stats"]["n_steps"]); dv=np.asarray(g["warmup_sample_stats"]["diverging"])
    for c in range(A.shape[0]):
        n=int((np.isfinite(A[c,:,0,0])&(A[c].std((-2,-1))>0)).sum())
        print(d.split("/")[-1],"chain",c,n,"it",[(t,near(A[c,t]),round(float(s[c,t]))) for t in (0,2,10,20,40,80,150) if t<n],"steps",st[c,:n][-8:].tolist(),"div",int(dv[c,:n].sum()))
