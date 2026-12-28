"""Do chains move between solutions? Position of every draw relative to solutions D and E (2 Dec flagship)."""
import json,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, itertools
R=__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/"
O=R+"Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
F={"old noise, data 2 Dec":O,
"rho^gap+gamma, data 2 Dec":R+"Multiaxis_ECI-cmp1202/5_outputs/data20261202/mirt_lineageprior_lineagebm_floorcens_noisegamma_effshare/trace_mirt_k4_lineageprior_lineagebm_floorcens_noisegamma_effshare.nc",
"old noise, scores up to 1 Oct":R+"Multiaxis_ECI-holdout/5_outputs/data20261215/mirt_lineageprior_lineagebm_cutoff20261001/trace_mirt_k4_lineageprior_lineagebm_cutoff20261001.nc",
"adopted noise, data 15 Dec":"/private/tmp/claude-502/s/636559343959/scratchpad/calib/seed44.nc"}
import os
T=R+"traces_backup/merge_input_flagship_20261215.nc"
if not os.path.exists(F["adopted noise, data 15 Dec"]): F["adopted noise, data 15 Dec"]=T if os.path.exists(T) else R+"Multiaxis_ECI/5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
m={x["label"]:x["chains"] for x in json.load(open(O.replace("trace_mirt","mirt_modes_trace_mirt").replace(".nc",".json")))["modes"]}
PM=np.array(list(itertools.permutations(range(4))))
def load(f):
    with xr.open_dataset(f,group="posterior") as p:
        n=p.sizes["draw"]; q=p["A"].isel(draw=slice(0,None,max(1,n//100))).transpose("chain","draw","bench","latent"); return q.values.astype(np.float32),[str(x) for x in p["bench"].values]
X={k:load(f) for k,f in F.items()}
com=[b for b in X["old noise, data 2 Dec"][1] if all(b in v[1] for v in X.values())]; print("benchmarks in all four fits",len(com))
X={k:a[:,:,[b.index(c) for c in com]] for k,(a,b) in X.items()}
z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
def cors(a,ref):   # a (...,B,4): best permutation, 4 matched corrs
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]
    s=np.stack([c[...,p,range(4)] for p in PM],-2); b=s.sum(-1).argmax(-1); return np.take_along_axis(s,b[...,None,None],-2)[...,0,:]
def cen(L):
    ref=L[0]; out=[]
    for a in L:
        c=np.einsum("bi,bj->ij",z(a),z(ref))/len(ref); p=max(PM,key=lambda p:c[p,range(4)].sum()); out.append(a[:,p])
    return np.mean(out,0)
old=X["old noise, data 2 Dec"].mean(1); C={k:cen([old[c] for c in ch]) for k,ch in m.items()}
np.savez("/private/tmp/claude-502/s/636559343959/scratchpad/calib/centroids.npz",com=com,**C)
def pos(a):       # mean matched corr with each solution, per draw
    return {k:cors(a,C[k]).mean(-1) for k in C}
for k,a in X.items():
    P=pos(a); lab=np.array(list(C)); S=np.stack([P[l] for l in lab],-1); near=S.argmax(-1)
    x=P["E"]-P["D"]       # >0: nearer E
    print("\n==",k,a.shape[:2]); show=range(len(a)) if len(a)<=10 else [m[l][0] for l in m]+m["D"][1:3]+m["E"][1:3]
    print("  nearest solution of the chain mean:",{l:int(sum(lab[np.argmax([cors(a[c].mean(0),C[j]).mean() for j in lab])]==l for c in range(len(a)))) for l in lab})
    print("  within-chain sd of (closeness to E - closeness to D): median",np.median(x.std(1)).round(3),"| between-chain sd",x.mean(1).std().round(3),"| ratio between/within",(x.mean(1).std()/np.median(x.std(1))).round(2))
    print("  range covered inside one chain (5-95%), median",np.median(np.quantile(x,.95,1)-np.quantile(x,.05,1)).round(3),"| gap D to E centroids",round(float((pos(C['E'])['E']-pos(C['E'])['D'])-(pos(C['D'])['E']-pos(C['D'])['D'])),3))
    for c in show: print("   chain",c,"E-D position mean",x[c].mean().round(3),"5-95%",np.quantile(x[c],[.05,.95]).round(2),"share of draws nearest",{str(l):round(float((near[c]==i).mean()),2) for i,l in enumerate(lab) if (near[c]==i).any()})
