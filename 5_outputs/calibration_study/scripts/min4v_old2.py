import numpy as np,xarray as xr,itertools
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; Z=np.load(S+"centroids.npz"); com=[str(b) for b in Z["com"]]
T="5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"; R="../traces_backup/flagship_20261215_min4v/"
def L(p):
    q=xr.open_dataset(p,group="posterior")["A"].transpose("chain","draw","bench","latent"); b=[str(x) for x in q["bench"].values]; return q.values[:,:,[b.index(c) for c in com]]
def m(a,r):
    K=np.corrcoef(a.T,r.T)[:4,4:]; p=max(itertools.permutations(range(4)),key=lambda p:sum(K[p[j],j] for j in range(4))); v=[K[p[j],j] for j in range(4)]; return f"{np.mean(v):.2f} (min {min(v):.2f})"
al=L(T); H={"restart":L(R+"restart/"+T)[0],"fresh":L(R+"fresh/"+T)[0],"chain 24":al[24],"chain 31, first 100":al[31][:100],"chain 31, last 500":al[31][500:],"chain 2":al[2]}
for k,a in H.items(): print(k,{c:m(a.mean(0),Z[c]) for c in "ABCDE"})
print("restart vs chain 31 first 100:",m(H["restart"].mean(0),al[31][:100].mean(0)))
g=lambda p:__import__("json").load(open(p))
import glob
for k in("restart","fresh"):
    z=np.load(glob.glob(R+k+"/5_outputs/data20261215/mirt_lineageprior_lineagebm/diagnostics/integrated_pit*.npz")[0],allow_pickle=True); print(k,{f:z[f].shape for f in z.files})
z=np.load("5_outputs/data20261215/mirt_lineageprior_lineagebm/diagnostics/integrated_pit_trace_mirt_k4_lineageprior_lineagebm.npz",allow_pickle=True); print("main",{f:z[f].shape for f in z.files})
