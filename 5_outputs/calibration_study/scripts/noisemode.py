"""Same data (2 Dec): do the chains fitted with the shared noise go to D or to E?"""
import glob, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
from scipy.optimize import linear_sum_assignment
B="5_outputs/data20261202/mirt_lineageprior_lineagebm/"
m={x["label"]:x["chains"] for x in json.load(open(B+"mirt_modes_trace_mirt_k4_lineageprior_lineagebm.json"))["modes"]}
def A(f):
    with xr.open_dataset(f,group="posterior") as p: return p["A"].isel(draw=slice(0,None,5)).mean("draw").transpose("chain","bench","latent").values,[str(x) for x in p["bench"].values]
X,bn=A(B+"trace_mirt_k4_lineageprior_lineagebm.nc")
def mt(x,y):
    r=np.abs(np.corrcoef(x.T,y.T)[:4,4:]); i,j=linear_sum_assignment(-r); return r[i,j].min()
def al(ref,a):
    r=np.corrcoef(ref.T,a.T)[:4,4:]; u,v=linear_sum_assignment(-np.abs(r)); return a[:,v]
C={k:np.mean([al(X[c[0]],X[j]) for j in c],0) for k,c in m.items()}
fs=[glob.glob(f"../Multiaxis_ECI-cmp1202/5_outputs/data20261202/{n}/trace_mirt_k4*.nc") for n in ("mirt_lineageprior_lineagebm_floorcens_noisegamma_effshare","mirt_lineageprior_lineagebm_relbench","mirt_lineageprior_lineagebm_modnoise","mirt_lineageprior_lineagebm_betalik","mirt_lineageprior_lineagebm")]+[["5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"]]
for f in sum(fs,[]):
    Y,b=A(f); com=[x for x in b if x in bn]; i=[b.index(x) for x in com]; j=[bn.index(x) for x in com]
    print(f.split("5_outputs/")[1].split("/trace")[0],len(com))
    for c in range(len(Y)): print("  chain",c,{k:round(float(mt(Y[c][i],v[j])),2) for k,v in C.items()})
print("modes among themselves",{(a,b):round(float(mt(C[a],C[b])),2) for a in C for b in C if a<b})
print("seed 44 chains of the old flagship by mode",{k:[x for x in c if x<10] for k,c in m.items()})
