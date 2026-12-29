"""Which scores of the sound chains move with the constant, and by how much the noise is held there."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
sys.path[:0]=["2_model","4_diagnostics"]
import integrated_loo as il
from scipy.special import expit
from multiaxis_eci.models import mirt
T=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
for name,ch in (("sound",[5,15,25,35,45]),("ch24",[24])):
    f=il.load_fit(T,ch,max_draws=24 if name=="sound" else 8); d=f["data"]; R={}
    for v in (4e-4,4e-2): f["min_4v"]=v; R[v]=il.conditional_loglik(f)
    D=(R[4e-2]-R[4e-4]).mean(0)
    eta,_=il.eta_jac(f,f["A"][:,d.bench_idx],f["theta"][:,d.model_idx],f["D"][:,d.bench_idx]); c=f["ceil"][:,d.bench_idx]
    mu=np.median(f["c"]+(c-f["c"])*expit(eta),0)
    print(">",name,"scores with median mu below 1% or above 99%:",(np.minimum(mu,1-mu)<.01).sum(),"below 0.01%:",(np.minimum(mu,1-mu)<1e-4).sum())
    units={int(g.min()):g for g,_ in il.score_units(f,np.arange(d.n_obs))}
    for j in np.argsort(-np.abs(D))[:9]:
        g=units[int(j)]; print(f">  {D[j]:7.2f} {d.blookup.benchmark.iloc[d.bench_idx[j]][:22]:22s} {d.mlookup.model.iloc[d.model_idx[j]][:34]:34s} n {len(g)} y {np.round(d.scores[g],3)} mu {np.round(mu[g],4)}")
