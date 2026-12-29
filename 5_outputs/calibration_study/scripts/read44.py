"""K=4 on the 15 Dec data: LOO per chain (saved integrated densities), PIT cover, convergence."""
import sys,io,json,contextlib,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, arviz as az, pandas as pd
from pathlib import Path
from scipy.stats import norm
sys.path.insert(0,"2_model")
from multiaxis_eci.scripts import load
from multiaxis_eci import integrated_pit as ip, ppc
from multiaxis_eci.config import PIT_TIE_SEED
il=load("4_diagnostics/integrated_loo.py")
def read(D,name,groups):
    T=Path(D)/"trace_mirt_k4_lineageprior_lineagebm.nc"
    z=np.load(ip.sidecar(T)); s=z["scores"]; C=z["log_dens"].shape[0]
    class d: scores=s
    print("==",name,z["log_dens"].shape)
    E={}
    if C<=10:
        for c in range(C): E[c]=il.psis_elpd(z["log_dens"][c].astype(float))
        print("elpd per chain",[round(float(E[c][0].sum()),1) for c in E],"k>0.7 per chain",[int((E[c][1]>.7).sum()) for c in E])
    keep=(s>0)&(s<1) if False else np.ones(len(s),bool)
    out={}
    for g,ch in groups.items():
        I=ip.load(T,d,ch); w,k=ppc.loo_weights(I.log_dens)
        p=np.clip((w*I.below).sum(0),0,1); out[g]=p
        for lab,sel in (("all",np.ones(len(s),bool)),("0.02<y<0.98",(s>.02)&(s<.98))):
            q=p[sel]; zz=norm.ppf(np.clip(q,1e-4,1-1e-4))
            print(f"  {g:6s} {lab:12s} n {sel.sum()} var {q.var():.4f} cov50/90/98",[round(float(((q>a)&(q<1-a)).mean()),3) for a in (.25,.05,.01)],"sd z",round(zz.std(),3),"below 1% / above 99%",round((q<.01).mean(),4),round((q>.99).mean(),4),"k>0.7",int((k[sel]>.7).sum()))
    if E:
        for a,b in ((list(groups)[1],list(groups)[2]),) if len(groups)>2 else ():
            x=np.mean([E[c][0] for c in groups[a]],0)-np.mean([E[c][0] for c in groups[b]],0); print("LOO",a,"-",b,round(x.sum(),1),"+-",round(np.sqrt(len(x))*x.std(),1))
    return E
N="5_outputs/data20261215/mirt_lineageprior_lineagebm"; O="5_outputs/data20261202/mirt_lineageprior_lineagebm"
read(N,"new, 15 Dec",{"all":list(range(10)),"A":[2,5,6,7,9],"B":[0,1,3,4,8]})
md={m["label"]:m["chains"] for m in json.load(open(O+"/mirt_modes_trace_mirt_k4_lineageprior_lineagebm.json"))["modes"]}
read(O,"flagship 2 Dec",{"D":md["D"],"E":md["E"]})
i=az.from_netcdf(N+"/trace_mirt_k4_lineageprior_lineagebm.nc"); P=i.posterior
print("== convergence (10 chains)")
for v in ("noise_rho","noise_kappa","noise_tau","sigma_b_mu","sigma_b_tau","theta_skew_alpha","sigma_b","D","ceiling_d","tau_A"):
    if v in P:
        r=np.asarray(az.rhat(P[[v]])[v]).ravel(); e=np.asarray(az.ess(P[[v]])[v]).ravel(); x=P[v].values
        print(f"  {v:16s} rhat max {np.nanmax(r):.3f} median {np.nanmedian(r):.3f}  ess min {np.nanmin(e):.0f}"+(f"  mean {x.mean():.3f} [{np.quantile(x,.05):.3f}, {np.quantile(x,.95):.3f}]" if x.ndim==2 else ""))
A=P["A"].transpose("chain","draw","bench","latent").values; th=P["theta"]; th=th.transpose("chain","draw","model","latent").values
rng=np.random.default_rng(0); mm=rng.integers(0,th.shape[2],400); bb=rng.integers(0,A.shape[2],400)
eta=np.einsum("cdnk,cdnk->cdn",th[:,:,mm],A[:,:,bb])
r=np.asarray(az.rhat(az.convert_to_dataset({"e":eta}))["e"]); e=np.asarray(az.ess(az.convert_to_dataset({"e":eta}))["e"])
print("  a.theta (400 random pairs) rhat max",r.max().round(3),"95%",np.quantile(r,.95).round(3),"median",np.median(r).round(3),"ess min",int(e.min()))
s=i.sample_stats; print("  divergences",s["diverging"].values.sum(1).tolist())
lp=s["logp"].values if "logp" in s else s["lp"].values; print("  logp per chain",lp.mean(1).round(1).tolist())
