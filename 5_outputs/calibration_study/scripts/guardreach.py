"""What else NOISE_MIN_4V 4e-4 -> 4e-2 would move: per draw change of the log likelihood of the flagship (49 sound
chains) and the canonical K=1, scores concerned, and first-order shift of each quantity, Cov(q, change)."""
import sys, warnings, json, time; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, xarray as xr
sys.path[:0]=["2_model","4_diagnostics"]
from concurrent.futures import ProcessPoolExecutor
D0=Path("5_outputs/data20261215"); T={"k4":D0/"mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc","k1":D0/"canonical_humanmerge/trace.nc"}
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
def ctx1(il):
    from multiaxis_eci import config; from multiaxis_eci.data import load_eci_data,load_benchmark_floors,clip_scores_to_floors,load_binomial_n
    from multiaxis_eci.lineage import build_lineage_structure
    d=load_eci_data(eci_data_only=False,drop_isolated_families=True,drop_low_obs_models=False,fit_humans=True,include_all_benchmarks=False,drop_benchmarks=None)
    c=load_benchmark_floors(d); d=clip_scores_to_floors(d,c)
    with xr.open_dataset(T["k1"],group="posterior") as p: a=p.attrs
    return il.canonical_context(d,c,load_binomial_n(d),build_lineage_structure(d.mlookup),json.loads(a["mirt_human_order"]) if "mirt_human_order" in a else None,floor_censor=json.loads(a["mirt_floor_censor"]))
def run(a):
    k,ch,nd=a; import integrated_loo as il; from multiaxis_eci.models import mirt; from scipy.special import expit
    t=time.time(); ctx=ctx1(il) if k=="k1" else il.fit_context(T[k]); R={}
    with xr.open_dataset(T[k],group="posterior") as p: 
        f=il.fit_arrays(p,ch,ctx,nd); q=il.thin_draws(p.isel(chain=ch),nd)
        Q={v:q[v].values.reshape(len(ch)*nd,-1) for v in ("theta","A","D","sigma_b","ceiling_d","noise_rho","noise_kappa","noise_tau") if v in q}
    with xr.open_dataset(T[k],group="log_likelihood") as l: st=il.thin_draws(l["obs"].isel(chain=ch).to_dataset(name="obs"),nd)["obs"].values.reshape(len(ch)*nd,-1)
    for v in (4e-4,4e-2): f["min_4v"]=v; R[v]=il.conditional_loglik(f)
    d=f["data"]; eta,_=il.eta_jac(f,f["A"][:,d.bench_idx],f["theta"][:,d.model_idx],f["D"][:,d.bench_idx]); c=f["ceil"][:,d.bench_idx]; mu=f["c"]+(c-f["c"])*expit(eta)
    return dict(ch=ch,diff=(R[4e-2]-R[4e-4]).astype(np.float32),gap=np.abs(R[4e-4]-st).max(),mu=np.median(mu,0),near=((np.minimum(mu,1-mu))<.01).mean(0),t=time.time()-t,**Q)
if __name__=="__main__":
    k=sys.argv[1]; nd=int(sys.argv[2]); W=int(sys.argv[3]); C=[c for c in range(50) if c!=24] if k=="k4" else list(range(8))
    if len(sys.argv)>4: C=C[:int(sys.argv[4])]
    with ProcessPoolExecutor(W) as ex: r=list(ex.map(run,[(k,[c],nd) for c in C]))
    print(">",k,"chains",len(C),"draws",nd,"secs per chain",round(np.mean([x["t"] for x in r]),1),"likelihood reproduced within",max(x["gap"] for x in r))
    np.savez(S+f"guardreach_{k}.npz",**{v:np.stack([x[v] for x in r]) for v in r[0] if v not in("ch","t","gap")})
