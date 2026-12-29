"""Where is the likelihood of the carried-over starts poor? Per benchmark, against draws of the seed 44 chains."""
import os,sys,io,contextlib,warnings,glob; warnings.filterwarnings("ignore")
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"),"2"))
sys.path.insert(0,"2_model")
import numpy as np, xarray as xr, pandas as pd, zarr
from pathlib import Path
from multiaxis_eci.scripts import load
il=load("4_diagnostics/integrated_loo.py"); S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
T=Path(S+"t1215/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
d=ctx["data"]; B=d.bench_idx; bn=d.blookup.sort_values("benchmark_idx")["benchmark"].astype(str).to_numpy(); mn=d.mlookup.sort_values("model_idx")["model"].astype(str).to_numpy()
post=xr.open_dataset(T,group="posterior"); st=xr.open_dataset(sys.argv[1] if len(sys.argv)>1 else S+"starts_DA.nc",group="posterior").load()
def tot(f): x=il.conditional_loglik(f); o=np.zeros((x.shape[0],len(bn))); np.add.at(o.T,B,x.T); return x,o
xr0,r=tot(il.fit_arrays(post,[0,5],ctx,6)); print("seed 44 draws: total",r.sum(1).round(0).tolist())
if np.isnan(st["theta"].values).any():
    for k in (0,2):
        g=glob.glob(S+f"seedtest{k}/5_outputs/*/*/live_draws.zarr")[0]; w=zarr.open_group(g,mode="r")["warmup_posterior"]; th=np.asarray(w["theta"][0,0]); 
        if np.isfinite(th).all() and th.std()>0: st["theta"].values[k,0]=th
for k in range(st.sizes["chain"]):
    if np.isnan(st["theta"].values[k]).any(): print("start",k,"theta not known yet"); continue
    x,o=tot(il.fit_arrays(st,[k],ctx,1)); g=o[0]-r.mean(0); i=np.argsort(g)[:10]
    print("start",k,"total",o.sum().round(0),"| worst benchmarks",[(bn[j],round(float(g[j]))) for j in i]); h=x[0]-xr0.mean(0); m=pd.Series(h).groupby(mn[d.model_idx]).sum().sort_values()
    print("   worst models",[(a,round(float(b))) for a,b in m.head(10).items()],"| share of the gap in the 25 worst scores",round(float(np.sort(h)[:25].sum()/h.sum()),2))
