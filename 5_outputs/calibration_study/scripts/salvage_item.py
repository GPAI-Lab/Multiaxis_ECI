"""Trace of the finished chains of the gamma + rho fit, read from its live draws: 500 evenly spaced draws per chain, with the
model's own log-likelihood. Usage: salvage.py OUT.nc c1,c2"""
import sys,os,runpy,json,shutil,numpy as np,xarray as xr,arviz as az
import nutpie
from pathlib import Path
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; out=Path(sys.argv[1]); CH=[int(c) for c in sys.argv[2].split(",")]
from multiaxis_eci import config
config.RESULTS_DIR=Path(S+"alt3")
class Stop(BaseException): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
os.environ.pop("MX_NOISE_GAMMA",None); os.environ.update(MX_FLOOR_CENSOR="1",MX_NOISE_SHARE="effort",MX_ITEM_SHARE="1")
sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
try: runpy.run_path("3_fit/fit.py",run_name="__main__")
except Stop: pass
m=got["m"]; V=[m.rvs_to_values[v] for v in m.free_RVs]; f=m.compile_fn(m.logp(vars=[m["obs"]],sum=False)[0],inputs=V,on_unused_input="ignore")
D=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_effshare_itemshare_k1"); dt=xr.open_datatree(str(D/"live_draws.zarr"),engine="zarr",consolidated=False); P=dt["posterior"].to_dataset(); st=dt["sample_stats"].to_dataset()
P=P.drop_vars([v for v in P.data_vars if "unconstrained" in v],errors="ignore"); parts=[]; ll=[]; sts=[]
for c in CH:
    ok=np.flatnonzero(np.isfinite(st["energy"].isel(chain=c).values)&np.isfinite(P["noise_rho"].isel(chain=c).values)); i=ok[np.linspace(0,len(ok)-1,500).astype(int)]; q=P.isel(chain=c,draw=i).load(); print(">",c,"draws available",len(ok),"span",ok[0],ok[-1],"divergences",int(np.nansum(st["diverging"].isel(chain=c).values[ok])),"nan left",int(sum(np.isnan(q[v].values).sum() for v in q.data_vars if q[v].dtype.kind=="f")))
    vals={v.name:q[v.name].values for v in V}; ll.append(np.stack([f({k:a[s] for k,a in vals.items()}) for s in range(500)])); parts.append(q.assign_coords(draw=np.arange(500)))
post=xr.concat(parts,"chain").assign_coords(chain=np.arange(len(CH))); post=post.drop_vars([v.name for v in V if v.name.endswith("__")])
from multiaxis_eci.models.mirt import align_effort_sign
align_effort_sign(post)
ref=xr.open_dataset("5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_effshare_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_effshare.nc",group="posterior"); post.attrs=dict(ref.attrs); print("> vars missing against the gamma fit",[v for v in ref.data_vars if v not in post])
out.parent.mkdir(parents=True,exist_ok=True)
for n in ("lineage_map_fitted.csv","benchmark_n_items_fitted.csv"): shutil.copy(D/n,out.parent/n)
az.InferenceData(posterior=post,log_likelihood=xr.Dataset({"obs":(("chain","draw","obs_id"),np.stack(ll))},coords=dict(chain=post.chain,draw=post.draw))).to_netcdf(str(out)); print("> saved",out.name,"rho",post.noise_rho.mean("draw").values.round(3),"kappa",post.noise_kappa.mean("draw").values.round(3),"obs ll",[round(float(x.sum(1).mean()),1) for x in ll])
