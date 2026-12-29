"""The ported code without any switch must give the published flagship's own log-likelihood, draw for draw."""
import sys,os,runpy,numpy as np,xarray as xr
import nutpie
from pathlib import Path
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
from multiaxis_eci import config
config.RESULTS_DIR=Path(S+"alt3"); Path(S+"alt3").mkdir(exist_ok=True)
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
sys.argv=["fit.py"]+"--K 4 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
try: runpy.run_path("3_fit/fit.py",run_name="__main__")
except Stop: pass
m=got["m"]; tr="../Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
P=xr.open_dataset(tr,group="posterior"); L=xr.open_dataset(tr,group="log_likelihood")["obs"]
f=m.compile_fn(m.logp(vars=[m["obs"]],sum=False)[0],inputs=[v for v in m.free_RVs],on_unused_input="ignore") if False else None
dets=[m["obs"]]
free=[v.name for v in m.free_RVs]; miss=[n for n in free if n not in P]; print("> free variables missing from the flagship trace:",miss,"| in trace",len(P.data_vars))
import pytensor
lp=m.logp(vars=[m["obs"]],sum=False)[0]; vals=[m.rvs_to_values[v] for v in m.free_RVs]
fn=pytensor.function(vals,lp,on_unused_input="ignore")
def tv(v):
    x=P[v.name].isel(chain=c,draw=s).values; t=m.rvs_to_transforms.get(v)
    return np.asarray(x if t is None else t.forward(x,*v.owner.inputs).eval())
for c,s in ((0,10),(14,900)):
    a=fn(*[tv(v) for v in m.free_RVs]); b=L.isel(chain=c,draw=s).values; print("> chain",c,"draw",s,"max gap",np.abs(a-b).max(),"sum",round(float(a.sum()),2),round(float(b.sum()),2))
