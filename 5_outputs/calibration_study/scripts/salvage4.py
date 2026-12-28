"""200 evenly spaced draws of each finished K=4 chain, read from the live draws (attributes of the flagship's trace, same flags)."""
import xarray as xr,numpy as np,shutil; from pathlib import Path
S=Path("/private/tmp/claude-502/s/636559343959/scratchpad/calib"); n="mirt_lineageprior_lineagebm_floorcens_noisegamma_effshare"; D=Path("5_outputs/data20261202")/n; O=S/"alt4b"/n; O.mkdir(parents=True,exist_ok=True)
P=xr.open_datatree(str(D/"live_draws.zarr"),engine="zarr",consolidated=False)["posterior"].to_dataset(); P=P.drop_vars([v for v in P.data_vars if "unconstrained" in v or v.endswith("__")])
CH=[0,1,2,3,4,5,7,8,9]; q=P.isel(chain=CH,draw=np.linspace(0,1999,200).astype(int)).load(); q=q.assign_coords(draw=np.arange(200),chain=CH)
print("> nan",{v:int(np.isnan(q[v].values).sum()) for v in q.data_vars if q[v].dtype.kind=="f" and np.isnan(q[v].values).any()})
from multiaxis_eci.models.mirt import align_effort_sign
align_effort_sign(q); ref=xr.open_dataset("../Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc",group="posterior"); q.attrs=dict(ref.attrs)
print("> missing against the flagship",[v for v in ref.data_vars if v not in q],"shapes differ",[v for v in ref.data_vars if v in q and ref[v].shape[2:]!=q[v].shape[2:]]); same=all((ref[c].values==q[c].values).all() for c in ("model","bench") if c in ref.coords and c in q.coords); print("> same model and benchmark order",same)
for f in ("lineage_map_fitted.csv","benchmark_n_items_fitted.csv"): shutil.copy(D/f,O/f)
out=O/("trace_mirt_k4"+n[4:]+".nc"); q.to_netcdf(out,group="posterior"); print(">",out)
