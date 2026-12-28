import xarray as xr, numpy as np, pandas as pd
T="../traces_backup/flagship_20261215_50chains.nc"
d=xr.open_dataset(T,group="sample_stats").load()
print({k:v for k,v in d.attrs.items()})
r=pd.DataFrame({
 "step":d.step_size.median("draw"),"stepbar":d.step_size_bar.isel(draw=-1),
 "n_mean":d.n_steps.mean("draw"),"n_med":d.n_steps.median("draw"),
 "dep_mean":d.depth.mean("draw"),"sat":d.maxdepth_reached.mean("draw"),
 "acc":d.mean_tree_accept.mean("draw"),"acc_sym":d.mean_tree_accept_sym.mean("draw"),
 "div":d.diverging.sum("draw"),"neig":d.num_eigenvalues.isel(draw=-1),
 "logp":d.logp.mean("draw"),"logp_sd":d.logp.std("draw"),"energy_sd":d.energy.std("draw"),
 "h1":d.logp.isel(draw=slice(0,500)).mean("draw"),"h2":d.logp.isel(draw=slice(500,None)).mean("draw")})
r["traj"]=r.step*r.n_mean
E=d.energy.values
r["ebfmi_thin2"]=((np.diff(E,axis=1)**2).mean(1)/E.var(1))
pd.set_option("display.width",250); pd.set_option("display.max_rows",100)
print(r.round(4).to_string())
s=r.drop(index=24)
print(s.describe().round(3).to_string())
print(s.corr().round(2).to_string())
r.to_csv("/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/stats.csv")
