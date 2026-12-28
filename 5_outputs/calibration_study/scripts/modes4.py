import zarr,numpy as np,xarray as xr,itertools,json,arviz as az,warnings; warnings.filterwarnings("ignore")
g=zarr.open_group("5_outputs/data20261202/mirt_lineageprior_lineagebm_floorcens_noisegamma_effshare/live_draws.zarr",mode="r")["posterior"]
print("vars",[k for k in g.array_keys() if "unconstrained" not in k])
F="../Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/"; ds=xr.open_dataset(F+"trace_mirt_k4_lineageprior_lineagebm.nc",group="posterior"); fa=ds["A"].isel(draw=slice(None,None,20)).mean("draw").values
A=np.asarray(g["A"][:,::10]); print("A",A.shape,"flagship",fa.shape); na=np.nanmean(A,1)
def match(a,b):
    c=np.corrcoef(a.T,b.T)[:4,4:]; best=max(itertools.permutations(range(4)),key=lambda p:min(abs(c[i,p[i]]) for i in range(4))); return [abs(c[i,best[i]]) for i in range(4)],best,[np.sign(c[i,best[i]]) for i in range(4)]
modes=json.load(open(F+"mirt_modes_trace_mirt_k4_lineageprior_lineagebm.json"))["modes"]
for c in range(10):
    r={m["label"]:round(max(min(match(fa[k],na[c])[0]) for k in m["chains"]),2) for m in modes}; print("new chain",c,"min matched |corr| with flagship modes",r,"| with new chain 0",round(min(match(na[0],na[c])[0]),2))
ok=[c for c in range(10) if c!=6]; R=np.asarray(g["noise_rho"])[ok]; G=np.asarray(g["noise_gamma"])[ok]
for lab,sel in (("eight, without 6 and 7",[i for i,c in enumerate(ok) if c!=7]),("chain 7",[ok.index(7)])):
    for n,x in (("rho",R[sel]),("gamma",G[sel])): print(lab,n,x.mean().round(3),np.quantile(x,[.025,.975]).round(3),"rhat",round(float(az.rhat(x)),3) if len(sel)>1 else "","ess",round(float(az.ess(x))))
