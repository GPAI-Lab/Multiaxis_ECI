import warnings; warnings.filterwarnings("ignore")
import xarray as xr, numpy as np
D="5_outputs/data20261215/mirt_lineageprior_lineagebm"
def go(tag):
    f=f"{D}_{tag}_k1/trace_mirt_k1_lineageprior_lineagebm_{tag}.nc" if tag else f"{D}_k1/trace_mirt_k1_lineageprior_lineagebm.nc"
    p=xr.open_dataset(f,group="posterior"); s=xr.open_dataset(f,group="sample_stats"); L=xr.open_dataset(f,group="log_likelihood")["obs"]
    print("==",tag or "base")
    for v in s.data_vars:
        if s[v].dims==("chain","draw") and any(k in v for k in ("step_size","depth","n_steps","diverging","lp","logp","energy")):
            x=s[v].values.astype(float); print(f"  {v:26s}",np.round(np.nanmean(x,1),4))
    print("  in-sample loglik          ",np.round(L.sum([d for d in L.dims if d not in("chain","draw")]).mean("draw").values,1))
    if "noise_rho" in p:
        r=p["noise_rho"].values
        for a,b in((0,250),(250,500),(500,750),(750,1000)): print(f"  rho draws {a}-{b}",np.round(r[:,a:b].mean(1),3))
        sb=p["sigma_b"]; m=np.log(sb).mean("draw").values; w=np.log(sb).std("draw").values.mean(0)
        z=m.std(0)/w; o=np.argsort(-z)[:12]; name=sb[sb.dims[-1]].values
        for i in o: print("  ",str(name[i])[:32].ljust(32),"sigma_b by chain",np.round(np.exp(m[:,i]),3),"| own",np.round(np.exp(m[:,i])*np.sqrt(1-r.mean(1)),4))
        if "affinity_z" in p:
            za=p["affinity_z"].values; print("  max |z| by chain",np.abs(za).max((1,2)).round(1),"z sd",za.std((1,2)).round(3))
go("noiseshare"); go("arcshare")
