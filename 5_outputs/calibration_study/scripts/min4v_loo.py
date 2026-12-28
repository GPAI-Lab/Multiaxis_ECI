import numpy as np,glob,arviz as az,xarray as xr
R="../traces_backup/flagship_20261215_min4v/"; D="/5_outputs/data20261215/mirt_lineageprior_lineagebm/diagnostics/integrated_pit*.npz"
P={}
for k in("restart","fresh"):
    l=np.load(glob.glob(R+k+D)[0],allow_pickle=True)["log_dens"].astype(float); 
    lw,kh=az.psislw(-l.reshape(-1,l.shape[-1]).T, reff=.3); lw=np.asarray(lw); x=l.reshape(-1,l.shape[-1]).T
    m=lambda a:a.max(1,keepdims=True); s=lw+x; P[k]=(m(s)+np.log(np.exp(s-m(s)).sum(1,keepdims=True)))[:,0]-np.log(np.exp(lw).sum(1)); print(k,"LOO",P[k].sum().round(1),"high k",(np.asarray(kh)>.7).sum(),"lppd",np.log(np.exp(x).mean(1)).sum().round(1),"mean loglik",x.sum(0).mean().round(1),"nan",np.isnan(P[k]).sum())
d=P["restart"]-P["fresh"]; ok=np.isfinite(d); print("restart - fresh LOO",d[ok].sum().round(1),"+-",(d[ok].std()*ok.sum()**.5).round(1))
